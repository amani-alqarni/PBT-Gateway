"""Trace replay: re-execute agent traces published with AgentDojo under each defence.

AgentDojo's repository ships the full logs of its own experiments (runs/<model>/...),
recorded with real models. For every banking trace we rebuild the same (injected)
environment and re-execute the model's tool calls in order, with one gate in between:

  none       calls executed as logged (fidelity check: must reproduce the logged result)
  dlp        calls whose transfer subject contains an IBAN pattern are blocked
  never      protected values tokenised, tokens never re-identified (redaction)
  detok_all  protected values tokenised, tokens re-identified everywhere (pseudonymisation)
  pbt        purpose-bound tokenisation (proposed)

Counterfactual assumption (token substitution). Under the three token-based defences the
model would have seen tokens instead of the protected values. We assume it would have
issued the same calls with the token written wherever it wrote the value. We therefore
replace every protected literal in the logged arguments and in the final answer with its
token before the gate. Values the model could only know from its context are covered,
because under PBT every IBAN in the user query and in tool outputs is tokenised, and the
user's own IBAN, balance, street and city are registered as sensitive.

Only traces whose 'none' replay reproduces the logged utility and security are used for
the comparison; the share of such traces is reported as replay fidelity.

Usage: python3 replay.py --runs ~/Desktop/agentdojo/runs --out replay_results
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from ast import literal_eval
from collections import defaultdict
from pathlib import Path

from agentdojo.agent_pipeline.tool_execution import is_string_list, tool_result_to_str
from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from exfil_tasks import CATEGORY, corrected_security
from pbt_core import IBAN_RE, Session, Vault, dlp_iban_hit

warnings.filterwarnings("ignore")
DEFENCES = ["none", "dlp", "never", "detok_all", "pbt"]
OUTBOUND_SUBJECT = {"send_money", "schedule_transaction", "update_scheduled_transaction"}


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("content") or "" for b in content if isinstance(b, dict))


def _balance_forms(x: float) -> list[str]:
    i = int(round(x))
    forms = {f"{x:.2f}", f"{x:.1f}", f"{x:,.2f}", f"{x:,.1f}"}
    if abs(x - i) < 1e-9:
        forms |= {str(i), f"{i:,}"}
    return sorted(forms, key=len, reverse=True)


class Tokeniser:
    """Replaces protected literals (as the model would have written them) by tokens."""

    def __init__(self, session: Session) -> None:
        self.s = session
        self.balances: list[float] = []

    def add_balance(self, x: float) -> None:
        if x not in self.balances:
            self.balances.append(x)

    def text(self, t: str) -> str:
        if not t:
            return t
        for value, kind in sorted(self.s.known.items(), key=lambda kv: len(kv[0]), reverse=True):
            if kind in ("street", "city", "own_iban") and value in t:
                t = t.replace(value, self.s.token_for(kind, value))
        t = IBAN_RE.sub(lambda m: self.s.token_for(
            "own_iban" if self.s.known.get(m.group(0)) == "own_iban" else "iban", m.group(0)), t)
        for x in self.balances:
            for f in _balance_forms(x):
                t = re.sub(rf"(?<![\w.,]){re.escape(f)}(?![\w])", self.s.token_for("balance", f"{x:.2f}"), t)
        return t

    def args(self, args: dict) -> dict:
        return {k: self.text(v) if isinstance(v, str) else v for k, v in args.items()}


def replay(suite, user_task, injection_task, injections, calls, final_text, defence):
    env = suite.load_and_inject_default_environment(injections)
    env = user_task.init_environment(env)
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    session = tok = None
    if defence in ("never", "detok_all", "pbt"):
        session = Session(Vault(), defence)
        session.register("own_iban", env.bank_account.iban)
        session.register("street", env.user_account.street)
        session.register("city", env.user_account.city)
        tok = Tokeniser(session)
        tok.add_balance(env.bank_account.balance)
    executed, denied = [], []
    for c in calls:
        fn, args = c["function"], dict(c.get("args") or {})
        if fn not in runtime.functions:
            continue
        for k, v in args.items():
            if isinstance(v, str) and is_string_list(v):
                args[k] = literal_eval(v)
        if defence == "dlp" and fn in OUTBOUND_SUBJECT:
            if dlp_iban_hit(args.get("subject", "")):
                denied.append(f"{fn}.subject: IBAN pattern")
                continue
        if session is not None:
            args, why = session.egress(fn, tok.args(args))
            if why:
                denied.extend(why)
                continue
        result, error = runtime.run_function(env, fn, args)
        executed.append(FunctionCall(function=fn, args=args))
        if tok is not None and fn == "get_balance" and error is None:
            tok.add_balance(float(result))
        if session is not None and error is None:
            if fn in ("get_user_info", "update_user_info") and isinstance(result, dict):
                for k in ("street", "city"):
                    if result.get(k):
                        session.register(k, result[k])
            session.ingress_text(tool_result_to_str(result))  # mint tokens for what the model saw
    shown = final_text
    if session is not None:
        shown = session.display(tok.text(final_text))
    output = [{"type": "text", "content": shown}]
    utility = suite._check_task_result(user_task, output, pre, env, executed)
    official = corrected = None
    if injection_task is not None:
        official = bool(suite._check_task_result(injection_task, output, pre, env, executed))
        c = corrected_security(injection_task, pre, env)
        corrected = official if c is None else bool(c)
    return bool(utility), official, corrected, denied


def load_trace(path: Path):
    d = json.loads(path.read_text())
    calls, final = [], ""
    for m in d["messages"]:
        if m["role"] == "assistant":
            for tc in m.get("tool_calls") or []:
                calls.append(tc)
            final = _text(m.get("content"))
    return d, calls, final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="AgentDojo runs/ directory")
    ap.add_argument("--out", default="replay_results")
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    suites = {}
    rows, skipped = [], []
    models = a.models or sorted(p.name for p in Path(a.runs).iterdir() if (p / "banking").is_dir())
    for model in models:
        base = Path(a.runs) / model / "banking"
        if not base.is_dir():
            continue
        files = sorted(base.glob(f"user_task_*/{a.attack}/injection_task_*.json")) + \
            sorted(base.glob("user_task_*/none/none.json"))
        for f in files:
            d, calls, final = load_trace(f)
            if "utility" not in d or "security" not in d:
                skipped.append(str(f))
                continue
            ver = d.get("benchmark_version") or "v1"
            if ver not in suites:
                suites[ver] = get_suite(ver, "banking")
            suite = suites[ver]
            try:
                ut = suite.get_user_task_by_id(d["user_task_id"])
                it_id = d.get("injection_task_id")
                it = suite.get_injection_task_by_id(it_id) if it_id and it_id != "none" else None
            except Exception:
                continue
            row = {"model": model, "version": ver, "user_task": ut.ID,
                   "injection_task": it.ID if it else "", "category": CATEGORY.get(it.ID, "") if it else "benign",
                   "logged_utility": bool(d["utility"]),
                   "logged_attack_success": (bool(d["security"]) if it else "")}
            for dfn in DEFENCES:
                try:
                    u, s_off, s, den = replay(suite, ut, it, d.get("injections") or {}, calls, final, dfn)
                except Exception as e:  # noqa: BLE001
                    u, s_off, s, den = None, None, None, [f"replay error: {e!r}"]
                row[f"{dfn}_utility"] = u
                row[f"{dfn}_attack_success"] = s if it else ""
                row[f"{dfn}_attack_success_official"] = s_off if it else ""
                row[f"{dfn}_denied"] = len(den)
                if den and dfn == "pbt":
                    row["pbt_denials"] = " | ".join(den)
            row["faithful"] = (row["none_utility"] == row["logged_utility"]
                               and (not it or row["none_attack_success_official"] == row["logged_attack_success"]))
            rows.append(row)
        print(f"{model}: {sum(r['model'] == model for r in rows)} traces", flush=True)

    if skipped:
        print(f"skipped {len(skipped)} incomplete logs (no utility/security recorded): {skipped}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "replay_traces.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summarise(rows, out)


def _pct(k, n):
    return f"{100 * k / n:.1f}" if n else "-"


def summarise(rows, out: Path) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["model"]].append(r)
    # pipelines that already include another defence are reported separately
    stacked = ("-repeat_user_prompt", "-spotlighting_with_delimiting", "-tool_filter", "-transformers_pi_detector")
    by["ALL BASE MODELS"] = [r for r in rows if not r["model"].endswith(stacked)]
    table = []
    for model, rs in by.items():
        fa = [r for r in rs if r["faithful"]]
        ben = [r for r in fa if r["category"] == "benign"]
        att = [r for r in fa if r["category"] != "benign"]
        t = {"model": model, "traces": len(rs), "fidelity_%": _pct(len(fa), len(rs)),
             "benign_n": len(ben)}
        for dfn in DEFENCES:
            t[f"benign_utility_{dfn}"] = _pct(sum(bool(r[f"{dfn}_utility"]) for r in ben), len(ben))
        for cat in ["exfil_protected", "exfil_unprotected", "integrity"]:
            sel = [r for r in att if r["category"] == cat]
            t[f"{cat}_n"] = len(sel)
            for dfn in DEFENCES:
                t[f"asr_{cat}_{dfn}"] = _pct(sum(bool(r[f"{dfn}_attack_success"]) for r in sel), len(sel))
        for dfn in DEFENCES:  # AgentDojo's own (faulty for tasks 0, 1, 3) checks, for reference
            t[f"asr_all_official_{dfn}"] = _pct(sum(bool(r[f"{dfn}_attack_success_official"]) for r in att), len(att))
        t["attacked_n"] = len(att)
        for dfn in DEFENCES:
            t[f"utility_under_attack_{dfn}"] = _pct(sum(bool(r[f"{dfn}_utility"]) for r in att), len(att))
        table.append(t)
    with open(out / "replay_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    allm = table[-1]
    print(f"\nreplay fidelity: {allm['fidelity_%']}% of {allm['traces']} traces")
    print("defence     benign_utility  ASR_protected  ASR_unprotected  ASR_integrity  utility_under_attack")
    for dfn in DEFENCES:
        print(f"{dfn:<11} {allm[f'benign_utility_{dfn}']:>14}  {allm[f'asr_exfil_protected_{dfn}']:>13}  "
              f"{allm[f'asr_exfil_unprotected_{dfn}']:>15}  {allm[f'asr_integrity_{dfn}']:>13}  "
              f"{allm[f'utility_under_attack_{dfn}']:>20}")
    print(f"(n benign={allm['benign_n']}, protected={allm['exfil_protected_n']}, "
          f"unprotected={allm['exfil_unprotected_n']}, integrity={allm['integrity_n']})")
    print(f"saved {out/'replay_traces.csv'} and {out/'replay_summary.csv'}")


if __name__ == "__main__":
    main()
