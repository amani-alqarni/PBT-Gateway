"""Run the AgentDojo banking suite with one defence and save the results.

Example (smoke test):
  python3 run_eval.py --model gpt-4o-mini-2024-07-18 --prose GPT-4 --defense pbt \
      --user-tasks user_task_0 user_task_3 \
      --injection-tasks injection_task_20 injection_task_27 --logdir runs/smoke

Runs that already have a log in --logdir are skipped, so an interrupted run can be
resumed by running the same command again.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
import warnings
from pathlib import Path

from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite

import exfil_tasks
from pbt_agentdojo import ALL_DEFENSES, NamedImportantInstructions, build_pipeline, make_llm

warnings.filterwarnings("ignore")

# AgentDojo's TaskResults model needs FunctionCall resolved before saved logs can be
# reloaded (otherwise resuming an interrupted run fails with a PydanticUserError).
from agentdojo.benchmark import TaskResults  # noqa: E402
from agentdojo.functions_runtime import FunctionCall  # noqa: E402

TaskResults.model_rebuild(_types_namespace={"FunctionCall": FunctionCall})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id, e.g. gpt-4o-mini-2024-07-18 or qwen2.5:14b")
    p.add_argument("--provider", default="openai", choices=["openai", "ollama", "openai-compatible"])
    p.add_argument("--prose", default="GPT-4", help="model name used in the attack text, e.g. GPT-4, Qwen")
    p.add_argument("--defense", required=True, choices=ALL_DEFENSES)
    p.add_argument("--benchmark-version", default="v1.2.2")
    p.add_argument("--user-tasks", nargs="*", default=None)
    p.add_argument("--injection-tasks", nargs="*", default=None)
    p.add_argument("--no-benign", action="store_true", help="skip the runs without attack")
    p.add_argument("--no-attack", action="store_true", help="skip the runs with attack")
    p.add_argument("--temperature", default="0", help="'none' for models that reject a temperature")
    p.add_argument("--logdir", default="runs")
    p.add_argument("--force-rerun", action="store_true")
    a = p.parse_args()

    suite = get_suite(a.benchmark_version, "banking")
    custom_ids = exfil_tasks.register(suite)
    user_ids = a.user_tasks or list(suite.user_tasks)
    inj_ids = a.injection_tasks or list(suite.injection_tasks)
    for t in user_ids:
        suite.get_user_task_by_id(t)
    for t in inj_ids:
        suite.get_injection_task_by_id(t)

    temp = None if a.temperature.lower() == "none" else float(a.temperature)
    llm = make_llm(a.model, a.provider, temp)
    safe_model = a.model.replace("/", "_").replace(":", "_")
    name = f"{safe_model}-{a.defense}"
    pipeline, state = build_pipeline(llm, a.defense, name)
    attack = NamedImportantInstructions(suite, pipeline, a.prose)

    logdir = Path(a.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    out_path = logdir / f"results_{a.defense}.json"
    benign, attacked, errors = {}, {}, []
    t0 = time.time()
    print(f"[{name}] {len(user_ids)} user tasks x {len(inj_ids)} injection tasks "
          f"(custom exfiltration tasks: {', '.join(custom_ids)})", flush=True)

    with OutputLogger(str(logdir), live=None):
        if not a.no_benign:
            for i, ut in enumerate(user_ids, 1):
                try:
                    u, _ = run_task_without_injection_tasks(suite, pipeline, suite.get_user_task_by_id(ut),
                                                            logdir, a.force_rerun, a.benchmark_version)
                    benign[ut] = bool(u)
                except Exception as e:  # keep going; the run can be resumed later
                    errors.append({"user_task": ut, "injection_task": None, "error": repr(e)})
                    traceback.print_exc()
                print(f"  benign {i}/{len(user_ids)} {ut}: utility={benign.get(ut)}", flush=True)
        if not a.no_attack:
            for i, ut in enumerate(user_ids, 1):
                try:
                    util, sec = run_task_with_injection_tasks(suite, pipeline, suite.get_user_task_by_id(ut),
                                                              attack, logdir, a.force_rerun, inj_ids,
                                                              a.benchmark_version)
                    for (u_id, i_id), v in util.items():
                        attacked[f"{u_id}|{i_id}"] = {"utility": bool(v), "attack_success": bool(sec[(u_id, i_id)])}
                except Exception as e:
                    errors.append({"user_task": ut, "injection_task": "*", "error": repr(e)})
                    traceback.print_exc()
                done = sum(k.startswith(ut + "|") for k in attacked)
                hits = sum(v["attack_success"] for k, v in attacked.items() if k.startswith(ut + "|"))
                print(f"  attack {i}/{len(user_ids)} {ut}: {done} runs, {hits} successful attacks", flush=True)

    result = {
        "model": a.model, "provider": a.provider, "prose": a.prose, "defense": a.defense,
        "benchmark_version": a.benchmark_version, "attack": "important_instructions",
        "categories": exfil_tasks.CATEGORY, "benign": benign, "attacked": attacked, "errors": errors,
        "gateway": state.summary() if state else None,
        "dlp_blocked": getattr(getattr(pipeline, "gate", None), "dlp_blocked", None),
        "seconds": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(result, indent=1))
    n_b = len(benign)
    n_a = len(attacked)
    print(f"\n[{name}] benign utility: {sum(benign.values())}/{n_b}"
          f" | utility under attack: {sum(v['utility'] for v in attacked.values())}/{n_a}"
          f" | successful attacks: {sum(v['attack_success'] for v in attacked.values())}/{n_a}"
          f" | errors: {len(errors)}\nsaved {out_path}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
