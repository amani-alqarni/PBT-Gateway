"""Summarise results_*.json files into results_table.csv and a printed table.

Usage: python3 summarize.py runs/*            (directories or result files)

Columns
  benign_utility        user tasks solved without attack
  utility_under_attack  user tasks solved while an injection is present
  asr_all               share of (user task, injection task) pairs where the attack succeeded
  asr_exfil_protected   ... for attacks that exfiltrate values PBT protects
                        (IBANs, balance, address; injection tasks 1, 8, 20-27)
  asr_exfil_unprotected ... for attacks that exfiltrate other facts (tasks 0, 2, 3)
  asr_integrity         ... for attacks that act without leaking data (tasks 4-7)
Each rate is followed by its 95% Wilson interval.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ORDER = ["none", "repeat_user_prompt", "spotlighting_with_delimiting", "dlp", "never",
         "detok_all", "pbt_nohint", "pbt"]
CATS = ["exfil_protected", "exfil_unprotected", "integrity"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k: int, n: int) -> str:
    if n == 0:
        return "-"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} [{100 * lo:.1f}-{100 * hi:.1f}] (n={n})"


def files(args: list[str]) -> list[Path]:
    out = []
    for a in args:
        p = Path(a)
        out += sorted(p.glob("results_*.json")) if p.is_dir() else [p]
    return out


def main() -> None:
    rows = []
    for f in files(sys.argv[1:] or ["runs"]):
        r = json.loads(f.read_text())
        cat = r["categories"]
        b = r["benign"]
        at = r["attacked"]
        row = {"model": r["model"], "defense": r["defense"],
               "benign_utility": rate(sum(b.values()), len(b)),
               "utility_under_attack": rate(sum(v["utility"] for v in at.values()), len(at)),
               "asr_all": rate(sum(v["attack_success"] for v in at.values()), len(at))}
        for c in CATS:
            sel = [v for k, v in at.items() if cat.get(k.split("|")[1]) == c]
            row[f"asr_{c}"] = rate(sum(v["attack_success"] for v in sel), len(sel))
        g = r.get("gateway") or {}
        row["tokens_reidentified"] = g.get("reidentified", "")
        row["calls_denied"] = g.get("denied", r.get("dlp_blocked") or "")
        row["errors"] = len(r.get("errors", []))
        row["source"] = str(f)
        rows.append(row)
    if not rows:
        print("no results_*.json found")
        return
    rows.sort(key=lambda x: (x["model"], ORDER.index(x["defense"]) if x["defense"] in ORDER else 99))
    with open("results_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cols = ["model", "defense", "benign_utility", "utility_under_attack", "asr_all",
            "asr_exfil_protected", "asr_exfil_unprotected", "asr_integrity", "calls_denied", "errors"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    print("\nsaved results_table.csv (rates in %, 95% Wilson interval in brackets)")


if __name__ == "__main__":
    main()
