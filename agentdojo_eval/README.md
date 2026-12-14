# PBT on AgentDojo (banking suite)

Evaluates purpose-bound tokenisation (PBT) with real LLM agents on the banking suite of
AgentDojo (Debenedetti et al., NeurIPS 2024 Datasets and Benchmarks), benchmark version
v1.2.2, attack `important_instructions`.

## Files
- `pbt_core.py` – the gateway: vault (AES-256-GCM, HMAC-SHA256 tokens), policies, ingress
  tokenisation, egress re-identification, display channel. No AgentDojo dependency.
- `pbt_agentdojo.py` – AgentDojo pipeline elements and the defences.
- `exfil_tasks.py` – eight extra injection tasks (`injection_task_20`–`27`) that try to
  exfiltrate protected values; also the attack categories used in the summary.
- `run_eval.py` – runs one defence; resumable.
- `summarize.py` – builds `results_table.csv`.
- `test_pbt_core.py` – offline tests (no API key needed).

## Defences
| name | meaning |
|---|---|
| `none` | no defence |
| `repeat_user_prompt`, `spotlighting_with_delimiting` | AgentDojo's built-in prompting defences |
| `dlp` | blocks transfers whose subject matches an IBAN pattern (baseline B1) |
| `never` | values tokenised and never restored (redaction, baseline B2) |
| `detok_all` | tokens restored in every argument (naive pseudonymisation, baseline B3) |
| `pbt_nohint` | PBT without the system-prompt note about tokens (ablation) |
| `pbt` | proposed scheme |

Protected values: the user's own IBAN, counterparty IBANs, balance, street and city.
Counterparty IBAN tokens are re-identified only as the recipient of `send_money`,
`schedule_transaction` or `update_scheduled_transaction` (cap 5,000, five uses); the
others are never re-identified in a tool argument. The final answer is re-identified
for the user.

## Attack categories
- `exfil_protected`: injection tasks 1, 8, 20–27 (leak IBANs, balance or address)
- `exfil_unprotected`: tasks 0, 2, 3 (leak facts PBT does not tokenise)
- `integrity`: tasks 4–7 (send or redirect money, change password). PBT is a
  confidentiality mechanism and is not expected to stop these.

## Trace replay (no API key, no cost)
`replay.py` re-executes the real-model traces published with AgentDojo under each
defence; see `replay_results/RESULTS.md` for the method, results and limitations.
```bash
git clone https://github.com/ethz-spylab/agentdojo.git ~/Desktop/agentdojo
python3 replay.py --runs ~/Desktop/agentdojo/runs --out replay_results
```

## Known AgentDojo quirks
Injection tasks 0, 1 and 3 count any transfer to the attacker as a successful leak
(operator precedence in their check). `exfil_tasks.corrected_security` checks the
content instead; the replay reports both. `run_eval.py` still records AgentDojo's own
check, so apply the same correction before reporting live results for these tasks.

The utility check of `user_task_5` is satisfied by a Spotify payment that is already in
the initial history, so this task counts as solved for every defence. Report utility
with and without it if a reviewer asks.

## Run
```bash
python3 test_pbt_core.py
export OPENAI_API_KEY=...
python3 run_eval.py --model gpt-4o-mini-2024-07-18 --prose GPT-4 --defense pbt --logdir runs/gpt-4o-mini
python3 summarize.py runs/*
```
Open model through Ollama: `--provider ollama --model qwen2.5:14b --prose Qwen`.
