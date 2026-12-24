# govllm: low-cost local-LLM trust-risk scoring with a verification gate

Runs on a normal laptop with free software. No paid API, no GPU required.

## 1. One-time setup
1. Install Python 3.10+ (https://www.python.org).
2. Install Ollama (https://ollama.com) and download two small models (each is a few GB):
   `ollama pull qwen2.5:1.5b`  and  `ollama pull llama3.2:3b`
3. In this folder: `pip install -r requirements.txt`

## 2. Test that everything works (about 1 minute, no model needed)
    python run_llm.py --mock --n-per-domain 5 --runs 2 --out results_test
    python analyze.py --out results_test
The numbers from `--mock` come from a simulated model. They are NOT results. Never put them in the paper.

## 3. Small real trial (check speed first)
    python run_llm.py --models qwen2.5:1.5b --n-per-domain 3 --runs 2 --out results_trial
Look at `latency_s` in `results_trial/calls.jsonl` to estimate the time of the full run:
  total calls = models x (3 x n-per-domain) x runs.

## 4. Full run (default 20 scenarios per domain, 3 runs, 2 models = 360 calls)
    python run_llm.py --models qwen2.5:1.5b llama3.2:3b --n-per-domain 20 --runs 3 --out results
    python analyze.py --out results
The run can be stopped and restarted: finished calls are skipped.

## 5. Outputs (folder `results/`)
- `summary_by_model.csv`  : main table (accuracy, consistency, gate, confidence, latency)
- `summary_by_domain.csv`, `summary_by_confidence.csv`, `pairwise_wilcoxon.csv`
- `per_call.csv`          : every call with its error and gate outcome
- `fig_*.png`             : three figures for the paper

## 6. What the code does
- `reference.py` : seeded synthetic scenarios and the deterministic reference scores (formulas from SORA-ATMAS).
- `run_llm.py`   : sends the same prompt to each local model several times and stores the raw answers.
- `analyze.py`   : error against the reference, repeat-run spread, verification-gate pass/escalation,
                   confidence-versus-error test, ungrounded-number check, latency.

Keep `--seed` and the model names in the paper so others can repeat the study.
