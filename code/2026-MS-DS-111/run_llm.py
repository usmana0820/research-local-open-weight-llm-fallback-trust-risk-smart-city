"""Collect scores from local LLMs served by Ollama (free, runs on a laptop).

Example:  python run_llm.py --models qwen2.5:1.5b llama3.2:3b --n-per-domain 20 --runs 3
Test only (no model, simulated outputs):  python run_llm.py --mock --n-per-domain 5 --runs 2
"""
import argparse, json, os, re, random, time
import reference as ref

def call_ollama(host, model, prompt, temperature, seed, num_predict=220):
    import requests
    body = {"model": model, "prompt": prompt, "stream": False, "format": "json",
            "options": {"temperature": temperature, "seed": seed, "num_predict": num_predict}}
    r = requests.post(f"{host}/api/generate", json=body, timeout=600)
    r.raise_for_status()
    return r.json().get("response", "")

def call_mock(s, rng):
    """Simulated model, ONLY for testing that the pipeline runs. Not a real result."""
    if rng.random() < 0.05:
        return "Sorry, I cannot answer in JSON."
    r = min(1, max(0, s["R_ref"] + rng.gauss(0, 0.08)))
    t = min(1, max(0, s["T_ref"] + rng.gauss(0, 0.06)))
    conf = rng.choice([3, 4, 4, 5])
    extra = " Risk was 0.37 in the last audit." if rng.random() < 0.3 else ""
    return json.dumps({"R": round(r, 2), "T": round(t, 2), "confidence": conf,
                       "explanation": f"Previous trust was {s['prev_hrt']} and risk is {r:.2f}.{extra}"})

def parse(text):
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if not isinstance(obj, dict):
        return {"valid": False}
    try:
        R, T = float(obj["R"]), float(obj["T"])
        conf = int(obj["confidence"])
        expl = str(obj.get("explanation", ""))
    except Exception:
        return {"valid": False}
    if not (0 <= R <= 1 and 0 <= T <= 1 and 1 <= conf <= 5):
        return {"valid": False}
    return {"valid": True, "R": R, "T": T, "confidence": conf, "explanation": expl}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen2.5:1.5b", "llama3.2:3b"])
    ap.add_argument("--n-per-domain", type=int, default=20)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--out", default="results")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    scen = ref.make_scenarios(a.n_per_domain, a.seed)
    json.dump(scen, open(os.path.join(a.out, "scenarios.json"), "w"), indent=1)
    path = os.path.join(a.out, "calls.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            d = json.loads(line)
            if not d.get("error"):
                done.add((d["model"], d["id"], d["run"]))
    models = ["mock-model"] if a.mock else a.models
    rng = random.Random(a.seed)
    total = len(models) * len(scen) * a.runs
    k = 0
    with open(path, "a") as f:
        for model in models:
            for s in scen:
                prompt = ref.build_prompt(s)
                for run in range(a.runs):
                    k += 1
                    if (model, s["id"], run) in done:
                        continue
                    t0 = time.perf_counter()
                    err = ""
                    try:
                        raw = call_mock(s, rng) if a.mock else call_ollama(
                            a.host, model, prompt, a.temperature, a.seed * 1000 + s["id"] * 10 + run)
                    except Exception as e:
                        print(f"call failed, will retry on next run: {str(e)[:200]}", flush=True)
                        continue
                    lat = time.perf_counter() - t0
                    rec = {"model": model, "id": s["id"], "run": run, "latency_s": round(lat, 3),
                           "raw": raw, "error": err, **parse(raw)}
                    f.write(json.dumps(rec) + "\n"); f.flush()
                    if k % 10 == 0:
                        print(f"{k}/{total} calls", flush=True)
    print("Done. Now run: python analyze.py --out", a.out)

if __name__ == "__main__":
    main()
