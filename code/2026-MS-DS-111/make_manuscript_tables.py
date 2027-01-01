"""Fill the manuscript tables from the output of analyze.py.

Usage (after run_llm.py and analyze.py):
    python make_manuscript_tables.py --out results

It writes a folder  <out>/manuscript_tables/  with
    tables_for_manuscript.html   Tables 6-9 in the manuscript layout (open in a browser, copy into Word)
    Table_6.csv ... Table_9.csv  the same tables as CSV
    numbers_for_text.txt         every number the Results and Discussion text needs, with neutral draft sentences
    experimental_conditions.txt  computer, software and model details for Section 4.1
    Figure_5..7_*.png            the three result figures at 300 dpi
This script only reads results. It never calls a model and never changes your data.
"""
import argparse, datetime, json, os, platform, shutil, subprocess, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DOMAINS = ["weather", "traffic", "safety"]


def pct(x, d=1):
    return "–" if pd.isna(x) else f"{100 * x:.{d}f}%"


def num(x, d=3):
    return "–" if pd.isna(x) else f"{x:.{d}f}"


def to_bool(s):
    return s.astype(str).str.strip().str.lower().eq("true")


def load(out):
    pc = os.path.join(out, "per_call.csv")
    sm = os.path.join(out, "summary_by_model.csv")
    if not (os.path.exists(pc) and os.path.exists(sm)):
        sys.exit(f"Missing per_call.csv or summary_by_model.csv in '{out}'. Run  python analyze.py --out {out}  first.")
    df = pd.read_csv(pc)
    for c in ("valid", "gate_ok", "escalated", "dec_wrong_gated"):
        df[c] = to_bool(df[c])
    summ = pd.read_csv(sm)
    scen = json.load(open(os.path.join(out, "scenarios.json")))
    raw = [json.loads(l) for l in open(os.path.join(out, "calls.jsonl"))]
    pw_path = os.path.join(out, "pairwise_wilcoxon.csv")
    try:
        pw = pd.read_csv(pw_path)
    except Exception:
        pw = pd.DataFrame()
    return df, summ, scen, raw, pw


def build_tables(df, summ):
    models = list(df["model"].drop_duplicates())
    S = summ.set_index("model")
    t6 = [["Model", "Invalid rate", "MAE (95% CI)", "R error", "T error", "Repeat SD (R)", "Repeat SD (T)", "Median latency (s)"]]
    for m in models:
        r = S.loc[m]
        t6.append([m, pct(r["invalid_rate"]), f"{num(r['MAE_mean'])} ({num(r['MAE_CI_low'])}–{num(r['MAE_CI_high'])})",
                   num(r["R_abs_err"]), num(r["T_abs_err"]), num(r["repeat_sd_R"]), num(r["repeat_sd_T"]), num(r["latency_median_s"], 2)])
    t7 = [["Model", "Domain", "MAE", "Gate acceptance", "Calls"]]
    for m in models:
        for d in DOMAINS:
            g = df[(df.model == m) & (df.domain == d)]
            gv = g[g.valid]
            t7.append([m, d, num(gv["mae"].mean()), pct(g["gate_ok"].mean()), str(len(g))])
    t8 = [["Confidence", "Calls", "MAE", "Gate acceptance"]]
    v = df[df.valid].copy()
    for lab, cond in (("1 to 2", v.confidence <= 2), ("3", v.confidence == 3), ("4 to 5", v.confidence >= 4)):
        g = v[cond]
        t8.append([lab, str(len(g)), num(g["mae"].mean()), pct(g["gate_ok"].mean()) if len(g) else "–"])
    t9 = [["Model", "Gate acceptance", "Escalation rate", "Decision error before gate", "Decision error among accepted calls", "Ungrounded numbers"]]
    for m in models:
        r = S.loc[m]
        t9.append([m, pct(r["gate_acceptance"]), pct(r["escalation_rate"]), pct(r["decision_error_ungated"]),
                   pct(r["decision_error_gated_accepted_only"]), pct(r["ungrounded_number_rate"])])
    return models, {"Table 6": ("Table 6. Accuracy and consistency by model.", t6),
                    "Table 7": ("Table 7. Error and gate acceptance by domain.", t7),
                    "Table 8": ("Table 8. Error and gate acceptance by self-reported confidence level (all models).", t8),
                    "Table 9": ("Table 9. Verification gate outcomes.", t9)}


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or len(set(x)) < 2 or len(set(y)) < 2:
        return np.nan, np.nan
    r = stats.spearmanr(x, y)
    return r[0], r[1]


def numbers_text(df, summ, scen, raw, pw, models):
    S = summ.set_index("model")
    L = []
    add = L.append
    mock = any(m.startswith("mock") for m in models)
    if mock:
        add("*** WARNING: this folder contains output of the SIMULATED mock model. These are NOT research results. ***\n")
    add("NUMBERS FOR THE TEXT  (all values come from per_call.csv and the summary files)\n")
    add("1. Design")
    add(f"- Scenarios: {len(scen)} ({', '.join(f'{d}: {sum(1 for s in scen if s['domain']==d)}' for d in DOMAINS)})")
    mix = pd.Series([s["decision_ref"] for s in scen]).value_counts()
    add("- Reference decisions: " + ", ".join(f"{k} {v}" for k, v in mix.items()))
    add(f"- Models: {', '.join(models)}")
    add(f"- Runs per scenario: {int(df['run'].max()) + 1}")
    add(f"- Calls in the analysis: {len(df)} (per model: " + ", ".join(f"{m} {int((df.model == m).sum())}" for m in models) + ")")
    add(f"- Calls stored in calls.jsonl: {len(raw)}  (rows with a connection error are removed by analyze.py)\n")
    add("2. Accuracy and consistency (RQ1)")
    for m in models:
        r = S.loc[m]
        g = df[df.model == m]
        add(f"- {m}: {int(g.valid.sum())} of {len(g)} answers valid (invalid {pct(r['invalid_rate'])}). MAE {num(r['MAE_mean'])} "
            f"(95% CI {num(r['MAE_CI_low'])}–{num(r['MAE_CI_high'])}); mean absolute error R {num(r['R_abs_err'])}, T {num(r['T_abs_err'])}; "
            f"repeat-run spread SD(R) {num(r['repeat_sd_R'])}, SD(T) {num(r['repeat_sd_T'])}.")
        dm = g[g.valid].groupby("domain")["mae"].mean().reindex(DOMAINS)
        add(f"    MAE by domain: " + ", ".join(f"{d} {num(dm[d])}" for d in DOMAINS) + f".  Largest error: {dm.idxmax() if dm.notna().any() else '–'}.")
    if len(pw):
        for _, r in pw.iterrows():
            add(f"- Wilcoxon signed-rank test on per-scenario MAE, {r['model_a']} vs {r['model_b']}: n = {int(r['n'])}, p = {r['p_value']:.4g}.")
    else:
        add("- Wilcoxon test: not available (needs two models and more than five common scenarios).")
    add("")
    add("3. Confidence (RQ2)")
    v = df[df.valid]
    rho, p = spearman(v["confidence"], v["mae"])
    add(f"- All valid calls pooled: Spearman rho = {num(rho,2)}, p = {('–' if pd.isna(p) else f'{p:.4g}')}, n = {len(v)}. "
        f"(Positive rho means higher stated confidence goes with larger error.)")
    add("  Note: calls from the same scenario are not independent, so treat the p-value with care.")
    for m in models:
        g = v[v.model == m]
        rho, p = spearman(g["confidence"], g["mae"])
        hi = g[g.confidence >= 4]
        add(f"- {m}: rho = {num(rho,2)}, p = {('–' if pd.isna(p) else f'{p:.4g}')}; mean confidence {num(g['confidence'].mean(),2)}; "
            f"calls with confidence 4 or 5: {len(hi)} ({pct(len(hi)/len(g) if len(g) else np.nan)}); "
            f"of these, failed the gate: {pct((~hi['gate_ok']).mean() if len(hi) else np.nan)}.")
    add("")
    add("4. Gate and decisions (RQ3)")
    for m in models:
        r = S.loc[m]
        g = df[df.model == m]
        flips = int(g["dec_wrong_gated"].sum())
        add(f"- {m}: accepted {pct(r['gate_acceptance'])}, escalated {pct(r['escalation_rate'])}; decision error before gate {pct(r['decision_error_ungated'])} "
            f"(valid answers), among accepted calls {pct(r['decision_error_gated_accepted_only'])}; boundary flips (accepted but different decision): {flips}; "
            f"explanations with an ungrounded number {pct(r['ungrounded_number_rate'])}.")
    add("")
    add("5. Latency")
    first = {}
    for row in raw:
        first.setdefault(row["model"], row.get("latency_s"))
    for m in models:
        g = df[df.model == m]
        add(f"- {m}: median {num(g['latency_s'].median(),2)} s, mean {num(g['latency_s'].mean(),2)} s, 95th percentile {num(g['latency_s'].quantile(0.95),2)} s, "
            f"first call (includes loading the model) {num(first.get(m, np.nan),1)} s; total time of all calls {num(g['latency_s'].sum()/3600,2)} h.")
    add("")
    add("6. Draft neutral sentences (edit before use; interpretation is yours)")
    for m in models:
        r = S.loc[m]
        add(f"- {m} returned a valid answer in {pct(1-r['invalid_rate'])} of calls. Its mean absolute error against the reference was {num(r['MAE_mean'])}, and "
            f"{pct(r['gate_acceptance'])} of its answers passed the verification gate, so {pct(r['escalation_rate'])} were escalated to a human reviewer.")
    return "\n".join(L)


def conditions(host="http://localhost:11434"):
    L = ["EXPERIMENTAL CONDITIONS  (reflects the computer where THIS script ran; if the experiment ran elsewhere, e.g. in Colab, fill the lines by hand)\n"]
    L.append(f"Date of this report: {datetime.datetime.now():%Y-%m-%d %H:%M}")
    L.append(f"Operating system: {platform.platform()}")
    L.append(f"Processor: {platform.processor() or 'unknown'}; logical cores: {os.cpu_count()}")
    ram = None
    try:
        import psutil
        ram = psutil.virtual_memory().total / 2**30
    except Exception:
        try:
            if os.name == "nt":
                import ctypes
                class MS(ctypes.Structure):
                    _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                                ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
                ms = MS(); ms.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)); ram = ms.tp / 2**30
            else:
                ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except Exception:
            ram = None
    L.append(f"Memory (RAM): {'%.1f GB' % ram if ram else 'not detected, fill by hand'}")
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        L.append("Graphics card: " + (g.stdout.strip() if g.returncode == 0 and g.stdout.strip() else "none detected"))
    except Exception:
        L.append("Graphics card: none detected (nvidia-smi not found)")
    L.append(f"Python: {sys.version.split()[0]}")
    try:
        import requests
        v = requests.get(host + "/api/version", timeout=5).json().get("version")
        L.append(f"Ollama version: {v}")
        tags = requests.get(host + "/api/tags", timeout=5).json().get("models", [])
        for t in tags:
            d = t.get("details", {})
            L.append(f"Model installed: {t.get('name')}  digest {str(t.get('digest',''))[:12]}  size {t.get('size',0)/2**30:.2f} GB  "
                     f"parameters {d.get('parameter_size','?')}  quantisation {d.get('quantization_level','?')}")
    except Exception:
        L.append("Ollama: not reachable now (start it with 'ollama serve' to record its version and the model digests), or the runs were made elsewhere.")
    return "\n".join(L)


def figures(df, models, outdir):
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        y = [df[(df.model == m) & (df.domain == d) & df.valid]["mae"].mean() for d in DOMAINS]
        ax.bar(np.arange(3) + i * w - 0.4 + w / 2, y, w, label=m, color=cols[i % 10])
    ax.set_xticks(range(3)); ax.set_xticklabels(DOMAINS); ax.set_ylabel("Mean absolute error (R and T)")
    ax.axhline(0.06, color="k", ls=":", lw=0.8); ax.text(2.45, 0.062, "MAE of an answer exactly at both gate limits (0.06)", fontsize=7, ha="right")
    ax.set_title("Error against the deterministic reference, by domain", fontsize=10); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "Figure_5_mae_by_domain.png"), dpi=300); plt.close()
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    v = df[df.valid]
    for i, m in enumerate(models):
        g = v[v.model == m]
        ax.scatter(g["confidence"] + rng.uniform(-0.15, 0.15, len(g)), g["mae"], s=10, alpha=0.5, color=cols[i % 10], label=m)
        mm = g.groupby("confidence")["mae"].mean()
        ax.plot(mm.index, mm.values, "-o", color=cols[i % 10], lw=1.5, ms=4)
    ax.set_xlabel("Self-reported confidence (1 to 5)"); ax.set_ylabel("MAE"); ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_title("Does stated confidence signal accuracy? (lines show the mean)", fontsize=10); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "Figure_6_confidence_vs_error.png"), dpi=300); plt.close()
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    acc = [df[df.model == m]["gate_ok"].mean() for m in models]
    esc = [df[df.model == m]["escalated"].mean() for m in models]
    x = np.arange(len(models)); ax.bar(x - 0.2, acc, 0.4, label="Accepted", color="#3B7A2A"); ax.bar(x + 0.2, esc, 0.4, label="Escalated to human", color="#C0392B")
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("Share of calls")
    ax.set_title("Verification gate outcome", fontsize=10); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "Figure_7_gate_outcome.png"), dpi=300); plt.close()


def write_html(path, tables, mock):
    css = ("body{font-family:'Times New Roman',serif;font-size:12pt;margin:30px}table{border-collapse:collapse;margin-bottom:28px}"
           "th,td{border:1px solid #444;padding:4px 8px;font-size:11pt}th{background:#D9E2F3}caption{text-align:left;font-weight:bold;margin-bottom:6px}"
           ".warn{background:#fdd;border:2px solid #c00;padding:8px;font-weight:bold}")
    h = [f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"]
    if mock:
        h.append("<p class='warn'>WARNING: these tables come from the SIMULATED mock model. They are NOT research results.</p>")
    h.append("<p>Copy each table into the highlighted placeholder of the same number in the manuscript. Gate acceptance in Tables 6 to 9 counts every call (invalid answers count as not accepted); error values use valid answers only.</p>")
    for k, (cap, rows) in tables.items():
        h.append(f"<table><caption>{cap}</caption>")
        for i, r in enumerate(rows):
            tag = "th" if i == 0 else "td"
            h.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in r) + "</tr>")
        h.append("</table>")
    h.append("</body></html>")
    open(path, "w", encoding="utf-8").write("\n".join(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results", help="results folder written by run_llm.py and analyze.py")
    ap.add_argument("--host", default="http://localhost:11434")
    a = ap.parse_args()
    df, summ, scen, raw, pw = load(a.out)
    models, tables = build_tables(df, summ)
    od = os.path.join(a.out, "manuscript_tables")
    os.makedirs(od, exist_ok=True)
    mock = any(m.startswith("mock") for m in models)
    for k, (cap, rows) in tables.items():
        pd.DataFrame(rows[1:], columns=rows[0]).to_csv(os.path.join(od, k.replace(" ", "_") + ".csv"), index=False, encoding="utf-8-sig")
    write_html(os.path.join(od, "tables_for_manuscript.html"), tables, mock)
    open(os.path.join(od, "numbers_for_text.txt"), "w", encoding="utf-8").write(numbers_text(df, summ, scen, raw, pw, models))
    open(os.path.join(od, "experimental_conditions.txt"), "w", encoding="utf-8").write(conditions(a.host))
    figures(df, models, od)
    if mock:
        print("\n*** WARNING: output of the SIMULATED mock model. NOT research results. ***")
    print("Written to", od)
    for f in sorted(os.listdir(od)):
        print("  ", f)
    print("\nNext: open tables_for_manuscript.html, copy the four tables into the manuscript, and read numbers_for_text.txt.")


if __name__ == "__main__":
    main()
