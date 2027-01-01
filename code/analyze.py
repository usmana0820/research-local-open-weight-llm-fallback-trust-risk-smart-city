"""Compute all metrics, tables and figures from results/calls.jsonl."""
import argparse, json, os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import reference as ref

def numbers_in(text):
    return [float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", text)]

def ungrounded(expl, s, R, T):
    allowed = {0.0, 1.0}
    blob = ref.describe_inputs(s)
    allowed.update(numbers_in(blob))
    allowed.update([round(R, 2), round(T, 2), round(R, 1), round(T, 1)])
    bad = [n for n in numbers_in(expl) if not any(abs(n - a) <= 0.011 for a in allowed)]
    return len(bad) > 0

def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return tuple(np.percentile(m, [2.5, 97.5]))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    scen = {s["id"]: s for s in json.load(open(os.path.join(a.out, "scenarios.json")))}
    rows = [json.loads(l) for l in open(os.path.join(a.out, "calls.jsonl"))]
    df = pd.DataFrame(rows)
    df = df[df["error"].fillna("") == ""].reset_index(drop=True)
    df["domain"] = df["id"].map(lambda i: scen[i]["domain"])
    df["R_ref"] = df["id"].map(lambda i: scen[i]["R_ref"])
    df["T_ref"] = df["id"].map(lambda i: scen[i]["T_ref"])
    df["dec_ref"] = df["id"].map(lambda i: scen[i]["decision_ref"])
    df["valid"] = df["valid"].fillna(False).astype(bool)
    v = df["valid"]
    df["eR"] = np.where(v, (df["R"] - df["R_ref"]).abs(), np.nan)
    df["eT"] = np.where(v, (df["T"] - df["T_ref"]).abs(), np.nan)
    df["mae"] = 0.5 * (df["eR"] + df["eT"])                    # Eq. 30 of SORA-ATMAS
    df["gate_ok"] = v & (df["eR"] <= ref.GATE_R) & (df["eT"] <= ref.GATE_T)
    df["dec_llm"] = [ref.decide(r, t) if ok else None for r, t, ok in zip(df["R"], df["T"], v)]
    df["dec_wrong_ungated"] = np.where(v, df["dec_llm"] != df["dec_ref"], np.nan)
    df["escalated"] = ~df["gate_ok"]                           # rejected or invalid -> human review
    # A rejected/invalid call is escalated; it is NOT a correct model decision.
    # Keep it missing here and report accepted-case error separately.
    df["dec_wrong_gated"] = np.where(df["gate_ok"], df["dec_llm"] != df["dec_ref"], np.nan)
    df["ungrounded"] = [ungrounded(e, scen[i], r, t) if ok else np.nan
                        for e, i, r, t, ok in zip(df["explanation"].fillna(""), df["id"],
                                                  df["R"].fillna(0), df["T"].fillna(0), v)]
    df.drop(columns=["raw"]).to_csv(os.path.join(a.out, "per_call.csv"), index=False)

    out = []
    for m, g in df.groupby("model"):
        gv = g[g["valid"]]
        per_s = gv.groupby("id")[["R", "T"]].std(ddof=0).mean()
        lo, hi = boot_ci(gv.groupby("id")["mae"].mean())
        sp = stats.spearmanr(gv["confidence"], gv["mae"]) if gv["confidence"].nunique() > 1 else (np.nan, np.nan)
        hi_conf = gv[gv["confidence"] >= 4]
        out.append({
            "model": m, "calls": len(g), "invalid_rate": 1 - g["valid"].mean(),
            "MAE_mean": gv["mae"].mean(), "MAE_CI_low": lo, "MAE_CI_high": hi,
            "R_abs_err": gv["eR"].mean(), "T_abs_err": gv["eT"].mean(),
            "repeat_sd_R": per_s["R"], "repeat_sd_T": per_s["T"],
            "gate_acceptance": g["gate_ok"].mean(), "escalation_rate": g["escalated"].mean(),
            "decision_error_ungated": gv["dec_wrong_ungated"].astype(float).mean(),
            "decision_error_gated_accepted_only": gv.loc[gv["gate_ok"], "dec_wrong_gated"].astype(float).mean(),
            "accepted_calls": int(g["gate_ok"].sum()),
            "escalated_calls": int(g["escalated"].sum()),
            "spearman_conf_vs_err": sp[0], "spearman_p": sp[1],
            "confident_fail_rate": (~hi_conf["gate_ok"]).mean() if len(hi_conf) else np.nan,
            "mean_confidence": gv["confidence"].mean(),
            "ungrounded_number_rate": gv["ungrounded"].astype(float).mean(),
            "latency_mean_s": g["latency_s"].mean(), "latency_median_s": g["latency_s"].median()})
    summ = pd.DataFrame(out).round(4)
    summ.to_csv(os.path.join(a.out, "summary_by_model.csv"), index=False)
    # Domain acceptance uses ALL recorded attempts as denominator, including invalid outputs.
    dom = (df.groupby(["model", "domain"])
           .agg(calls=("valid", "size"), valid_calls=("valid", "sum"),
                MAE=("mae", "mean"), gate_acceptance_all_attempts=("gate_ok", "mean"))
           .round(4).reset_index())
    dom.to_csv(os.path.join(a.out, "summary_by_domain.csv"), index=False)
    conf = (df[df["valid"]].groupby(["model", "confidence"])
            .agg(calls=("mae", "size"), MAE=("mae", "mean"), gate_acceptance=("gate_ok", "mean"))
            .round(4).reset_index())
    conf.to_csv(os.path.join(a.out, "summary_by_confidence.csv"), index=False)

    models = sorted(df["model"].unique())
    pw = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            x = df[(df.model == models[i]) & df.valid].groupby("id")["mae"].mean()
            y = df[(df.model == models[j]) & df.valid].groupby("id")["mae"].mean()
            idx = x.index.intersection(y.index)
            if len(idx) > 5 and (x[idx] - y[idx]).abs().sum() > 0:
                w = stats.wilcoxon(x[idx], y[idx])
                pw.append({"model_a": models[i], "model_b": models[j], "n": len(idx), "p_value": w.pvalue})
    pd.DataFrame(pw).to_csv(os.path.join(a.out, "pairwise_wilcoxon.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    pv = dom.pivot(index="domain", columns="model", values="MAE")
    pv.plot(kind="bar", ax=ax); ax.set_ylabel("Mean absolute error (R,T)"); ax.set_xlabel("")
    ax.set_title("Error against the deterministic reference"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_mae_by_domain.png"), dpi=200); plt.close()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for m in models:
        g = df[(df.model == m) & df.valid]
        ax.scatter(g["confidence"] + np.random.default_rng(1).uniform(-0.12, 0.12, len(g)), g["mae"], s=8, alpha=0.5, label=m)
    ax.set_xlabel("Self-reported confidence (1-5)"); ax.set_ylabel("MAE"); ax.legend()
    ax.set_title("Does stated confidence signal accuracy?"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_confidence_vs_error.png"), dpi=200); plt.close()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    summ.set_index("model")[["gate_acceptance", "escalation_rate"]].plot(kind="bar", ax=ax)
    ax.set_ylabel("Share of calls"); ax.set_xlabel(""); ax.set_title("Verification gate outcome"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_gate_outcome.png"), dpi=200); plt.close()

    if any(m.startswith("mock") for m in models):
        print("\n*** WARNING: these numbers come from the SIMULATED mock model. They are NOT research results. ***")
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print(summ.T.to_string())
    print("\nFiles written to", a.out)

if __name__ == "__main__":
    main()
