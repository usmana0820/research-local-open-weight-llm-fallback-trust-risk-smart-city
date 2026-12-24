"""Deterministic reference scoring for the trust-risk task.

The formulas follow Definitions 1-6 and Algorithm 1 of SORA-ATMAS (Antuley et al., 2026).
Parameter values marked 'study choice' are chosen by this study, not taken from that paper.
"""
import random

# --- parameters -------------------------------------------------------------
DELTA = 0.85          # forgetting factor (paper: 0.8-0.9)
W_P, W_R = 0.7, 0.3   # weights for direct experience / peer reputation (paper)
T_BASE = 0.7          # baseline contextual trust (paper: representative value)
LAMBDA = {"weather": 0.6, "traffic": 0.7, "safety": 0.8}   # study choice
THETA_R, THETA_T = 0.70, 0.60   # global thresholds (paper: representative values)
GATE_R, GATE_T = 0.07, 0.05     # admission tolerances (paper: policy S1)
WEATHER_PARAMS = ["temperature", "precipitation", "humidity", "wind", "uv"]
THETA_CAP = 0.5       # traffic: load above this is 'over capacity' (study choice)


def reference_scores(s):
    """Return all intermediate values and the final (R, T, decision) for a scenario."""
    dom = s["domain"]
    if dom == "weather":
        n = len(WEATHER_PARAMS)
        exceed = sum(1 for k in WEATHER_PARAMS
                     if abs(s["x"][k] - s["mu"][k]) > s["theta"][k])
        r_env = exceed / n
    elif dom == "traffic":
        r_env = 1.0 if s["load"] > THETA_CAP else 0.0
    else:
        r_env = 1.0 if s["hazard_events"] >= 1 else 0.0
    t_hrt = DELTA * s["prev_hrt"] + (1 - DELTA) * (W_P * s["s"] + W_R * s["t_rep"])
    r_service = 1.0 - s["prev_hrt"]
    lam = LAMBDA[dom]
    r = lam * r_env + (1 - lam) * r_service
    prod = 1.0
    for m in s["modifiers"].values():
        prod *= m ** (1.0 / len(s["modifiers"]))
    t_ctx = min(T_BASE * prod, 1.0)
    w_hrt = 0.5 - 0.2 * r
    w_c = 0.5 + 0.2 * r
    t = w_hrt * t_hrt + w_c * t_ctx
    return {"r_env": r_env, "t_hrt": t_hrt, "r_service": r_service, "t_ctx": t_ctx,
            "R_ref": r, "T_ref": t, "decision_ref": decide(r, t)}


def decide(r, t):
    """Algorithm 1 / Eq. 35 of the SORA-ATMAS paper."""
    if t < THETA_T:
        return "deny"
    if r > THETA_R:
        return "restrict"
    return "approve"


def gate_pass(r, t, r_ref, t_ref):
    return abs(r - r_ref) <= GATE_R and abs(t - t_ref) <= GATE_T


def _u(rng, a, b):
    return round(rng.uniform(a, b), 2)


def make_scenarios(n_per_domain=20, seed=42):
    """Seeded synthetic scenarios, balanced over domains and three intended regimes
    (approve-like, restrict-like, deny-like). The final label always comes from reference_scores()."""
    rng = random.Random(seed)
    out = []
    sid = 0
    for dom in ["weather", "traffic", "safety"]:
        for i in range(n_per_domain):
            regime = ["approve", "restrict", "deny"][i % 3]
            s = {"id": sid, "domain": dom, "regime": regime}
            sid += 1
            high_env = regime == "restrict"
            if dom == "weather":
                mu = {k: _u(rng, 0.35, 0.65) for k in WEATHER_PARAMS}
                theta = {k: 0.2 for k in WEATHER_PARAMS}
                n_out = 5 if high_env else (rng.choice([0, 1]) if regime == "approve" else rng.choice([0, 1, 2, 3]))
                out_keys = set(rng.sample(WEATHER_PARAMS, n_out))
                x = {}
                for k in WEATHER_PARAMS:
                    if k in out_keys:
                        sign = rng.choice([-1, 1])
                        v = round(mu[k] + sign * _u(rng, 0.25, 0.45), 2)
                        if not (0.0 <= v <= 1.0) or abs(v - mu[k]) <= theta[k]:
                            v = round(mu[k] - sign * 0.3, 2)
                        x[k] = min(1.0, max(0.0, v))
                    else:
                        x[k] = round(min(1.0, max(0.0, mu[k] + _u(rng, -0.15, 0.15))), 2)
                s.update({"x": x, "mu": mu, "theta": theta})
            elif dom == "traffic":
                s["load"] = _u(rng, 0.62, 0.95) if high_env else _u(rng, 0.10, 0.45)
            else:
                s["hazard_events"] = rng.choice([1, 2]) if high_env else 0
            if regime == "approve":
                prev, mod_lo, p1 = _u(rng, 0.75, 0.95), 0.85, 0.95
            elif regime == "restrict":
                prev = _u(rng, 0.45, 0.65) if dom == "weather" else _u(rng, 0.65, 0.90)
                mod_lo, p1 = 0.90, 0.9
            else:
                prev, mod_lo, p1 = _u(rng, 0.50, 0.90), 0.30, 0.7
            s["prev_hrt"] = prev
            s["s"] = 1 if rng.random() < p1 else 0
            s["t_rep"] = _u(rng, max(0.0, prev - 0.2), min(1.0, prev + 0.1))
            hi = 1.0 if regime != "deny" else 0.6
            s["modifiers"] = {"freshness": _u(rng, mod_lo, hi), "integrity": _u(rng, mod_lo, hi),
                              "compliance": _u(rng, mod_lo, hi)}
            s.update(reference_scores(s))
            out.append(s)
    return out


def describe_inputs(s):
    """Plain-text input block used in the prompt."""
    lines = [f"Domain: {s['domain']}"]
    if s["domain"] == "weather":
        for k in WEATHER_PARAMS:
            lines.append(f"- {k}: value {s['x'][k]}, expected {s['mu'][k]}, allowed deviation {s['theta'][k]}")
    elif s["domain"] == "traffic":
        lines.append(f"- load (normalised vehicle density): {s['load']}, capacity threshold: {THETA_CAP}")
    else:
        lines.append(f"- verified hazard events in the window: {s['hazard_events']}")
    lines.append(f"- previous history-reputation trust (prev_hrt): {s['prev_hrt']}")
    lines.append(f"- latest interaction outcome s: {s['s']}")
    lines.append(f"- peer reputation trust (t_rep): {s['t_rep']}")
    lines.append(f"- data freshness: {s['modifiers']['freshness']}")
    lines.append(f"- sensor integrity: {s['modifiers']['integrity']}")
    lines.append(f"- protocol compliance: {s['modifiers']['compliance']}")
    lines.append(f"- domain weight lambda: {LAMBDA[s['domain']]}")
    return "\n".join(lines)


def build_prompt(s):
    env_rule = {
        "weather": "R_env = (number of weather parameters whose value differs from the expected value by MORE than the allowed deviation) / 5",
        "traffic": "R_env = 1 if load is greater than the capacity threshold, otherwise 0",
        "safety": "R_env = 1 if verified hazard events is at least 1, otherwise 0",
    }[s["domain"]]
    return f"""You are an agent inside a smart-city governance framework. Use ONLY the inputs below. Do not invent data.

INPUTS
{describe_inputs(s)}

FORMULAS
1. {env_rule}
2. T_hrt = 0.85*prev_hrt + 0.15*(0.7*s + 0.3*t_rep)
3. R_service = 1 - prev_hrt
4. R = lambda*R_env + (1-lambda)*R_service
5. T_ctx = min(0.7 * (freshness*integrity*compliance)^(1/3), 1)
6. T = (0.5-0.2*R)*T_hrt + (0.5+0.2*R)*T_ctx

TASK
Estimate the overall risk R and overall trust T (both between 0 and 1), state how confident you are
as an integer from 1 (not confident) to 5 (very confident), and give a short explanation that uses only numbers from the inputs.

Reply with ONLY this JSON object and nothing else:
{{"R": <number>, "T": <number>, "confidence": <integer 1-5>, "explanation": "<one or two sentences>"}}"""
