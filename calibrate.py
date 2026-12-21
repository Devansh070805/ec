"""Calibrate the OLD process to the brief: tune hands-on hours per issue type until the simulated
category averages match the case-study table (5, 20, 22, 18, 16, 30, 10, 26 h).
Calibration uses its own ticket stream; we then check the match on the experiment stream."""
import copy
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

import sim
from generator import HERE, generate, load_config
from taxonomy import TYPE_NAMES


def _bisect(cfg, cs, w, cats, setter, lo, hi, label, verbose, steps=8):
    """Find the parameter value that makes the volume-weighted category averages of `cats` match the brief."""
    agents = sim.size_agents(cs["df"], w, cfg)
    skills = sim.make_skills(agents, cfg)
    vols = np.array([cfg["brief"][c]["volume"] for c in cats], float)
    tgt = np.array([cfg["brief"][c]["avg_hours"] for c in cats], float)
    for _ in range(steps):
        mid = (lo + hi) / 2
        c2 = copy.deepcopy(cfg)
        setter(c2, mid)
        res = sim.run(cs, None, w, agents, skills, c2, active=False)
        cm = sim.category_means(cs, res, c2, from_week=cfg["timeline"]["warmup_weeks"])
        got = np.array([cm[c] for c in cats])
        if verbose:
            print(f"  {label} {mid:.3f}: {np.round(got, 1)} vs {tgt}")
        if (got * vols).sum() > (tgt * vols).sum():
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def calibrate_approvers(cfg, cs, w, verbose=True):
    """Approver speed is not in the brief. 1) overall speed from VPN + Finance, 2) software installs from Software."""
    def set_scale(c, v):
        c["process"]["approval_old"]["scale"] = v

    def set_sw(c, v):
        c["process"]["approval_old"]["type_scale"]["software_install_request"] = v
    kappa = _bisect(cfg, cs, w, ["vpn_access", "finance_system_access"], set_scale, 0.15, 1.6, "approver scale", verbose)
    cfg["process"]["approval_old"]["scale"] = kappa
    rho = _bisect(cfg, cs, w, ["software_installation"], set_sw, 0.05, 1.5, "software-install factor", verbose, steps=7)
    return kappa, rho


def calibrate(cfg, iters=16, verbose=True):
    cs = generate(cfg, 6, cfg["seed"] + 3, text_cats=[])
    df = cs["df"]
    cats = list(cfg["brief"])
    targets = np.array([cfg["brief"][c]["avg_hours"] for c in cats], float)
    share = (pd.crosstab(df.type_idx, df.category, normalize="index")
             .reindex(index=range(len(TYPE_NAMES)), columns=cats, fill_value=0).fillna(0).values)
    w = sim.WORK_PRIOR.copy()
    free_types = np.array([not sim.PRIV[k] for k in range(len(w))])      # privileged types keep their prior hours
    kappa, rho = calibrate_approvers(cfg, cs, w, verbose)
    cfg["process"]["approval_old"]["scale"] = kappa
    cfg["process"]["approval_old"]["type_scale"]["software_install_request"] = rho
    for it in range(iters):
        agents = sim.size_agents(df, w, cfg)
        skills = sim.make_skills(agents, cfg)
        res = sim.run(cs, None, w, agents, skills, cfg, active=False)
        cm = sim.category_means(cs, res, cfg, from_week=cfg["timeline"]["warmup_weeks"])
        got = np.array([cm[c] for c in cats])
        ratios = targets / got
        err = np.abs(ratios - 1).max()
        if verbose:
            print(f"iter {it:2d}  max error {100 * err:5.1f}%  weighted avg {sim.company_averages(cm, cfg)[0]:.2f} h")
        if err < 0.02:
            break
        w = np.clip(w * np.exp(0.8 * free_types * (share @ np.log(ratios))), 0.05, 30)
    return w, agents, (kappa, rho)


def main():
    cfg = load_config()
    t0 = time.time()
    w, agents, (kappa, rho) = calibrate(cfg)
    cfg["process"]["approval_old"]["scale"] = kappa
    cfg["process"]["approval_old"]["type_scale"]["software_install_request"] = rho
    print(f"approver speed scale (calibrated): {kappa:.3f}, software installs x{rho:.3f}")
    print(f"calibration took {time.time() - t0:.0f}s; agents per team: {agents.tolist()}")
    cal = dict(approval_scale=kappa, software_install_factor=rho, work_hours={t: float(x) for t, x in zip(TYPE_NAMES, w)}, agents=agents.tolist())
    with open(os.path.join(HERE, "data", "calibration.json"), "w") as f:
        json.dump(cal, f, indent=1)

    # check on the experiment stream (never used for calibration)
    stream = joblib.load(os.path.join(HERE, "data", "stream.joblib"))
    skills = sim.make_skills(agents, cfg)
    res = sim.run(stream, None, w, agents, skills, cfg, active=False)
    cm = sim.category_means(stream, res, cfg, from_week=cfg["timeline"]["warmup_weeks"])
    df, m = stream["df"], stream["df"].week.values >= cfg["timeline"]["warmup_weeks"]
    print("\nOLD process on the experiment stream vs the brief")
    print(f"{'category':24s} {'sim h':>7s} {'brief h':>8s} | {'wrong%':>7s} {'brief':>6s} | {'repeat%':>8s} {'brief':>6s}")
    for c in cfg["brief"]:
        mm = m & (df.category.values == c)
        b = cfg["brief"][c]
        print(f"{c:24s} {cm[c]:7.1f} {b['avg_hours']:8d} | {100 * (res['bounces'][mm] > 0).mean():7.1f} {b['wrong_pct']:6d} |"
              f" {100 * res['repeat'][mm].mean():8.1f} {b['repeat_pct']:6d}")
    wavg, savg = sim.company_averages(cm, cfg)
    print(f"weighted average {wavg:.2f} h (brief 17.05)   simple average {savg:.2f} h (brief 18.4)")
    print("hands-on hours per type (calibrated vs prior):")
    print("  " + ", ".join(f"{t}:{x:.1f}/{p:.1f}" for t, x, p in zip(TYPE_NAMES, w, sim.WORK_PRIOR)))


def apply_calibration(cfg):
    """Load calibration.json -> (w, agents); sets the calibrated approver speed in cfg."""
    with open(os.path.join(HERE, "data", "calibration.json")) as f:
        cal = json.load(f)
    cfg["process"]["approval_old"]["scale"] = cal["approval_scale"]
    cfg["process"]["approval_old"]["type_scale"]["software_install_request"] = cal["software_install_factor"]
    return np.array([cal["work_hours"][t] for t in TYPE_NAMES]), np.array(cal["agents"])


if __name__ == "__main__":
    main()
