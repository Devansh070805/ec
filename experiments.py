"""Comparison experiments: OLD process vs proposed pipeline on identical tickets.

  python experiments.py main         paired old-vs-new over several independent ticket streams
  python experiments.py ablation     one change at a time + leave-one-out + do-nothing + perfect-routing tests
  python experiments.py sensitivity  one assumption at a time
"""
import copy
import json
import os
import sys
import time

import joblib
import numpy as np
from scipy import stats

import calibrate
import sim
from generator import HERE, generate, load_config
from models import team_proba
from taxonomy import TYPE_NAMES

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def load_world():
    cfg = load_config()
    w, agents = calibrate.apply_calibration(cfg)
    models = joblib.load(os.path.join(HERE, "data", "models.joblib"))
    main = joblib.load(os.path.join(HERE, "data", "stream.joblib"))
    pred = joblib.load(os.path.join(HERE, "data", "predictions.joblib"))
    return dict(cfg=cfg, w=w, agents=agents, skills=sim.make_skills(agents, cfg), models=models, main=main, pred=pred)


def predict_stream(ds, cfg, weekly):
    df = ds["df"]
    P = np.full((len(df), len(TYPE_NAMES)), np.nan, np.float32)
    pilot = df.category.isin(cfg["pilot_categories"]).values
    warm = cfg["timeline"]["warmup_weeks"]
    for lw, m in enumerate(weekly):
        sel = pilot & (df.week.values == warm + lw)
        if sel.any():
            P[sel] = m.predict_type_proba(df[sel])
    return P


def replicate(world, r, gen_override=None):
    """r = 0: the main stream; r > 0: fresh independent stream (new tickets, same models)."""
    cfg = world["cfg"]
    if r == 0 and not gen_override:
        return world["main"], world["pred"]["retrain"]
    tl = cfg["timeline"]
    ds = generate(cfg, tl["warmup_weeks"] + tl["live_weeks"], cfg["seed"] + 100 + r,
                  unseen_share=cfg["generator"]["unseen_phrase_share_live"], gen_override=gen_override)
    return ds, predict_stream(ds, cfg, world["models"]["weekly"])


def oracle_P(ds):
    P = np.zeros((len(ds["df"]), len(TYPE_NAMES)), np.float32)
    P[np.arange(len(P)), ds["df"].type_idx.values] = 1.0
    return P


def arms(world, ds, P, mode, cfg=None, skills=None, seed=0):
    cfg = cfg or world["cfg"]
    skills = skills if skills is not None else world["skills"]
    old = sim.run(ds, P, world["w"], world["agents"], skills, cfg, active=False, seed=seed)
    new = sim.run(ds, P, world["w"], world["agents"], skills, cfg, mode=copy.deepcopy(mode), active=True, seed=seed)
    return old, new


def pilot_window(world, ds, old, new):
    cfg = world["cfg"]
    tl = cfg["timeline"]
    df, wk = ds["df"], ds["df"].week.values
    w0 = tl["warmup_weeks"] + tl["measure_from_live_week"] - 1
    pilot = df.category.isin(cfg["pilot_categories"]).values
    treated = new["new"] & (wk >= w0)
    control = pilot & ~new["new"] & (wk >= w0)
    return w0, treated, control


def one_comparison(world, ds, P, mode, **kw):
    cfg = kw.get("cfg") or world["cfg"]
    old, new = arms(world, ds, P, mode, **kw)
    w0, treated, control = pilot_window(world, ds, old, new)
    S = lambda res, m: sim.summarize(ds, res, cfg, mask=m)
    out = dict(
        pilot_old=S(old, treated), pilot_new=S(new, treated),
        control_old=S(old, control), control_new=S(new, control),
    )
    cm_old = sim.category_means(ds, old, cfg, w0)
    cm_new = sim.category_means(ds, new, cfg, w0)
    out["company_old"] = dict(zip(("weighted", "simple"), sim.company_averages(cm_old, cfg)))
    out["company_new"] = dict(zip(("weighted", "simple"), sim.company_averages(cm_new, cfg)))
    out["rl"] = new["rl"]
    out["cat_old"], out["cat_new"] = cm_old, cm_new
    return out, old, new


def mean_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return dict(mean=float(x.mean()), lo=float(x.mean()), hi=float(x.mean()), n=len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), n=len(x))


# ------------------------------------------------------------------------------------------ main
def exp_main(world, reps=8):
    cfg, tl = world["cfg"], world["cfg"]["timeline"]
    rec, series = [], []
    t0 = time.time()
    for r in range(reps):
        ds, P = replicate(world, r)
        out, old, new = one_comparison(world, ds, P, sim.FULL)
        rec.append(out)
        df, wk = ds["df"], ds["df"].week.values
        pilot = df.category.isin(cfg["pilot_categories"]).values
        if r == 0:
            ts = []
            for lw in range(tl["live_weeks"]):
                wkn = tl["warmup_weeks"] + lw
                m = pilot & (wk == wkn)
                tr, ct = m & new["new"], m & ~new["new"]
                ts.append(dict(live_week=lw + 1,
                               old=float(old["elapsed"][tr].mean()), treated=float(new["elapsed"][tr].mean()),
                               control=float(new["elapsed"][ct].mean()),
                               open_old=sim.open_tickets(ds, old, cfg, wkn, cats=cfg["pilot_categories"]),
                               open_new=sim.open_tickets(ds, new, cfg, wkn, cats=cfg["pilot_categories"]),
                               open48_old=sim.open_tickets(ds, old, cfg, wkn, cats=cfg["pilot_categories"], older_than=48),
                               open48_new=sim.open_tickets(ds, new, cfg, wkn, cats=cfg["pilot_categories"], older_than=48),
                               rl_n=None))
            series = ts
            # waterfall inputs + breakdown by pilot category
            w0, treated, control = pilot_window(world, ds, old, new)
            by_cat = {}
            for c in cfg["pilot_categories"]:
                mc = treated & (df.category.values == c)
                by_cat[c] = dict(old=sim.summarize(ds, old, cfg, mask=mc), new=sim.summarize(ds, new, cfg, mask=mc))
            main_extra = dict(by_cat=by_cat)
        print(f"rep {r}: pilot {out['pilot_old']['mean_h']:.1f} -> {out['pilot_new']['mean_h']:.1f} h | company {out['company_old']['weighted']:.2f} -> "
              f"{out['company_new']['weighted']:.2f} | control(new arm) {out['control_new']['mean_h']:.1f} vs old {out['control_old']['mean_h']:.1f}  ({time.time() - t0:.0f}s)")

    def agg(path):
        vals = []
        for r in rec:
            v = r
            for k in path:
                v = v[k]
            vals.append(v)
        return mean_ci(vals)
    keys = ["mean_h", "median_h", "p90_h", "wrong_team", "repeat", "eff_h", "approval_h", "selfhelp", "auto", "handled_mean_h"]
    summary = {}
    for grp in ("pilot_old", "pilot_new", "control_old", "control_new"):
        summary[grp] = {k: agg([grp, k]) for k in keys}
    summary["company_old"] = {k: agg(["company_old", k]) for k in ("weighted", "simple")}
    summary["company_new"] = {k: agg(["company_new", k]) for k in ("weighted", "simple")}
    summary["saving_pilot_h"] = mean_ci([r["pilot_old"]["mean_h"] - r["pilot_new"]["mean_h"] for r in rec])
    summary["saving_company_weighted_h"] = mean_ci([r["company_old"]["weighted"] - r["company_new"]["weighted"] for r in rec])
    summary["control_vs_treated_h"] = mean_ci([r["control_new"]["mean_h"] - r["pilot_new"]["mean_h"] for r in rec])
    summary["rl"] = dict(mean_wait_h=mean_ci([r["rl"]["mean_wait_h"] for r in rec]), util=mean_ci([r["rl"]["util"] for r in rec]),
                         tickets_per_week=mean_ci([r["rl"]["n"] / tl["live_weeks"] for r in rec]))
    summary["cat_company"] = {c: dict(old=agg(["cat_old", c]), new=agg(["cat_new", c])) for c in cfg["brief"]}
    out = dict(reps=reps, summary=summary, series=series, **main_extra)
    with open(os.path.join(RES, "main.json"), "w") as f:
        json.dump(out, f, indent=1)
    s = summary
    print(f"\nPILOT categories (Other + VPN), weeks {tl['warmup_weeks'] + tl['measure_from_live_week'] - 1 - tl['warmup_weeks'] + 1}-{tl['live_weeks']} of go-live, {reps} independent streams")
    print(f"  old process      {s['pilot_old']['mean_h']['mean']:.2f} h   new pipeline {s['pilot_new']['mean_h']['mean']:.2f} h   saving {s['saving_pilot_h']['mean']:.2f} h "
          f"[{s['saving_pilot_h']['lo']:.2f}, {s['saving_pilot_h']['hi']:.2f}]")
    print(f"  company weighted {s['company_old']['weighted']['mean']:.2f} -> {s['company_new']['weighted']['mean']:.2f} h; simple {s['company_old']['simple']['mean']:.2f} -> {s['company_new']['simple']['mean']:.2f} h")
    print(f"  wrong-team rate  {100 * s['pilot_old']['wrong_team']['mean']:.1f}% -> {100 * s['pilot_new']['wrong_team']['mean']:.1f}%   repeat {100 * s['pilot_old']['repeat']['mean']:.1f}% -> {100 * s['pilot_new']['repeat']['mean']:.1f}%")
    return out


# ------------------------------------------------------------------------------------------ ablation
def exp_ablation(world, reps=4):
    order = ["routing", "selfhelp", "expert", "approval", "closeloop"]
    configs = {"old process": None}
    on = {k: False for k in order}
    for k in order:
        on = dict(on, **{k: True})
        configs["+ " + k] = dict(on)
    for k in order:
        configs["full without " + k] = dict(sim.FULL, **{k: False})
    configs["do-nothing (all components off)"] = dict(sim.OFF)
    configs["perfect routing oracle (full pipeline)"] = ("oracle", dict(sim.FULL))
    configs["perfect routing only"] = ("oracle", dict(sim.OFF, routing=True))
    acc = {k: [] for k in configs}
    for r in range(reps):
        ds, P = replicate(world, r)
        cfg = world["cfg"]
        old = sim.run(ds, P, world["w"], world["agents"], world["skills"], cfg, active=False)
        _, treated0, _ = pilot_window(world, ds, old, sim.run(ds, P, world["w"], world["agents"], world["skills"], cfg, mode=sim.FULL, active=True))
        for name, mode in configs.items():
            if mode is None:
                res, Pm = old, P
            else:
                Pm = oracle_P(ds) if isinstance(mode, tuple) else P
                md = mode[1] if isinstance(mode, tuple) else mode
                res = sim.run(ds, Pm, world["w"], world["agents"], world["skills"], cfg, mode=dict(md), active=True)
            S = sim.summarize(ds, res, cfg, mask=treated0)
            acc[name].append(S)
        print(f"ablation rep {r} done")
    out = {k: dict(mean_h=mean_ci([s["mean_h"] for s in v]), eff_h=mean_ci([s["eff_h"] for s in v]),
                   wrong_team=mean_ci([s["wrong_team"] for s in v]), repeat=mean_ci([s["repeat"] for s in v]),
                   approval_h=mean_ci([s["approval_h"] or 0 for s in v]), selfhelp=mean_ci([s["selfhelp"] for s in v]))
           for k, v in acc.items()}
    with open(os.path.join(RES, "ablation.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"{'configuration':42s} {'pilot mean h':>13s} {'eff. h (+repeats)':>18s} {'wrong-team':>11s}")
    for k, v in out.items():
        print(f"{k:42s} {v['mean_h']['mean']:13.2f} {v['eff_h']['mean']:18.2f} {100 * v['wrong_team']['mean']:10.1f}%")
    return out


# ------------------------------------------------------------------------------------------ sensitivity
def exp_sensitivity(world, reps=3):
    base_cfg = world["cfg"]
    sweeps = [
        ("Classifier confidence gate", "pipeline.gate", [0.60, 0.70, 0.85, 0.95]),
        ("Routing Lead minutes per ticket", "pipeline.routing_lead.minutes_per_ticket", [2.5, 5, 10, 20]),
        ("Self-help success (x assumed rate)", "pipeline.selfhelp.success_scale", [0.0, 0.5, 1.0, 1.5]),
        ("Employees who try self-help", "pipeline.selfhelp.attempt_prob", [0.4, 0.65, 0.85, 1.0]),
        ("Expert queue cap (working h)", "pipeline.expert.queue_cap_h", [0.0, 0.25, 1.0, 2.0, 4.0]),
        ("Expert score noise", "pipeline.expert.estimate_noise", [0.05, 0.15, 0.5, 1.0]),
        ("Agent skill spread", "process.skill_sigma", [0.0, 0.1, 0.25, 0.4]),
        ("Reminder works (share)", "pipeline.approval_new.reminder_resp_prob", [0.0, 0.2, 0.45, 0.7]),
        ("Requests still incomplete (fast lane)", "pipeline.approval_new.incomplete_prob", [0.05, 0.15, 0.3, 0.45]),
        ("Hand-off wait after wrong team (h)", "process.handoff_h", [1.5, 3.0, 6.0, 9.0]),
        ("Repeat reduction from close-the-loop", "pipeline.closeloop.repeat_reduction", [0.0, 0.15, 0.30, 0.50]),
    ]
    res_all = []
    streams = [replicate(world, r) for r in range(reps)]
    base_old = [sim.run(ds, P, world["w"], world["agents"], world["skills"], base_cfg, active=False) for ds, P in streams]
    for title, path, values in sweeps:
        sec, *keys = path.split(".")
        rows = []
        for v in values:
            c2 = copy.deepcopy(base_cfg)
            tgt = c2[sec]
            for k in keys[:-1]:
                tgt = tgt[k]
            tgt[keys[-1]] = v
            skills = sim.make_skills(world["agents"], c2) if keys[-1] == "skill_sigma" else world["skills"]
            sav, newh, oldh, eff = [], [], [], []
            for (ds, P), old0 in zip(streams, base_old):
                old = old0 if path.startswith("pipeline") else sim.run(ds, P, world["w"], world["agents"], skills, c2, active=False)
                new = sim.run(ds, P, world["w"], world["agents"], skills, c2, mode=sim.FULL, active=True)
                _, tr, _ = pilot_window(world, ds, old, new)
                a, b = sim.summarize(ds, old, c2, mask=tr), sim.summarize(ds, new, c2, mask=tr)
                oldh.append(a["mean_h"]); newh.append(b["mean_h"]); sav.append(a["mean_h"] - b["mean_h"]); eff.append(b["eff_h"])
            rows.append(dict(value=v, old=float(np.mean(oldh)), new=float(np.mean(newh)), saving=float(np.mean(sav)),
                             base=bool(abs(v - _get(base_cfg, path)) < 1e-9)))
            print(f"{title:42s} = {v:<6} old {np.mean(oldh):5.1f} new {np.mean(newh):5.1f} saving {np.mean(sav):5.1f}")
        res_all.append(dict(title=title, path=path, rows=rows))
    with open(os.path.join(RES, "sensitivity.json"), "w") as f:
        json.dump(res_all, f, indent=1)
    return res_all


def _get(cfg, path):
    for k in path.split("."):
        cfg = cfg[k]
    return cfg


if __name__ == "__main__":
    world = load_world()
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else None
    {"main": exp_main, "ablation": exp_ablation, "sensitivity": exp_sensitivity}[which](world, *([reps] if reps else []))
