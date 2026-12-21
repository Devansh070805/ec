"""Stress scenarios.

  hard      harder data than the default (vaguer text, noisier forms, more new phrasing): do the conclusions hold?
  guardrail the classifier silently starts failing -> unresolved-ticket guardrail detects it -> automation pauses (Plan B)
"""
import copy
import json
import os
import sys

import joblib
import numpy as np

import sim
from experiments import RES, load_world, mean_ci, one_comparison, oracle_P, pilot_window, predict_stream, replicate
from generator import generate
from models import RoutingModel, eval_team, team_proba
from taxonomy import TEAMS, TYPE_NAMES, TYPE_TEAM

HARD = dict(vague_share={"other_unclear": 0.50, "vpn_access": 0.20, "default": 0.10}, mention_rate=0.40, typo_rate=0.40,
            form_system_error=0.15, form_dont_know=0.12, form_dont_know_if_vague=0.60, form_error_present=0.40)


def hard(world, reps=3):
    cfg = world["cfg"]
    tl = cfg["timeline"]
    ch = copy.deepcopy(cfg)
    ch["generator"].update(HARD)
    ch["generator"]["unseen_phrase_share_live"] = 0.40
    hist = generate(ch, tl["history_weeks"], cfg["seed"], cats=cfg["pilot_categories"])["df"]
    model = RoutingModel(C=cfg["models"]["C"]).fit(hist, cfg["models"]["max_train_rows"])      # trained once, not retrained
    test = generate(ch, 4, cfg["seed"] + 2, unseen_share=0.40, cats=cfg["pilot_categories"])["df"]
    acc = eval_team(model.predict(test)[1], test, cfg["pipeline"]["gate"])
    print("hard-mode classifier on held-out tickets:", {k: round(v, 3) for k, v in acc.items()})
    rows = []
    for r in range(reps):
        ds = generate(ch, tl["warmup_weeks"] + tl["live_weeks"], cfg["seed"] + 300 + r, unseen_share=0.40)
        df = ds["df"]
        P = np.full((len(df), len(TYPE_NAMES)), np.nan, np.float32)
        live = df.category.isin(cfg["pilot_categories"]).values & (df.week.values >= tl["warmup_weeks"])
        P[live] = model.predict_type_proba(df[live])
        out, old, new = one_comparison(world, ds, P, sim.FULL)
        rows.append(dict(old=out["pilot_old"]["mean_h"], new=out["pilot_new"]["mean_h"], wrong=out["pilot_new"]["wrong_team"],
                         auto=out["pilot_new"]["auto"], rl_wait=out["rl"]["mean_wait_h"], rl_n=out["rl"]["n"] / tl["live_weeks"]))
        print(f"hard rep {r}: pilot {rows[-1]['old']:.1f} -> {rows[-1]['new']:.1f} h, wrong-team {100 * rows[-1]['wrong']:.1f}%, "
              f"auto-routed {100 * rows[-1]['auto']:.0f}%, Routing Lead sees {rows[-1]['rl_n']:.0f}/week (wait {rows[-1]['rl_wait']:.2f} h)")
    res = dict(settings=HARD, unseen=0.40, classifier=acc,
               old=mean_ci([x["old"] for x in rows]), new=mean_ci([x["new"] for x in rows]),
               wrong=mean_ci([x["wrong"] for x in rows]), rl_per_week=mean_ci([x["rl_n"] for x in rows]),
               rl_wait=mean_ci([x["rl_wait"] for x in rows]))
    with open(os.path.join(RES, "hard.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def weekly_curve(world, ds, old, new, cfg, seed=9):
    rng = np.random.default_rng(seed)
    tl = cfg["timeline"]
    df, wk = ds["df"], ds["df"].week.values
    pilot = df.category.isin(cfg["pilot_categories"]).values
    rows = []
    for lw in range(tl["live_weeks"]):
        w = tl["warmup_weeks"] + lw
        m = pilot & (wk == w)
        tr, ct = m & new["new"], m & ~new["new"]
        # guardrail metric (computable at the end of the week): share of the week's tickets still open after 48 h
        end = (w + 1) * 168.0
        def open_share(res, mm):
            return float(((res["comp"][mm] > end) & ((end - df.arrival_h.values[mm]) > 0)).mean())
        auto_idx = np.where(m & new["auto"])[0]                    # the weekly hand-check: 50 auto-routed tickets
        samp = rng.choice(auto_idx, min(50, len(auto_idx)), replace=False) if len(auto_idx) else []
        hand = float(1 - (new["bounces"][samp] > 0).mean()) if len(samp) else None
        rows.append(dict(live_week=lw + 1, hand_check_acc=hand, old=float(old["elapsed"][tr].mean()), treated=float(new["elapsed"][tr].mean()),
                         control=float(new["elapsed"][ct].mean()), open_treated=open_share(new, tr), open_control=open_share(new, ct),
                         wrong_treated=float((new["bounces"][tr] > 0).mean())))
    return rows


def guardrail(world, degrade_from_live_week=3, share=0.4):
    cfg = world["cfg"]
    tl = cfg["timeline"]
    ds, P = replicate(world, 0)
    df = ds["df"]
    rng = np.random.default_rng(5)
    Pd = P.copy()
    start = tl["warmup_weeks"] + degrade_from_live_week - 1
    sel = np.where(df.category.isin(cfg["pilot_categories"]).values & (df.week.values >= start))[0]
    bad = sel[rng.random(len(sel)) < share]                       # model becomes confidently wrong for 40% of tickets
    for i in bad:
        t_true = df.team_idx.values[i]
        cands = [k for k, t in enumerate(TYPE_NAMES) if TEAMS.index(TYPE_TEAM[t]) != t_true]
        Pd[i] = 0.0
        Pd[i, cands[rng.integers(len(cands))]] = 1.0
    old = sim.run(ds, P, world["w"], world["agents"], world["skills"], cfg, active=False)
    healthy = sim.run(ds, P, world["w"], world["agents"], world["skills"], cfg, mode=sim.FULL, active=True)
    broken = sim.run(ds, Pd, world["w"], world["agents"], world["skills"], cfg, mode=sim.FULL, active=True)
    cur_b = weekly_curve(world, ds, old, broken, cfg)
    # detector 1 (deck, slide 7): unresolved tickets rise -> pause.   detector 2 (deck, risks): hand-check of 50 auto-routed tickets, < 7 in 10 right -> switch off
    unresolved_trigger = next((r["live_week"] for r in cur_b if r["open_treated"] > 1.25 * r["open_control"]), None)
    trigger = next((r["live_week"] for r in cur_b if r["hand_check_acc"] is not None and r["hand_check_acc"] < 0.70), None)
    paused_weeks = range(tl["warmup_weeks"] + trigger, tl["warmup_weeks"] + tl["live_weeks"]) if trigger else ()
    paused = sim.run(ds, Pd, world["w"], world["agents"], world["skills"], cfg, mode=sim.FULL, active=True, pause_weeks=paused_weeks)
    res = dict(degrade_from_live_week=degrade_from_live_week, share=share, trigger_week=trigger, unresolved_trigger_week=unresolved_trigger,
               healthy=weekly_curve(world, ds, old, healthy, cfg), broken=cur_b, paused=weekly_curve(world, ds, old, paused, cfg))
    # paused weeks run everything on the old process, so "treated" there = nobody; use the old-process mean for those weeks
    for r_p, r_o in zip(res["paused"], res["healthy"]):
        if trigger and r_p["live_week"] > trigger:
            pil = df.category.isin(cfg["pilot_categories"]).values & (df.week.values == tl["warmup_weeks"] + r_p["live_week"] - 1)
            r_p["treated"] = float(paused["elapsed"][pil].mean())
    # how bad must the failure be before switching everything off beats leaving the pipeline running?  (mean pilot hours, live weeks of degradation only)
    wk = df.week.values
    mm = df.category.isin(cfg["pilot_categories"]).values & (wk >= start)
    sev = []
    for sh in (0.0, 0.2, 0.4, 0.7, 1.0):
        P2 = P.copy()
        rr = np.random.default_rng(5)
        bad2 = sel[rr.random(len(sel)) < sh]
        for i in bad2:
            t_true = df.team_idx.values[i]
            cands = [k for k, t in enumerate(TYPE_NAMES) if TEAMS.index(TYPE_TEAM[t]) != t_true]
            P2[i] = 0.0
            P2[i, cands[rr.integers(len(cands))]] = 1.0
        r2 = sim.run(ds, P2, world["w"], world["agents"], world["skills"], cfg, mode=sim.FULL, active=True)
        trm = mm & r2["new"]
        sev.append(dict(share=sh, new_h=float(r2["elapsed"][trm].mean()), old_h=float(old["elapsed"][trm].mean())))
        print(f"  failure share {sh:.1f}: pipeline {sev[-1]['new_h']:.1f} h vs old process {sev[-1]['old_h']:.1f} h (degraded weeks)")
    res["severity"] = sev
    with open(os.path.join(RES, "guardrail.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"classifier degrades from live week {degrade_from_live_week}; unresolved-ticket rule trips after week {unresolved_trigger}; 50-ticket hand-check trips after week {trigger}")
    print(f"{'week':>4s} {'old':>6s} {'healthy':>8s} {'broken':>7s} {'paused':>7s} | hand-check accuracy (broken)")
    for h, b, p in zip(res["healthy"], res["broken"], res["paused"]):
        print(f"{h['live_week']:4d} {h['old']:6.1f} {h['treated']:8.1f} {b['treated']:7.1f} {p['treated']:7.1f} | {b['hand_check_acc']:.2f}")
    return res


if __name__ == "__main__":
    world = load_world()
    which = sys.argv[1]
    {"hard": hard, "guardrail": guardrail}[which](world)
