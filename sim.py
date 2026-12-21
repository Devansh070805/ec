"""Event simulation of the employee support desk (old process vs proposed pipeline).

* Time is simulated in WORKING hours (Mon-Fri 09-18). Elapsed hours reported to the user are
  converted back to real clock hours, so nights and weekends count (as in the brief's 18 h).
* Each team has a pool of agents (pull: next free agent) -- the NEW process may instead push a
  ticket to the best-scoring expert whose backlog is short.
* Wrong-team tickets are triaged, wait for a hand-off, then move on (sometimes to another wrong team).
* Privileged requests need a human approver; the NEW fast lane only removes waiting, never the person.
* Savings are NOT hard-coded: they come out of these mechanics. Parameters are in config.yaml.
"""
import copy
import heapq
import math

import numpy as np

from generator import UI, ZI
from models import N_TYPES, team_proba
from taxonomy import DEFAULT_TEAM, TEAMS, TYPE_NAMES, TYPES

NT = len(TEAMS)
SH = np.array([TYPES[t]["sh"] for t in TYPE_NAMES])
PRIV = np.array([TYPES[t]["priv"] for t in TYPE_NAMES])
TYPE_TEAM_IDX = np.array([TEAMS.index(TYPES[t]["team"]) for t in TYPE_NAMES])
WORK_PRIOR = np.array([TYPES[t]["work"] for t in TYPE_NAMES])

FULL = dict(routing=True, selfhelp=True, expert=True, approval=True, closeloop=True)
OFF = dict(routing=False, selfhelp=False, expert=False, approval=False, closeloop=False)


def _deep_update(d, u):
    for k, v in u.items():
        if isinstance(v, dict):
            _deep_update(d.setdefault(k, {}), v)
        else:
            d[k] = v


def LN(z, sigma):                      # lognormal with mean 1
    return math.exp(sigma * z - 0.5 * sigma * sigma)


class Calendar:
    def __init__(self, d0, d1):
        self.d0, self.H = float(d0), float(d1 - d0)
        self.week_h = 5 * self.H

    def to_tau(self, t):
        wk = int(t // 168)
        w = t - wk * 168
        day = int(w // 24)
        if day > 4:
            inw = self.week_h
        else:
            h = w - 24 * day
            inw = self.H * day + (0.0 if h < self.d0 else (self.H if h > self.d0 + self.H else h - self.d0))
        return wk * self.week_h + inw

    def to_real(self, tau):
        wk = int(tau // self.week_h)
        r = tau - wk * self.week_h
        day = min(int(r // self.H), 4)
        return wk * 168.0 + 24 * day + self.d0 + (r - self.H * day)


# ------------------------------------------------------------------ capacity
def size_agents(df, w, cfg):
    """Agents per team so that the OLD process runs at the target utilisation."""
    pr = cfg["process"]
    weeks = df.week.max() + 1
    load = np.zeros(NT)
    np.add.at(load, df.team_idx.values, w[df.type_idx.values])
    wrong = df[df.wrong]
    np.add.at(load, wrong.default_idx.values, pr["triage_h"] * (1 + pr["second_bounce_prob"]))
    cal = cfg["calendar"]
    cap = 5 * (cal["day_end"] - cal["day_start"])
    return np.maximum(2, np.ceil(load / weeks / (cap * pr["target_utilization"]))).astype(int)


def make_skills(agents, cfg, seed=11):
    """skills[team] = array (n_agents, n_types); 1.0 = average agent, <1 faster."""
    rng = np.random.default_rng(seed)
    s = cfg["process"]["skill_sigma"]
    return [np.exp(s * rng.standard_normal((n, N_TYPES)) - 0.5 * s * s) for n in agents]


def repeat_multipliers(cfg):
    """p(repeat | bounced) = rate*m_b ; p(repeat | not bounced) = rate*m_nb, averaging to the brief's rate."""
    mb = cfg["process"]["repeat"]["bounce_multiplier"]
    return {c: (mb, max(0.05, (1 - mb * b["wrong_pct"] / 100) / (1 - b["wrong_pct"] / 100))) for c, b in cfg["brief"].items()}


# ------------------------------------------------------------------ the simulation
def run(ds, P, w, agents, skills, cfg, mode=None, active=False, seed=0, pause_weeks=()):
    """Run one arm. `mode` switches pipeline components; `active=False` = everybody on the OLD process."""
    cfg = copy.deepcopy(cfg)
    mode = dict(mode if mode is not None else FULL)
    _deep_update(cfg, mode.pop("override", {}))
    pr, pl, tl = cfg["process"], cfg["pipeline"], cfg["timeline"]
    cal = Calendar(cfg["calendar"]["day_start"], cfg["calendar"]["day_end"])
    df, U, Z = ds["df"], ds["U"], ds["Z"]
    n = len(df)
    rng = np.random.default_rng(seed + 1000)
    warm = tl["warmup_weeks"]

    arr_real = df.arrival_h.values
    true_t, type_i, dflt = df.team_idx.values, df.type_idx.values, df.default_idx.values
    priv = df.privileged.values
    week = df.week.values
    pilot = df.category.isin(cfg["pilot_categories"]).values
    new = (pilot & (week >= warm) & (U[:, UI["ctrl"]] >= tl["control_group_share"])) if active else np.zeros(n, bool)
    if len(pause_weeks):                                  # automation paused: these weeks run on the OLD process
        new &= ~np.isin(week, list(pause_weeks))

    if active and any(mode.get(k) for k in ("routing", "selfhelp", "expert")):
        Pm = np.nan_to_num(P, nan=0.0)
        pred_type = Pm.argmax(1)
        Pt = team_proba(Pm)
        pred_team, conf = Pt.argmax(1), Pt.max(1)
    else:
        pred_type = pred_team = conf = np.zeros(n, int)

    # per-ticket repeat probabilities (old process); bounce status decides which multiplier applies
    mult = repeat_multipliers(cfg)
    rate = df.category.map(lambda c: cfg["brief"][c]["repeat_pct"] / 100).values
    m_b = df.category.map(lambda c: mult[c][0]).values
    m_nb = df.category.map(lambda c: mult[c][1]).values

    free = [[0.0] * int(a) for a in agents]
    if active and mode.get("routing") and pl["routing_lead_takes_agent_from"] in TEAMS:
        k = TEAMS.index(pl["routing_lead_takes_agent_from"])
        free[k] = free[k][:-1]
    sk = [s.tolist() for s in skills]
    sk_np = skills
    rl_free, rl_wait_sum, rl_n, rl_busy = 0.0, 0.0, 0, 0.0

    tau0 = np.zeros(n)
    comp = np.full(n, np.nan)
    bounces = np.zeros(n, int)
    appr = np.full(n, np.nan)
    selfhelp = np.zeros(n, bool)
    auto = np.zeros(n, bool)
    via_rl = np.zeros(n, bool)
    heap, seq = [], 0

    sg_w, tri, hand, p2 = pr["work_sigma"], pr["triage_h"], pr["handoff_h"], pr["second_bounce_prob"]
    ao, an = pr["approval_old"], pl["approval_new"]
    tscale = np.array([ao.get("type_scale", {}).get(t, 1.0) for t in TYPE_NAMES])
    sh = pl["selfhelp"]
    rl_svc = pl["routing_lead"]["minutes_per_ticket"] / 60
    Ul, Zl = U.tolist(), Z.tolist()
    form_on = active and (mode.get("routing") or mode.get("selfhelp"))

    def approval(i, is_new):
        u, z = Ul[i], Zl[i]
        sc = ao["scale"] * tscale[type_i[i]]
        base = sc * ao["base_h"] * LN(z[ZI["appr_base"]], 0.8)
        extra = -sc * ao["late_extra_h"] * math.log(1 - u[UI["late_mag"]]) if u[UI["late"]] < ao["late_prob"] else 0.0
        t0 = base + extra
        bf = sc * ao["back_forth_h"] * LN(z[ZI["back_forth"]], 0.5)
        if not (is_new and mode.get("approval")):
            return (bf if u[UI["incomplete"]] < ao["incomplete_prob"] else 0.0) + t0
        t = t0
        if t0 > an["reminder_h"]:
            if u[UI["rem"]] < an["reminder_resp_prob"]:
                t = min(t0, an["reminder_h"] + 0.3 + 1.2 * u[UI["rl_wait"]])
            elif t0 > an["backup_h"]:
                t = min(t0, an["backup_h"] + an["backup_resp_h"] * LN(z[ZI["backup"]], 0.5))
        t = min(t, an["cap_h"] + 1.0)
        return (bf if u[UI["incomplete"]] < an["incomplete_prob"] else 0.0) + t

    # ---------------- seed the event heap
    for i in range(n):
        u = Ul[i]
        t_create = arr_real[i]
        if new[i]:
            if form_on:
                t_create += pl["form_time_h"]
            if mode.get("selfhelp"):
                pt = pred_type[i]
                if SH[pt] > 0 and u[UI["sh_attempt"]] < sh["attempt_prob"]:
                    ok_p = min(1.0, SH[type_i[i]] * sh["success_scale"]) if pt == type_i[i] else sh["wrong_article_success"]
                    if u[UI["sh_success"]] < ok_p:
                        selfhelp[i] = True
                        comp[i] = t_create + sh["success_time_h"]
                        continue
                    t_create += sh["fail_time_h"]
        tau = cal.to_tau(t_create)
        tau0[i] = tau
        if new[i] and mode.get("routing"):
            if conf[i] >= pl["gate"]:
                auto[i] = True
                heap.append((tau, i, 0, int(pred_team[i])))
            else:
                via_rl[i] = True
                heap.append((tau, i, 1, -1))
        else:
            heap.append((tau, i, 0, int(dflt[i])))
    heapq.heapify(heap)
    seq = n

    # ---------------- event loop
    while heap:
        tau, i, kind, team = heapq.heappop(heap)
        u, z = Ul[i], Zl[i]
        if kind == 1:                                   # Routing Lead decides the team
            start = max(tau, rl_free)
            svc = rl_svc * LN(z[ZI["rl"]], 0.5)
            rl_free = start + svc
            rl_wait_sum += start - tau
            rl_n += 1
            rl_busy += svc
            if u[UI["rl_acc"]] < pl["routing_lead"]["accuracy"]:
                tm = int(true_t[i])
            else:
                others = [t for t in range(NT) if t != true_t[i]]
                tm = others[int(u[UI["rl_team"]] * len(others))]
            heapq.heappush(heap, (rl_free, i, 0, tm))
            continue
        f = free[team]
        if team == true_t[i]:                           # the right team works on it
            ty = type_i[i]
            S = w[ty] * LN(z[ZI["work"]], sg_w)
            if new[i] and mode.get("expert"):
                cap = pl["expert"]["queue_cap_h"]
                est = pl["expert"]["estimate_noise"]
                pt = pred_type[i]
                best, best_s = -1, 1e18
                for a, fa in enumerate(f):
                    if fa - tau <= cap:
                        s_ = sk[team][a][pt] * math.exp(est * rng.standard_normal())
                        if s_ < best_s:
                            best, best_s = a, s_
                a = best if best >= 0 else min(range(len(f)), key=f.__getitem__)
            else:
                a = min(range(len(f)), key=f.__getitem__)
            S *= sk[team][a][ty]
            fin = max(tau, f[a]) + S
            f[a] = fin
            if priv[i]:
                r = approval(i, new[i])
                appr[i] = r
                fin = fin + r + 0.25
            comp[i] = cal.to_real(fin)
        else:                                           # wrong team: triage, then hand off
            bounces[i] += 1
            b = bounces[i]
            S = tri * LN(z[ZI["tri" if b == 1 else "tri2"]], 0.5)
            a = min(range(len(f)), key=f.__getitem__)
            fin = max(tau, f[a]) + S
            f[a] = fin
            if b == 1:
                nxt = int(true_t[i])
                if u[UI["bounce2"]] < p2:
                    others = [t for t in range(NT) if t != team and t != true_t[i]]
                    nxt = others[int(u[UI["wrong_team2"]] * len(others))]
                heapq.heappush(heap, (fin + hand * LN(z[ZI["hand"]], 0.7), i, 0, nxt))
            elif b == 2 and new[i] and mode.get("routing"):
                via_rl[i] = True
                heapq.heappush(heap, (fin, i, 1, -1))
            else:
                heapq.heappush(heap, (fin + hand * LN(z[ZI["hand2"]], 0.7), i, 0, int(true_t[i])))

    elapsed = comp - arr_real
    # repeat contacts
    p_rep = rate * np.where(bounces > 0, m_b, m_nb)
    if active and mode.get("closeloop"):
        p_rep = np.where(new, p_rep * (1 - pl["closeloop"]["repeat_reduction"]), p_rep)
    repeat = U[:, UI["repeat"]] < p_rep
    return dict(elapsed=elapsed, comp=comp, bounces=bounces, appr=appr, selfhelp=selfhelp, auto=auto, via_rl=via_rl,
                new=new, repeat=repeat, p_rep=p_rep,
                rl=dict(mean_wait_h=rl_wait_sum / max(rl_n, 1), n=rl_n, busy_h=rl_busy, util=rl_busy / max(1e-9, (tl["live_weeks"] * 45))),
                agents=[len(x) for x in free])


# ------------------------------------------------------------------ metrics
def summarize(ds, res, cfg, from_week=None, to_week=None, cats=None, mask=None):
    df = ds["df"]
    wk = df.week.values
    m = np.ones(len(df), bool)
    if from_week is not None:
        m &= wk >= from_week
    if to_week is not None:
        m &= wk <= to_week
    if cats is not None:
        m &= df.category.isin(cats).values
    if mask is not None:
        m &= mask
    e = res["elapsed"][m]
    rew = cfg["process"]["repeat"]["rework_h"]
    ap = res["appr"][m]
    handled = ~res["selfhelp"][m]
    return dict(n=int(m.sum()), mean_h=float(e.mean()), median_h=float(np.median(e)), p90_h=float(np.percentile(e, 90)),
                wrong_team=float((res["bounces"][m] > 0).mean()), repeat=float(res["repeat"][m].mean()),
                eff_h=float((e + rew * res["repeat"][m]).mean()),
                approval_h=float(np.nanmean(ap)) if np.isfinite(ap).any() else None,
                selfhelp=float(res["selfhelp"][m].mean()), auto=float(res["auto"][m].mean()),
                handled_mean_h=float(e[handled].mean()) if handled.any() else None,
                selfhelp_mean_h=float(e[~handled].mean()) if (~handled).any() else None)


def category_means(ds, res, cfg, from_week):
    df = ds["df"]
    m = df.week.values >= from_week
    out = {}
    for c in cfg["brief"]:
        mm = m & (df.category.values == c)
        out[c] = float(res["elapsed"][mm].mean())
    return out


def company_averages(cat_means, cfg):
    vols = np.array([cfg["brief"][c]["volume"] for c in cat_means])
    v = np.array(list(cat_means.values()))
    return float((v * vols).sum() / vols.sum()), float(v.mean())


def open_tickets(ds, res, cfg, week_end_index, cats=None, older_than=None):
    """Tickets arrived before the end of week `week_end_index` and not yet closed (the 'unresolved' guardrail)."""
    df = ds["df"]
    s = (week_end_index + 1) * 168.0
    m = (df.arrival_h.values <= s) & (res["comp"] > s)
    if cats is not None:
        m &= df.category.isin(cats).values
    if older_than is not None:
        m &= (s - df.arrival_h.values) > older_than
    return int(m.sum())
