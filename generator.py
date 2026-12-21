"""Synthetic ticket generator calibrated to the case-study table (volumes, wrong routing, ...).

Each ticket carries hidden ground truth (true issue type / team) plus what the employee
sees and types (category picked, free text, smart-form answers). Per-ticket random numbers
(U, Z) are stored with the data so the OLD and NEW process use identical randomness
(common random numbers) and any difference between them comes from the process itself.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
import yaml

from taxonomy import (CLOSERS, DEFAULT_TEAM, DETAILS, MENTIONS, MIX, OPENERS, PRIV_DETAILS, SYSTEMS, TEAMS, TYPES,
                      TYPE_NAMES, TYPE_TEAM, VAGUE)

HERE = os.path.dirname(os.path.abspath(__file__))
CATS = list(DEFAULT_TEAM)
U_COLS = ["ctrl", "incomplete", "late", "late_mag", "sh_attempt", "sh_success", "bounce2", "wrong_team2",
          "repeat", "rl_acc", "rl_team", "rem", "rl_wait"]
Z_COLS = ["work", "tri", "hand", "appr_base", "back_forth", "backup", "tri2", "hand2", "rl"]
UI = {n: i for i, n in enumerate(U_COLS)}
ZI = {n: i for i, n in enumerate(Z_COLS)}
SEEN = 6                                   # symptoms 0..5 are "seen", 6..7 are "unseen"


def load_config(path=None):
    with open(path or os.path.join(HERE, "config.yaml")) as f:
        return yaml.safe_load(f)


def _choice(rng, weights: dict, size):
    keys = list(weights)
    p = np.array([weights[k] for k in keys], float)
    return np.array(keys, dtype=object)[rng.choice(len(keys), size=size, p=p / p.sum())]


def _typo(s, rng):
    words = s.split()
    for _ in range(rng.integers(1, 3)):
        i = rng.integers(len(words))
        w = words[i]
        if len(w) > 3:
            j = rng.integers(1, len(w) - 1)
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:] if rng.random() < 0.5 else w[:j] + w[j + 1:]
            words[i] = w
    return " ".join(words)


def _form_system(rng, tname, g, vague=False):
    if rng.random() < (g["form_dont_know_if_vague"] if vague else g["form_dont_know"]):
        return "notsure"
    if rng.random() < g["form_system_error"]:
        return SYSTEMS[rng.integers(len(SYSTEMS) - 1)]
    prim, sec, p = TYPES[tname]["sys"]
    return prim if rng.random() < p else sec


def _device(rng, tname):
    if tname in ("email_sync_issue", "mailbox_full", "calendar_meeting_issue"):
        p = [.5, .4, .1]
    elif tname in ("meeting_room_av", "peripheral_request"):
        p = [.3, .0, .7]
    else:
        p = [.75, .10, .15]
    return ["corp_laptop", "personal_phone", "other"][rng.choice(3, p=p)]


def make_ticket_text(rng, tname, vague, unseen, g):
    """Returns (description, form_error)."""
    t = TYPES[tname]
    body = VAGUE[rng.integers(len(VAGUE))] if vague else t["symptoms"][
        (SEEN + rng.integers(2)) if unseen else rng.integers(SEEN)]
    parts = [OPENERS[rng.integers(len(OPENERS))], body + "."]
    if rng.random() < 0.6:
        parts.append(PRIV_DETAILS[rng.integers(4)] if (t["priv"] and rng.random() < 0.5) else DETAILS[rng.integers(len(DETAILS))])
    if rng.random() < g["mention_rate"]:
        parts.append(MENTIONS[rng.integers(len(MENTIONS))])
    parts.append(CLOSERS[rng.integers(len(CLOSERS))])
    text = " ".join(p for p in parts if p)
    if rng.random() < g["typo_rate"]:
        text = _typo(text, rng)
    err = ""
    if t["errors"][0] and rng.random() < g["form_error_present"]:
        err = t["errors"][rng.integers(2)]
    return text, err


def generate(cfg, weeks, seed, unseen_share=0.0, text_cats=None, cats=None, gen_override=None):
    """Generate `weeks` of tickets. Returns dict(df=DataFrame, U=ndarray, Z=ndarray)."""
    rng = np.random.default_rng(seed)
    g = dict(cfg["generator"])
    g.update(gen_override or {})
    cats = cats or CATS
    text_cats = set(text_cats if text_cats is not None else cfg["pilot_categories"])
    off = cfg["calendar"]["offhours_arrival_share"]
    d0, d1 = cfg["calendar"]["day_start"], cfg["calendar"]["day_end"]
    rows = []
    for w in range(weeks):
        for c in cats:
            b = cfg["brief"][c]
            n = rng.poisson(b["volume"])
            if n == 0:
                continue
            wrong = rng.random(n) < b["wrong_pct"] / 100
            tnames = np.empty(n, dtype=object)
            tnames[wrong] = _choice(rng, MIX[c]["wrong"], wrong.sum())
            tnames[~wrong] = _choice(rng, MIX[c]["correct"], (~wrong).sum())
            is_off = rng.random(n) < off
            arr = np.where(is_off, rng.uniform(0, 168, n),
                           rng.integers(0, 5, n) * 24 + rng.uniform(d0, d1, n)) + w * 168
            vs = g["vague_share"].get(c, g["vague_share"]["default"])
            for i in range(n):
                tn = tnames[i]
                vague = rng.random() < vs
                unseen = (not vague) and rng.random() < unseen_share
                if c in text_cats:
                    text, err = make_ticket_text(rng, tn, vague, unseen, g)
                else:
                    text, err = "", ""
                rows.append((w, arr[i], c, bool(wrong[i]), tn, vague, unseen, text,
                             _form_system(rng, tn, g, vague), err, _device(rng, tn)))
    df = pd.DataFrame(rows, columns=["week", "arrival_h", "category", "wrong", "true_type", "vague", "unseen",
                                     "text", "form_system", "form_error", "form_device"])
    df = df.sort_values("arrival_h", kind="stable").reset_index(drop=True)
    df.insert(0, "ticket_id", np.arange(len(df)))
    df["true_team"] = df.true_type.map(TYPE_TEAM)
    df["default_team"] = df.category.map(DEFAULT_TEAM)
    df["privileged"] = df.true_type.map(lambda t: TYPES[t]["priv"])
    df["type_idx"] = df.true_type.map(TYPE_NAMES.index)
    df["team_idx"] = df.true_team.map(TEAMS.index)
    df["default_idx"] = df.default_team.map(TEAMS.index)
    df["cat_idx"] = df.category.map(CATS.index)
    U = rng.random((len(df), len(U_COLS)))
    Z = rng.standard_normal((len(df), len(Z_COLS)))
    return dict(df=df, U=U, Z=Z)


def validate(ds, cfg, weeks):
    df = ds["df"]
    print(f"{len(df):,} tickets over {weeks} weeks")
    print(f"{'category':24s} {'wk vol':>7s} {'(brief)':>8s} {'wrong%':>7s} {'(brief)':>8s} {'vague%':>7s} {'privil%':>8s}")
    for c in df.category.unique():
        d = df[df.category == c]
        b = cfg["brief"][c]
        print(f"{c:24s} {len(d) / weeks:7.0f} {b['volume']:8d} {100 * d.wrong.mean():7.1f} {b['wrong_pct']:8d} "
              f"{100 * d.vague.mean():7.1f} {100 * d.privileged.mean():8.1f}")
    if len(df.category.unique()) == len(CATS):
        print(f"overall wrong-team share: {100 * df.wrong.mean():.1f}%  (brief: 2,924/12,000 = 24.4%)")


def main():
    cfg = load_config()
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    tl = cfg["timeline"]
    hist = generate(cfg, tl["history_weeks"], cfg["seed"], unseen_share=0.0, cats=cfg["pilot_categories"])
    print("== HISTORY (pilot categories, seen phrasing only)")
    validate(hist, cfg, tl["history_weeks"])
    weeks = tl["warmup_weeks"] + tl["live_weeks"]
    stream = generate(cfg, weeks, cfg["seed"] + 1, unseen_share=cfg["generator"]["unseen_phrase_share_live"])
    print("\n== SIMULATION STREAM (all categories; text for pilot categories)")
    validate(stream, cfg, weeks)
    test = generate(cfg, 4, cfg["seed"] + 2, unseen_share=cfg["generator"]["unseen_phrase_share_live"],
                    cats=cfg["pilot_categories"])
    for name, ds in (("history", hist), ("stream", stream), ("test", test)):
        joblib.dump(ds, os.path.join(HERE, "data", f"{name}.joblib"))
    print("\nexample tickets:")
    ex = stream["df"][stream["df"].category.isin(cfg["pilot_categories"])].sample(6, random_state=1)
    for _, r in ex.iterrows():
        print(f"  [{r.category} -> truth: {r.true_type}/{r.true_team}] {r.text!r} | form: {r.form_system}, {r.form_error!r}")


if __name__ == "__main__":
    main()
