"""Routing models: TF-IDF + logistic regression predicting the true ISSUE TYPE (25 classes).
Team probabilities are the sum of the type probabilities of each team. A temperature is
fitted on a validation split so that "85% confident" really means about 85% right.
The same type model also drives self-help article suggestions and expert matching.
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from generator import HERE, load_config
from taxonomy import DEFAULT_TEAM, RULES, TEAMS, TYPE_NAMES, TYPE_TEAM

N_TYPES = len(TYPE_NAMES)
TYPE_TO_TEAM_IDX = np.array([TEAMS.index(TYPE_TEAM[t]) for t in TYPE_NAMES])


def build_text(df, use_form=True, use_cat=True):
    s = df.text.astype(str)
    if use_form:
        s = s + " || " + df.form_error.astype(str) + " || sys_" + df.form_system + " dev_" + df.form_device
    if use_cat:
        s = s + " cat_" + df.category
    return s


def team_proba(P_type):
    out = np.zeros((len(P_type), len(TEAMS)))
    for k in range(len(TEAMS)):
        out[:, k] = P_type[:, TYPE_TO_TEAM_IDX == k].sum(1)
    return out


class RoutingModel:
    def __init__(self, C=8.0, use_form=True, use_cat=True, seed=0):
        self.C, self.use_form, self.use_cat, self.seed = C, use_form, use_cat, seed

    def fit(self, df, max_rows=None):
        if max_rows and len(df) > max_rows:
            df = df.iloc[-max_rows:]
        rng = np.random.default_rng(self.seed)
        val = rng.random(len(df)) < 0.15
        X = build_text(df, self.use_form, self.use_cat)
        y = df.type_idx.values
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        Xtr = self.vec.fit_transform(X[~val])
        self.clf = LogisticRegression(C=self.C, max_iter=300)
        self.clf.fit(Xtr, y[~val])
        logits = self.clf.decision_function(self.vec.transform(X[val]))
        yv = np.searchsorted(self.clf.classes_, y[val])
        ok = np.isin(y[val], self.clf.classes_)
        def nll(T):
            p = softmax(logits[ok] / T, axis=1)
            return -np.log(p[np.arange(ok.sum()), yv[ok]] + 1e-12).mean()
        self.T = float(minimize_scalar(nll, bounds=(0.3, 5), method="bounded").x)
        return self

    def predict_type_proba(self, df):
        logits = self.clf.decision_function(self.vec.transform(build_text(df, self.use_form, self.use_cat)))
        P = np.zeros((len(df), N_TYPES))
        P[:, self.clf.classes_] = softmax(logits / self.T, axis=1)
        return P

    def predict(self, df):
        Pt = self.predict_type_proba(df)
        return Pt, team_proba(Pt)


# ---------------------------------------------------------------- evaluation helpers
def rules_predict(df):
    out = []
    for txt, dflt in zip(df.text.str.lower(), df.default_team):
        out.append(next((tm for kw, tm in RULES if kw in txt), dflt))
    return np.array([TEAMS.index(t) for t in out])


def eval_team(Pteam, df, gate=0.85):
    pred, conf = Pteam.argmax(1), Pteam.max(1)
    ok = pred == df.team_idx.values
    auto = conf >= gate
    return dict(accuracy=float(ok.mean()), auto_share=float(auto.mean()),
                auto_accuracy=float(ok[auto].mean()) if auto.any() else None,
                low_conf_accuracy=float(ok[~auto].mean()) if (~auto).any() else None)


def coverage_curve(Pteam, df):
    pred, conf = Pteam.argmax(1), Pteam.max(1)
    ok = pred == df.team_idx.values
    rows = []
    for t in np.round(np.arange(0.50, 0.995, 0.025), 3):
        m = conf >= t
        rows.append(dict(threshold=float(t), auto_share=float(m.mean()),
                         auto_accuracy=float(ok[m].mean()) if m.any() else None))
    return rows


def reliability(Pteam, df, bins=10):
    pred, conf = Pteam.argmax(1), Pteam.max(1)
    ok = (pred == df.team_idx.values).astype(float)
    edges = np.linspace(0.2, 1.0, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi + (1e-9 if hi == 1.0 else 0))
        if m.sum() >= 20:
            rows.append(dict(conf=float(conf[m].mean()), acc=float(ok[m].mean()), n=int(m.sum())))
            ece += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return dict(bins=rows, ece=float(ece))


def confusion(Pteam, df):
    cm = np.zeros((len(TEAMS), len(TEAMS)), int)
    for a, b in zip(df.team_idx.values, Pteam.argmax(1)):
        cm[a, b] += 1
    return cm.tolist()


def main():
    cfg = load_config()
    gate, C, cap = cfg["pipeline"]["gate"], cfg["models"]["C"], cfg["models"]["max_train_rows"]
    hist = joblib.load(os.path.join(HERE, "data", "history.joblib"))["df"]
    stream = joblib.load(os.path.join(HERE, "data", "stream.joblib"))
    test = joblib.load(os.path.join(HERE, "data", "test.joblib"))["df"]
    sdf = stream["df"]
    tl = cfg["timeline"]
    metrics = {"gate": gate}

    # ---- 1. initial model + feature ablation on the held-out test set (20% unseen phrasing)
    variants = {"text only": dict(use_form=False, use_cat=False), "text + employee category": dict(use_form=False, use_cat=True),
                "text + smart form": dict(use_form=True, use_cat=False), "text + form + category (used)": dict(use_form=True, use_cat=True)}
    comp = {}
    t0 = time.time()
    models = {}
    for name, kw in variants.items():
        m = RoutingModel(C=C, **kw).fit(hist, cap)
        models[name] = m
        _, Pt = m.predict(test)
        comp[name] = eval_team(Pt, test, gate)
        print(f"{name:32s} acc={comp[name]['accuracy']:.3f} auto={comp[name]['auto_share']:.2f} auto_acc={comp[name]['auto_accuracy']:.3f}  ({time.time() - t0:.0f}s, T={m.T:.2f})")
    comp["today: employee category decides"] = dict(accuracy=float((test.default_team == test.true_team).mean()))
    comp["rules only (keywords)"] = dict(accuracy=float((rules_predict(test) == test.team_idx.values).mean()))
    metrics["routing_comparison"] = comp
    model0 = models["text + form + category (used)"]
    Pt0, Pteam0 = model0.predict(test)

    seen = ~test.unseen.values & ~test.vague.values
    unseen = test.unseen.values
    vague = test.vague.values
    metrics["initial_model"] = dict(
        overall=eval_team(Pteam0, test, gate),
        by_category={c: eval_team(Pteam0[(test.category == c).values], test[test.category == c], gate) for c in test.category.unique()},
        clear_seen_phrasing=eval_team(Pteam0[seen], test[seen], gate),
        unseen_phrasing=eval_team(Pteam0[unseen], test[unseen], gate),
        vague_text=eval_team(Pteam0[vague], test[vague], gate),
        coverage_curve=coverage_curve(Pteam0, test), reliability=reliability(Pteam0, test),
        confusion=confusion(Pteam0, test), temperature=model0.T,
        type_accuracy=float((Pt0.argmax(1) == test.type_idx.values).mean()))
    print("initial:", json.dumps(metrics["initial_model"]["overall"]), "ECE", round(metrics["initial_model"]["reliability"]["ece"], 3))

    # ---- 2. weekly retraining during the live weeks (uses only tickets that were already resolved)
    pilot = sdf.category.isin(cfg["pilot_categories"]).values
    n = len(sdf)
    P_retrain = np.full((n, N_TYPES), np.nan, np.float32)
    P_static = np.full((n, N_TYPES), np.nan, np.float32)
    curve = []
    weekly_models = []
    warm = tl["warmup_weeks"]
    for lw in range(tl["live_weeks"]):
        wk = warm + lw
        past = pd.concat([hist, sdf[pilot & (sdf.week.values < wk)]], ignore_index=True)
        m = RoutingModel(C=C, seed=lw).fit(past, cap)
        weekly_models.append(m)
        cur = pilot & (sdf.week.values == wk)
        P_retrain[cur] = m.predict_type_proba(sdf[cur])
        P_static[cur] = model0.predict_type_proba(sdf[cur])
        _, Pa = m.predict(test)
        _, Pb = Pt0, Pteam0
        curve.append(dict(live_week=lw + 1, retrained=eval_team(Pa, test, gate), static=eval_team(Pteam0, test, gate)))
        print(f"live week {lw + 1}: retrained acc={curve[-1]['retrained']['accuracy']:.3f} auto={curve[-1]['retrained']['auto_share']:.2f}"
              f" | static acc={curve[-1]['static']['accuracy']:.3f} auto={curve[-1]['static']['auto_share']:.2f}  ({time.time() - t0:.0f}s)")
        if lw == tl["live_weeks"] - 1:
            final_model = m
    metrics["weekly_retraining"] = curve
    # accuracy of what the live stream actually received
    for nm, P in (("live_retrained", P_retrain), ("live_static", P_static)):
        sel = pilot & (sdf.week.values >= warm)
        metrics[nm] = eval_team(team_proba(P[sel].astype(float)), sdf[sel], gate)

    joblib.dump(dict(model0=model0, final=final_model, variants=models, weekly=weekly_models), os.path.join(HERE, "data", "models.joblib"))
    joblib.dump(dict(retrain=P_retrain, static=P_static), os.path.join(HERE, "data", "predictions.joblib"))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    print("saved models, predictions and results/model_metrics.json")


if __name__ == "__main__":
    import models as _m          # so pickled models reference models.RoutingModel, not __main__
    _m.main()
