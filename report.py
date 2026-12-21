"""Builds report/figures/*.png and report/dashboard.html from results/*.json (run the experiments first)."""
import base64
import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sim
from experiments import load_world
from generator import HERE

R = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "report")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
NAVY, TEAL, AMBER, GREY, RED, LIGHT = "#1F2A44", "#1B998B", "#E8A33D", "#9AA5B1", "#C8553D", "#E8ECF1"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#55606E",
                     "axes.labelcolor": "#33404F", "xtick.color": "#33404F", "ytick.color": "#33404F", "figure.dpi": 140,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False})
J = lambda n: json.load(open(os.path.join(R, n)))
DECK = dict(pilot_old=23.3, pilot_new=9.0, company_old=17.05, company_new=12.9)
DECK_COMP = {"routing": 2.15, "selfhelp": 4.93, "expert": 4.97, "approval": 2.15, "repeats": 0.61}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_headline(m):
    s = m["summary"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = ["Pilot categories\n(Other + VPN)", "Whole company\n(volume-weighted)"]
    old = [s["pilot_old"]["mean_h"], s["company_old"]["weighted"]]
    new = [s["pilot_new"]["mean_h"], s["company_new"]["weighted"]]
    x = np.arange(2)
    for i, (grp, col, off) in enumerate(((old, RED, -0.19), (new, TEAL, 0.19))):
        vals = [g["mean"] for g in grp]
        err = [[g["mean"] - g["lo"] for g in grp], [g["hi"] - g["mean"] for g in grp]]
        ax.bar(x + off, vals, 0.36, color=col, yerr=err, capsize=3, label=["Old process", "Proposed pipeline"][i])
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.5, f"{v:.2f} h" if (col == TEAL and v < 11) else f"{v:.1f} h", ha="center", fontweight="bold", color=col)
    ax.plot([0.19, 1.19], [DECK["pilot_new"], DECK["company_new"]], "D", mfc="white", mec=NAVY, ms=8, ls="none", label="Deck's modeled value")
    ax.axhline(10, color=NAVY, ls="--", lw=1)
    ax.text(1.62, 10.3, "10 h target", ha="right", color=NAVY, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel("average resolution time (hours)")
    ax.set_ylim(0, 27)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93))
    ax.set_title("Average resolution time, old vs proposed (8 independent ticket streams, 95% CI)")
    save(fig, "headline.png")


def fig_weekly(m):
    ser = m["series"]
    wk = [r["live_week"] for r in ser]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.5), gridspec_kw=dict(width_ratios=[1.5, 1]))
    a.plot(wk, [r["old"] for r in ser], "-o", color=RED, label="Same tickets, old process")
    a.plot(wk, [r["treated"] for r in ser], "-o", color=TEAL, label="Pilot group, new pipeline")
    a.plot(wk, [r["control"] for r in ser], "--s", color=AMBER, label="Comparison group (kept on old way)")
    a.axhline(10, color=NAVY, ls=":", lw=1)
    a.set_xlabel("weeks since go-live")
    a.set_ylabel("average hours")
    a.set_ylim(0, 30)
    a.legend(loc="lower left", fontsize=8)
    a.set_title("Weekly average, pilot categories")
    w = 0.38
    b.bar(np.array(wk) - w / 2, [r["open48_old"] for r in ser], w, color=RED, label="old")
    b.bar(np.array(wk) + w / 2, [r["open48_new"] for r in ser], w, color=TEAL, label="new")
    b.set_xticks(wk)
    b.set_ylim(0, 620)
    b.set_xlabel("weeks since go-live")
    b.set_ylabel("tickets")
    b.set_title("Unresolved: open > 48 h at week end")
    b.legend()
    save(fig, "weekly.png")


def fig_ablation(a):
    steps = ["old process", "+ routing", "+ selfhelp", "+ expert", "+ approval", "+ closeloop"]
    names = ["Old process", "Smart routing", "Self-help", "Expert matching", "Approval fast lane", "Close the loop"]
    vals = [a[s]["mean_h"]["mean"] for s in steps]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.75))
    ax.bar(0, vals[0], color=RED)
    ax.text(0, vals[0] + 0.4, f"{vals[0]:.1f}", ha="center", fontweight="bold")
    for i in range(1, len(vals)):
        d = vals[i - 1] - vals[i]
        ax.bar(i, d, bottom=vals[i], color=TEAL)
        ax.text(i, vals[i - 1] + 0.4, f"-{d:.1f}" if d >= 0.05 else "0.0", ha="center", color=TEAL, fontweight="bold")
    ax.bar(len(vals), vals[-1], color=NAVY)
    ax.text(len(vals), vals[-1] + 0.4, f"{vals[-1]:.1f}", ha="center", fontweight="bold", color=NAVY)
    ax.set_xticks(range(len(vals) + 1), names + ["New pipeline"], rotation=25, ha="right")
    ax.set_ylabel("average hours, pilot categories")
    ax.set_title("What each change adds (switched on one at a time)")
    ax.text(5, 4, "no effect on hours;\ncuts repeat contacts", ha="center", fontsize=7.5, color="#55606E")
    ax.set_ylim(0, 27)
    full = vals[-1]
    keys = ["routing", "selfhelp", "expert", "approval"]
    ext = [a["full without " + k]["mean_h"]["mean"] - full for k in keys]
    bx.barh(["Smart routing", "Self-help", "Expert matching", "Approval fast lane"][::-1], ext[::-1], color=AMBER)
    for i, v in enumerate(ext[::-1]):
        bx.text(v + 0.1, i, f"+{v:.1f} h", va="center")
    bx.set_xlabel("extra hours if this one is removed from the full pipeline")
    bx.set_title("Leave-one-out")
    bx.set_xlim(0, max(ext) * 1.25)
    save(fig, "ablation.png")


def fig_routing(mm):
    c = mm["routing_comparison"]
    rows = [("Today: employee's category decides", c["today: employee category decides"]["accuracy"]),
            ("Keyword rules only", c["rules only (keywords)"]["accuracy"]),
            ("Classifier: text only", c["text only"]["accuracy"]),
            ("+ employee's category", c["text + employee category"]["accuracy"]),
            ("+ smart-form answers", c["text + smart form"]["accuracy"]),
            ("+ form and category (used)", c["text + form + category (used)"]["accuracy"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    cols = [RED, GREY, GREY, GREY, GREY, TEAL]
    ax.barh([r[0] for r in rows][::-1], [100 * r[1] for r in rows][::-1], color=cols[::-1])
    for i, r in enumerate(rows[::-1]):
        ax.text(100 * r[1] + 0.8, i, f"{100 * r[1]:.1f}%", va="center")
    ax.set_xlim(0, 108)
    ax.set_xlabel("tickets sent to the right team first time (held-out tickets, 40% new phrasing)")
    ax.set_title("Routing accuracy by method")
    save(fig, "routing.png")


def fig_gate(mm):
    cc = mm["initial_model"]["coverage_curve"]
    rel = mm["initial_model"]["reliability"]["bins"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    t = [r["threshold"] for r in cc]
    a.plot(t, [100 * r["auto_accuracy"] for r in cc], "-o", ms=3, color=TEAL, label="accuracy of auto-routed tickets")
    a.plot(t, [100 * r["auto_share"] for r in cc], "-o", ms=3, color=AMBER, label="share routed automatically")
    a.axvline(0.85, color=NAVY, ls="--", lw=1)
    a.text(0.853, 55, "85% gate", color=NAVY, rotation=90, va="bottom", fontsize=9)
    a.set_xlabel("confidence threshold")
    a.set_ylabel("%")
    a.set_ylim(50, 101)
    a.legend(loc="lower left", fontsize=8)
    a.set_title("Why 85%: coverage vs accuracy")
    b.plot([20, 100], [20, 100], ":", color=GREY, label="perfectly calibrated")
    b.legend(loc="lower right", fontsize=8)
    b.plot([100 * r["conf"] for r in rel], [100 * r["acc"] for r in rel], "-o", color=NAVY)
    b.set_xlabel("model's stated confidence (%)")
    b.set_ylabel("actually right (%)")
    b.set_title(f"Calibration (ECE {100 * mm['initial_model']['reliability']['ece']:.1f} pts)")
    save(fig, "gate.png")


def fig_retrain(mm):
    c = mm["weekly_retraining"]
    wk = [r["live_week"] for r in c]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(wk, [100 * r["retrained"]["accuracy"] for r in c], "-o", color=TEAL, label="accuracy, retrained weekly")
    ax.plot(wk, [100 * r["static"]["accuracy"] for r in c], "--o", color=GREY, label="accuracy, never retrained")
    ax.plot(wk, [100 * r["retrained"]["auto_share"] for r in c], "-s", color=AMBER, label="auto-routed share, retrained")
    ax.plot(wk, [100 * r["static"]["auto_share"] for r in c], "--s", color="#C9B28A", label="auto-routed share, never retrained")
    ax.set_ylim(80, 100)
    ax.set_xlabel("weeks since go-live")
    ax.set_ylabel("%")
    ax.legend(fontsize=8, loc="center right")
    ax.set_title("Weekly retraining on corrected tickets")
    save(fig, "retrain.png")


def fig_sens(sens):
    n = len(sens)
    cols = 4
    rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(11, 2.55 * rows))
    for ax, s in zip(axs.flat, sens):
        x = [r["value"] for r in s["rows"]]
        y = [r["new"] for r in s["rows"]]
        ax.plot(x, y, "-o", color=TEAL, ms=4)
        for r in s["rows"]:
            if r["base"]:
                ax.plot(r["value"], r["new"], "o", ms=9, mfc="none", mec=NAVY, mew=1.6)
        ax.axhline(10, color=NAVY, ls=":", lw=1)
        ax.set_title(s["title"], fontsize=8.5)
        ax.set_ylim(min(8, min(y) - 1), min(max(max(y) + 1, 14), 30))
        ax.tick_params(labelsize=8)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.supylabel("pilot average hours (new pipeline)", fontsize=9)
    fig.suptitle("One assumption at a time (circle = value used; dotted = 10 h target)", fontweight="bold", y=1.0)
    fig.tight_layout()
    save(fig, "sensitivity.png")


def fig_guardrail(g):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
    wk = [r["live_week"] for r in g["healthy"]]
    ax.plot(wk, [r["old"] for r in g["healthy"]], "-", color=RED, label="old process")
    ax.plot(wk, [r["treated"] for r in g["healthy"]], "-o", color=TEAL, label="pipeline, healthy")
    ax.plot(wk, [r["treated"] for r in g["broken"]], "-o", color=AMBER, label="classifier wrong on 40%, left running")
    ax.plot(wk, [r["treated"] for r in g["paused"]], "--o", color=NAVY, label="switched off after hand-check trips")
    ax.axvline(g["degrade_from_live_week"] - 0.5, color=GREY, ls=":", lw=1)
    ax.text(g["degrade_from_live_week"] - 0.45, 3, "classifier starts failing", color=GREY, fontsize=8)
    ax.set_xlabel("weeks since go-live")
    ax.set_ylabel("average hours, pilot categories")
    ax.set_ylim(0, 44)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("A failing classifier: detected in its first bad week")
    sv = g["severity"]
    x = [100 * r["share"] for r in sv]
    bx.plot(x, [r["new_h"] for r in sv], "-o", color=AMBER, label="pipeline, left running")
    bx.plot(x, [r["old_h"] for r in sv], "--", color=RED, label="old process (what a full switch-off gives)")
    bx.set_xlabel("share of pilot tickets the classifier gets confidently wrong (%)")
    bx.set_ylabel("average hours")
    bx.set_ylim(0, 33)
    bx.legend(fontsize=8, loc="lower right")
    bx.set_title("When is switching off the right call?")
    save(fig, "guardrail.png")


def fig_calibration(base):
    cats = list(base["rows"])
    fig, ax = plt.subplots(figsize=(8, 3.3))
    x = np.arange(len(cats))
    ax.bar(x - 0.2, [base["rows"][c]["brief_h"] for c in cats], 0.4, color=GREY, label="brief")
    ax.bar(x + 0.2, [base["rows"][c]["sim_h"] for c in cats], 0.4, color=NAVY, label="simulated old process")
    ax.set_xticks(x, [c.replace("_", "\n") for c in cats], fontsize=8)
    ax.set_ylabel("average hours")
    ax.legend()
    ax.set_title(f"Baseline check: simulator vs brief (weighted {base['weighted']:.2f} h vs 17.05 h)")
    save(fig, "calibration.png")


def baseline_check(world):
    cfg = world["cfg"]
    ds = world["main"]
    res = sim.run(ds, None, world["w"], world["agents"], world["skills"], cfg, active=False)
    w0 = cfg["timeline"]["warmup_weeks"]
    cm = sim.category_means(ds, res, cfg, w0)
    df = ds["df"]
    m = df.week.values >= w0
    rows = {}
    for c, b in cfg["brief"].items():
        mm = m & (df.category.values == c)
        rows[c] = dict(sim_h=cm[c], brief_h=b["avg_hours"], sim_wrong=100 * float((res["bounces"][mm] > 0).mean()), brief_wrong=b["wrong_pct"],
                       sim_repeat=100 * float(res["repeat"][mm].mean()), brief_repeat=b["repeat_pct"])
    wavg, savg = sim.company_averages(cm, cfg)
    out = dict(rows=rows, weighted=wavg, simple=savg)
    json.dump(out, open(os.path.join(R, "baseline_check.json"), "w"), indent=1)
    return out


def img(name):
    with open(os.path.join(FIG, name), "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def ci(x, d=1, pct=False):
    k = 100 if pct else 1
    return f"{k * x['mean']:.{d}f}{'%' if pct else ''} <span class='ci'>[{k * x['lo']:.{d}f}, {k * x['hi']:.{d}f}]</span>"


def build_html(m, a, sens, mm, hard, g, base, cfg):
    s = m["summary"]
    sens_rl20 = next(r["new"] for x in sens if x["path"].endswith("minutes_per_ticket") for r in x["rows"] if r["value"] == 20)
    gaps = sorted(((100 * (v['sim_h'] / v['brief_h'] - 1), c) for c, v in base['rows'].items()), key=lambda t: -abs(t[0]))
    worst = ', '.join(f"{c.replace('_', ' ')} {g_:+.0f}%" for g_, c in gaps[:2])
    nxt = abs(gaps[2][0])
    full = a["+ closeloop"]
    comp_rows = ""
    steps = ["old process", "+ routing", "+ selfhelp", "+ expert", "+ approval"]
    names = [("Smart routing", "routing"), ("Self-help", "selfhelp"), ("Expert matching", "expert"), ("Approval fast lane", "approval")]
    for i, (nm, k) in enumerate(names, 1):
        proto = a[steps[i - 1]]["mean_h"]["mean"] - a[steps[i]]["mean_h"]["mean"]
        comp_rows += f"<tr><td>{nm}</td><td>{DECK_COMP[k]:.1f}</td><td>{proto:.1f}</td></tr>"
    rew = cfg["process"]["repeat"]["rework_h"]
    rep_proto = (a["old process"]["eff_h"]["mean"] - a["old process"]["mean_h"]["mean"]) - (full["eff_h"]["mean"] - full["mean_h"]["mean"])
    comp_rows += f"<tr><td>Fewer repeat contacts ({rew:.0f} h each)</td><td>{DECK_COMP['repeats']:.1f}</td><td>{rep_proto:.1f}</td></tr>"
    base_rows = "".join(f"<tr><td>{c.replace('_', ' ')}</td><td>{v['brief_h']}</td><td>{v['sim_h']:.1f}</td><td>{v['brief_wrong']}</td><td>{v['sim_wrong']:.1f}</td>"
                        f"<td>{v['brief_repeat']}</td><td>{v['sim_repeat']:.1f}</td></tr>" for c, v in base["rows"].items())
    cap = s["rl"]
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Employee Support Desk pilot: prototype results</title><style>
:root{{--navy:{NAVY};--teal:{TEAL};--amber:{AMBER};--red:{RED};--ink:#1d2733;--mute:#5b6775;--line:#dde3ea;--bg:#f6f8fa}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg)}}
main{{max-width:1040px;margin:0 auto;padding:40px 24px 80px}}h1{{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}}
h2{{font-size:19px;margin:44px 0 6px}}h3{{font-size:15px;margin:22px 0 4px}}p{{margin:6px 0 12px;max-width:78ch}}.sub{{color:var(--mute)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:14px;margin:22px 0}}
.card{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:16px 18px}}.card b{{display:block;font-size:30px;letter-spacing:-.02em;line-height:1.1}}
.card span{{color:var(--mute);font-size:13px}}.old{{color:var(--red)}}.new{{color:var(--teal)}}
figure{{margin:14px 0;background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px}}figure img{{width:100%;display:block}}
figcaption{{color:var(--mute);font-size:13px;margin-top:6px}}table{{border-collapse:collapse;width:100%;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden;font-size:14px}}
th,td{{padding:8px 12px;border-bottom:1px solid var(--line);text-align:right}}th:first-child,td:first-child{{text-align:left}}th{{background:#eef2f6;font-weight:600}}
.note{{background:#fff8ea;border:1px solid #f0d9a8;border-radius:10px;padding:14px 18px;margin:18px 0}}.ci{{color:var(--mute);font-size:12px}}
.flow{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:14px 0}}.step{{border-radius:8px;padding:8px 12px;font-size:13px;font-weight:600;color:#fff}}
.auto{{background:var(--teal)}}.person{{background:var(--navy)}}.emp{{background:var(--amber);color:#2b2200}}.arrow{{color:var(--mute)}}
code{{background:#eaeef3;padding:1px 6px;border-radius:5px;font-size:13px}}ul{{padding-left:20px}}li{{margin:3px 0}}
</style></head><body><main>
<h1>Employee Support Desk: working prototype</h1>
<p class="sub">Ericsson NextGen Innovate 2026-27. A runnable version of our proposal: synthetic tickets, trained routing models, an event simulation of the desk, and old-vs-new comparisons on identical tickets.</p>
<div class="note"><b>Read this first.</b> All tickets are synthetic and calibrated to the case-study table. Savings come out of the simulated process mechanics, but several mechanisms rest on our assumptions (listed in <code>config.yaml</code>). This shows <i>that the mechanism works and which assumptions matter</i>. It is not proof of real-world savings.</div>

<div class="cards">
<div class="card"><b><span class="old">{s['pilot_old']['mean_h']['mean']:.1f}</span> → <span class="new">{s['pilot_new']['mean_h']['mean']:.2f} h</span></b><span>pilot categories (Other + VPN), average resolution time. Target: under 10 h</span></div>
<div class="card"><b><span class="old">{s['company_old']['weighted']['mean']:.1f}</span> → <span class="new">{s['company_new']['weighted']['mean']:.1f} h</span></b><span>whole company, volume-weighted, with the pilot on 2 of 8 categories</span></div>
<div class="card"><b><span class="old">{100 * s['pilot_old']['wrong_team']['mean']:.0f}%</span> → <span class="new">{100 * s['pilot_new']['wrong_team']['mean']:.1f}%</span></b><span>tickets that reach the wrong team first</span></div>
<div class="card"><b><span class="old">{100 * s['pilot_old']['repeat']['mean']:.0f}%</span> → <span class="new">{100 * s['pilot_new']['repeat']['mean']:.0f}%</span></b><span>repeat contacts</span></div>
</div>
<p>Saving in the pilot categories: <b>{ci(s['saving_pilot_h'])} h</b> per ticket across 8 independent ticket streams (weeks 3–6 after go-live). The 95% interval only reflects ticket-to-ticket randomness. The assumption sensitivity further down is much wider, and <b>{s['pilot_new']['mean_h']['mean']:.1f} h is right at the 10 h target, not comfortably below it</b>.</p>

<h2>The pipeline that was implemented</h2>
<div class="flow"><span class="step emp">Smart form (3 questions)</span><span class="arrow">→</span><span class="step auto">Self-help article</span><span class="arrow">→</span>
<span class="step auto">Classifier: team + confidence</span><span class="arrow">→</span><span class="step auto">≥ 85%: send automatically</span><span class="arrow">/</span><span class="step person">below 85%: Routing Lead</span><span class="arrow">→</span>
<span class="step auto">Best available expert</span><span class="arrow">→</span><span class="step person">Human approval (access requests)</span><span class="arrow">→</span><span class="step emp">"Fixed?" check</span><span class="arrow">→</span><span class="step auto">Weekly retrain</span></div>
<p class="sub">Teal = automated, navy = a person, amber = the employee. Privileged requests are never auto-approved: the fast lane only removes waiting.</p>

<h2>Result: old process vs pipeline, same tickets</h2>
<figure><img src="{img('headline.png')}" alt="headline"><figcaption>Pilot group on the new pipeline vs the same tickets on the old process. Hollow diamonds are the deck's modeled values.</figcaption></figure>
<figure><img src="{img('weekly.png')}" alt="weekly"><figcaption>The comparison group (10% of pilot tickets kept on the old way, as in the deck's measurement plan) tracks the old process, so the concurrent comparison gives the same answer as the counterfactual one: {ci(s['control_vs_treated_h'])} h gap. Unresolved tickets do not rise.</figcaption></figure>

<h2>Which change does the work?</h2>
<figure><img src="{img('ablation.png')}" alt="ablation"></figure>
<h3>Deck's model vs this prototype (hours saved per pilot ticket)</h3>
<table><tr><th>Component</th><th>Deck model</th><th>Prototype</th></tr>{comp_rows}</table>
<p>Routing and approvals save more than the deck assumed. Self-help saves less, because the issues people can fix themselves are the easy ones that were already quick. Expert matching only pays off when it is restricted to experts who can start almost immediately: with a loose 2-hour wait allowance it saved nothing (see sensitivity).</p>
<p><b>Honesty checks.</b> Switching every component off reproduces the old process exactly (difference 0.00 h). Giving the pipeline perfect routing saves only {full['mean_h']['mean'] - a['perfect routing oracle (full pipeline)']['mean_h']['mean']:.1f} h more, so the real classifier is close to the ceiling.</p>

<h2>The routing model</h2>
<figure><img src="{img('routing.png')}" alt="routing"><figcaption>The smart form is the biggest single gain. Classifier text alone is {100 * mm['routing_comparison']['text only']['accuracy']:.0f}% right; with the form and category it is {100 * mm['routing_comparison']['text + form + category (used)']['accuracy']:.0f}%.</figcaption></figure>
<figure><img src="{img('gate.png')}" alt="gate"></figure>
<figure><img src="{img('retrain.png')}" alt="retrain"><figcaption>New wording appears in live traffic that history never saw; weekly retraining on corrected tickets recovers it.</figcaption></figure>

<h2>Stress tests</h2>
<figure><img src="{img('sensitivity.png')}" alt="sensitivity"></figure>
<ul>
<li><b>Routing Lead capacity is the cliff.</b> About {cap['tickets_per_week']['mean']:.0f} tickets a week fall below the 85% gate and go to one person, assumed at 2.5 minutes each ({100 * cap['util']['mean']:.0f}% busy). At 10 minutes each that person still copes; at 20 minutes the work (about 76 h a week) exceeds one working week, the queue grows without limit, and the pilot gets <i>worse</i> than today ({sens_rl20:.0f} h). Practical meaning: the 2.5-minute figure is the number to test first in a real pilot, and a backup person for the Routing Lead is not optional.</li>
<li><b>The 85% gate hardly changes hours</b> (anything from 60% to 95% gives 9.9–10.0 h) as long as the Routing Lead has capacity. Its job is accuracy: it keeps auto-routed tickets at about {100 * mm['initial_model']['overall']['auto_accuracy']:.0f}% correct.</li>
<li><b>Harder data.</b> With vaguer text, noisier forms and 40% new phrasing, classifier accuracy falls to {100 * hard['classifier']['accuracy']:.0f}% and only {100 * hard['classifier']['auto_share']:.0f}% of tickets pass the gate. The pilot still reaches {hard['new']['mean']:.1f} h (old process {hard['old']['mean']:.1f} h) but the Routing Lead then sees about {hard['rl_per_week']['mean']:.0f} tickets a week.</li>
<li><b>The approval fast lane assumes requests really arrive complete.</b> We assumed 5% incomplete (45% today). If the smart form does not improve that, the pilot ends at about 11.2 h.</li>
<li><b>Hand-off delay.</b> We assumed a 3-hour wait after a wrong-team ticket; the baseline was calibrated to that, so changing it also moves the old-process baseline.</li></ul>
<figure><img src="{img('guardrail.png')}" alt="guardrail"><figcaption>Plan B simulated: from week {g['degrade_from_live_week']} the classifier is confidently wrong on 40% of pilot tickets.</figcaption></figure>
<ul>
<li><b>The weekly hand-check of 50 auto-routed tickets catches it in the first bad week</b> ({100 * g['broken'][g['degrade_from_live_week'] - 1]['hand_check_acc']:.0f}% correct against a 70% alarm line, versus about {100 * g['healthy'][g['degrade_from_live_week'] - 1]['hand_check_acc']:.0f}% when healthy).</li>
<li><b>The deck's other detector, "unresolved tickets rise", never trips here.</b> Even with a 40%-broken classifier the pilot group has fewer open tickets than the comparison group, because approvals, self-help and expert matching still work. Keep the hand-check as the primary alarm.</li>
<li><b>Switching <i>everything</i> off is not always the better fix.</b> At 40% failures the pipeline still beats the old process ({g['severity'][2]['new_h']:.0f} h vs {g['severity'][2]['old_h']:.0f} h). The break-even is somewhere near 70–80% failures. A better Plan B than "back to the old way" is to switch off only the auto-routing and keep the approval fast lane, which does not depend on the classifier. We did not simulate that variant.</li></ul>

<h2>Is the simulator believable?</h2>
<figure><img src="{img('calibration.png')}" alt="calibration"></figure>
<table><tr><th>Category</th><th>Brief h</th><th>Sim h</th><th>Brief wrong %</th><th>Sim wrong %</th><th>Brief repeat %</th><th>Sim repeat %</th></tr>{base_rows}</table>
<p class="sub">Hands-on time per issue type and approver speed were calibrated on a separate ticket stream; the table above is on the experiment stream. Largest gaps: {worst}; all other categories are within {nxt:.0f}% of the brief.</p>

<h2>What this does not prove</h2>
<ul><li>The tickets are synthetic and written by us, so classifier accuracy is probably flattering compared with real text.</li>
<li>Mechanisms whose strength is an assumption: how well people follow self-help articles, how much reminders speed up approvers, how much the close-the-loop check cuts repeats, and how much faster experts really are.</li>
<li>Employee satisfaction is not simulated (needs real people); everything else in the deck's six measures is.</li>
<li>Time-to-resolution here includes nights and weekends (support runs Mon–Fri, 09:00–18:00), which is why shaving a hand-off often saves a whole overnight gap.</li></ul>
</main></body></html>"""
    with open(os.path.join(OUT, "dashboard.html"), "w") as f:
        f.write(html)


def main():
    world = load_world()
    m, a, sens, mm, hard, g = J("main.json"), J("ablation.json"), J("sensitivity.json"), J("model_metrics.json"), J("hard.json"), J("guardrail.json")
    base = baseline_check(world)
    fig_headline(m); fig_weekly(m); fig_ablation(a); fig_routing(mm); fig_gate(mm); fig_retrain(mm)
    fig_sens(sens); fig_guardrail(g); fig_calibration(base)
    build_html(m, a, sens, mm, hard, g, base, world["cfg"])
    print("report written to", OUT)


if __name__ == "__main__":
    main()
