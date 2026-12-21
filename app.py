"""Live demo of the proposed pipeline.   Run:  streamlit run app.py
Everything shown is SYNTHETIC. Needs data/models.joblib and data/stream.joblib (run the README steps first)."""
import datetime as dt
import json
import os
import sqlite3

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from generator import HERE, load_config
from models import team_proba  # noqa: F401  (ensures pickles resolve)
from taxonomy import DEFAULT_TEAM, TEAMS, TYPE_NAMES, TYPE_TEAM, TYPES

st.set_page_config(page_title="Employee Support Desk: pilot demo", page_icon="🎫", layout="wide")
CFG = load_config()
GATE = CFG["pipeline"]["gate"]
APP = CFG["pipeline"]["approval_new"]

# Small knowledge base: one article per issue type (self-help step 1). Written for this prototype.
KB = {
    "password_reset": ("Reset your password yourself", ["Open the self-service password page from any device.", "Confirm with your phone or authenticator app.", "Choose a new password and sign in again on your laptop."]),
    "account_locked": ("Unlock your account", ["Wait 15 minutes: most locks clear themselves.", "Or use the self-service unlock page with your authenticator.", "If it locks again, check for old saved passwords on phones and laptops."]),
    "mfa_problem": ("Fix or re-register your authenticator", ["Check the phone's date and time are set to automatic.", "Remove the old entry and re-register at the security page.", "Lost your phone? Pick 'I can't use my device' to reach the desk."]),
    "password_expired_remote": ("Change an expired password away from the office", ["Use the web password page (no VPN needed).", "Sign out of VPN and email, then back in with the new password."]),
    "vpn_cannot_connect": ("VPN will not connect", ["Check your home internet works on another site.", "Quit and reopen the VPN client, then try again.", "Restart the laptop; if it still fails, the desk will take it from here."]),
    "vpn_certificate_error": ("VPN certificate message", ["Check the laptop date and time are correct.", "Restart the VPN client to fetch a fresh certificate."]),
    "vpn_slow_or_drops": ("VPN slow or dropping", ["Move closer to the router or use a cable.", "Close video calls and large downloads while testing."]),
    "vpn_access_request": ("VPN access needs approval", ["No self-help possible: access has to be approved by your manager.", "Fill in the short request form so it is complete the first time."]),
    "wifi_office_issue": ("Office Wi-Fi trouble", ["Forget the network and rejoin it.", "Try the second corporate network name on the sign by the lift."]),
    "laptop_slow": ("Speed up a slow laptop", ["Restart (not just close the lid).", "Close unused browser tabs and apps.", "Install pending updates, then check again tomorrow."]),
    "laptop_hardware_fault": ("Laptop hardware fault", ["Note any error lights or messages.", "Back up your files, the desk will arrange a swap."]),
    "software_install_request": ("Install software", ["Check the company software portal first: many apps install in one click.", "Otherwise submit the request with the business reason so the approver can decide quickly."]),
    "software_update_failure": ("Update failed", ["Restart and retry the update.", "Free up at least 5 GB of disk space."]),
    "vpn_client_issue": ("VPN client will not start or install", ["Reinstall the client from the software portal.", "Restart the laptop afterwards."]),
    "finance_access_request": ("Finance system access", ["Access needs your manager and the finance owner to approve.", "Name the exact role you need to avoid a second round."]),
    "expense_report_error": ("Expense report rejected or stuck", ["Check the rejection note: most are a missing receipt.", "Re-attach and resubmit."]),
    "travel_reimbursement": ("Travel reimbursement status", ["Open 'My claims' to see which step is waiting.", "Claims over the limit need a second approval."]),
    "finance_app_error": ("Finance app error", ["Sign out fully and back in.", "Try a private browser window."]),
    "email_sync_issue": ("Email not syncing", ["Check you are online and the app says 'Connected'.", "Remove and re-add the account on your phone."]),
    "mailbox_full": ("Mailbox full", ["Empty 'Deleted items' and 'Junk'.", "Use the archive tool for mail older than a year."]),
    "calendar_meeting_issue": ("Calendar or meeting link problems", ["Re-send the invite from the organiser.", "Check the time zone in calendar settings."]),
    "shared_mailbox_access": ("Shared mailbox access", ["Access needs the mailbox owner's approval.", "Say which mailbox and why, so the owner can approve fast."]),
    "how_to_question": ("How do I...?", ["Search the intranet help centre for your question first."]),
    "meeting_room_av": ("Meeting room screen or audio", ["Check the input source on the remote.", "Try the HDMI cable on the table instead of wireless."]),
    "peripheral_request": ("Ordering a monitor, mouse or keyboard", ["Use the equipment catalogue and pick the standard item.", "Your manager approves it automatically within budget."]),
}
assert set(KB) == set(TYPE_NAMES)


@st.cache_resource
def load():
    m = joblib.load(os.path.join(HERE, "data", "models.joblib"))
    stream = joblib.load(os.path.join(HERE, "data", "stream.joblib"))["df"]
    pil = stream[stream.category.isin(CFG["pilot_categories"])]
    return m["final"], pil


def classify(model, category, text, system, error, device):
    row = pd.DataFrame([dict(text=text, category=category, form_system=system, form_error=error, form_device=device)])
    Pt, Pk = model.predict(row)
    return Pt[0], Pk[0]


def result_file(name):
    p = os.path.join(HERE, "results", name)
    return json.load(open(p)) if os.path.exists(p) else None


# ---------------------------------------------------------------- demo queue (tiny SQLite file shared by all the tabs)
DB_PATH = os.path.join(HERE, "data", "demo_queue.db")


def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS tickets(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, category TEXT, text TEXT, system TEXT, device TEXT, error TEXT,
        pred_team TEXT, conf REAL, alts TEXT, pred_type TEXT, privileged INTEGER, route TEXT,
        final_team TEXT, routed_by TEXT, approval TEXT, approver_note TEXT)""")
    return con


def now():
    return dt.datetime.now().strftime("%H:%M:%S")


def submit_ticket(category, text, system, device, error, Pk, tname, priv):
    k = int(Pk.argmax())
    conf = float(Pk[k])
    auto = conf >= GATE
    alts = ", ".join(f"{TEAMS[i]} {Pk[i]:.0%}" for i in np.argsort(-Pk)[:3])
    with db() as con:
        cur = con.execute(
            "INSERT INTO tickets(created,category,text,system,device,error,pred_team,conf,alts,pred_type,privileged,route,final_team,routed_by,approval)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (now(), category, text, system, device, error, TEAMS[k], conf, alts, tname, int(priv), "auto" if auto else "routing_lead",
             TEAMS[k] if auto else None, "model (automatic)" if auto else None, "pending" if (priv and auto) else None))
        return cur.lastrowid


def rows(where="1=1"):
    with db() as con:
        return con.execute(f"SELECT * FROM tickets WHERE {where} ORDER BY id").fetchall()


def update(tid, **kw):
    with db() as con:
        con.execute(f"UPDATE tickets SET {', '.join(k + '=?' for k in kw)} WHERE id=?", (*kw.values(), tid))


def status_of(r):
    parts = [f"Sent to {r['final_team']} ({r['routed_by']})" if r["final_team"] else "Waiting for the Routing Lead to choose the team"]
    if r["approval"] == "pending":
        parts.append("Waiting for the approver")
    elif r["approval"]:
        parts.append(f"{r['approval'].capitalize()} by the approver" + (f": {r['approver_note']}" if r["approver_note"] else ""))
    return " | ".join(parts)


model, pilot_df = load()
n_route = len(rows("final_team IS NULL"))
n_appr = len(rows("approval='pending'"))
st.title("Employee Support Desk: pilot demo")
st.caption("Synthetic data only. Employee view, Routing Lead view and Approver view all share one small demo queue, so you can walk a ticket through the whole pipeline.")
with st.sidebar:
    st.markdown("**Demo queue**")
    st.write(f"Waiting for Routing Lead: **{n_route}**  \nWaiting for approver: **{n_appr}**")
    if st.button("Clear demo queue"):
        with db() as con:
            con.execute("DELETE FROM tickets")
        st.rerun()
tab1, tab_rl, tab_ap, tab_tr, tab2, tab3 = st.tabs(
    ["1. Employee", f"2. Routing Lead ({n_route})", f"3. Approver ({n_appr})", "4. Ticket tracker", "Replay live tickets", "Results"])

with tab_rl:
    st.subheader("Routing Lead: tickets the model was not sure about")
    st.caption(f"Only tickets with model confidence below {GATE:.0%} land here. The Routing Lead reads the ticket and picks the team. Their choices are what the weekly retraining learns from.")
    pend = rows("final_team IS NULL")
    if not pend:
        st.info("Nothing waiting. Submit a vague ticket in the Employee tab (for example the text 'something is wrong since morning', category other_unclear, system vpn, no error message).")
    for r in pend:
        with st.container(border=True):
            st.markdown(f"**Ticket #{r['id']}** · received {r['created']} · category picked: `{r['category']}`")
            st.write(f"“{r['text']}”")
            st.caption(f"Form: system = {r['system']}, device = {r['device']}, error = {r['error'] or '(none)'}")
            st.markdown(f"Model's guess: **{r['pred_team']}** at {r['conf']:.0%} (too low to send automatically). All guesses: {r['alts']}.")
            choice = st.selectbox("Send to team", TEAMS, index=TEAMS.index(r["pred_team"]), key=f"rl_pick_{r['id']}")
            needs_ok = st.checkbox("This is an access request that needs an approver", value=bool(r["privileged"]), key=f"rl_priv_{r['id']}")
            if st.button("Confirm team", key=f"rl_ok_{r['id']}", type="primary"):
                same = choice == r["pred_team"]
                update(r["id"], final_team=choice, routed_by="Routing Lead, agreed with model" if same else f"Routing Lead, changed from {r['pred_team']}",
                       approval="pending" if needs_ok else None)
                st.rerun()

with tab_ap:
    st.subheader("Approver: access requests that need a human decision")
    st.caption("Access to VPN, finance systems, software installs and shared mailboxes is never approved by the system. The fast lane only makes sure the request is complete and the approver is reminded.")
    pend = rows("approval='pending'")
    if not pend:
        st.info("Nothing waiting. Submit an access request in the Employee tab (category vpn_access, text 'please grant me vpn access.', system vpn, error 'Remote access not authorised').")
    for r in pend:
        with st.container(border=True):
            st.markdown(f"**Request #{r['id']}** · received {r['created']} · looks like: `{r['pred_type']}`")
            st.write(f"“{r['text']}”")
            st.caption(f"Form: system = {r['system']}, device = {r['device']}, error = {r['error'] or '(none)'}")
            st.caption(f"Fast lane: a reminder is sent after {APP['reminder_h']:.0f} working hours, and a backup approver is asked after {APP['backup_h']:.0f}.")
            note = st.text_input("Note (optional)", key=f"ap_note_{r['id']}")
            a, b, _ = st.columns([1, 1, 4])
            if a.button("Approve", key=f"ap_yes_{r['id']}", type="primary"):
                update(r["id"], approval="approved", approver_note=note)
                st.rerun()
            if b.button("Reject", key=f"ap_no_{r['id']}"):
                update(r["id"], approval="rejected", approver_note=note)
                st.rerun()

with tab_tr:
    st.subheader("Ticket tracker (what the employee sees)")
    allr = rows()
    if not allr:
        st.info("No tickets yet.")
    else:
        st.dataframe(pd.DataFrame([{"ticket": f"#{r['id']}", "time": r["created"], "text": r["text"][:60], "model guess": f"{r['pred_team']} {r['conf']:.0%}",
                                    "status": status_of(r)} for r in allr[::-1]]), hide_index=True, width="stretch")
    st.caption("Reload this tab's data by clicking any button or pressing R in the browser.")

with tab1:
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))
    st.write("Fill in what an employee would see in the **smart form**, or pick an example ticket from the live stream.")
    ex = pilot_df.sample(12, random_state=11).reset_index(drop=True)
    labels = ["(write my own)"] + [f"{r.category}: {r.text[:70]}" for r in ex.itertuples()]
    pick = st.selectbox("Start from an example ticket", labels)
    base = ex.iloc[labels.index(pick) - 1] if pick != labels[0] else None
    c1, c2 = st.columns([1.2, 1])
    with c1:
        cat_opts = CFG["pilot_categories"]
        category = st.selectbox("Category the employee picked (today's only input)", cat_opts, index=cat_opts.index(base.category) if base is not None else 0)
        text = st.text_area("Describe the problem", value=base.text if base is not None else "vpn keeps showing connecting and never connects", height=110)
    with c2:
        sys_opts = ["vpn", "email", "laptop", "finance", "software", "account", "room_periph", "notsure"]
        system = st.selectbox("Which system is affected?", sys_opts, index=sys_opts.index(base.form_system) if base is not None else 0)
        dev_opts = ["corp_laptop", "personal_phone", "other"]
        device = st.selectbox("Device", dev_opts, index=dev_opts.index(base.form_device) if base is not None else 0)
        error = st.text_input("Error message (copy it if you see one)", value=base.form_error if base is not None else "")
    Pt, Pk = classify(model, category, text, system, error, device)
    k = int(Pk.argmax())
    conf = float(Pk[k])
    top_types = np.argsort(-Pt)[:3]
    ti = int(top_types[0])
    tname = TYPE_NAMES[ti]
    auto = conf >= GATE
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Predicted team", TEAMS[k], f"{conf:.0%} confident", help="The team the model thinks should fix this. The percentage is how sure it is: of tickets scored 85%, about 85 in 100 really belong to that team.")
    b.metric("Today's routing would send it to", DEFAULT_TEAM[category], "same" if DEFAULT_TEAM[category] == TEAMS[k] else "different team",
             help="The old process: the ticket goes to whichever team the category the employee picked maps to (VPN access -> Network, Other -> ServiceDesk). It never reads the text.")
    c.metric("Decision", "Automatic" if auto else "Routing Lead", f"gate {GATE:.0%}",
             help="Automatic: confidence is at or above the 85% gate, so the ticket goes straight to the predicted team with no person in between. Routing Lead: below the gate, so a person chooses the team.")
    with st.expander("What do these three boxes mean?"):
        st.markdown(
            "- **Predicted team**: who the model thinks should handle the ticket, and how sure it is.\n"
            "- **Today's routing would send it to**: where the old process would send it, using only the category the employee picked. When it differs from the predicted team, the old process would send the ticket to the wrong team first and it would be passed on later.\n"
            f"- **Decision**: **Automatic** means the model is at least {GATE:.0%} sure, so the ticket lands in the team's queue immediately without anyone routing it (people still work on the ticket itself, and access requests still need an approver). **Routing Lead** means it is below {GATE:.0%}, so one person reads it and picks the team.")
    if auto:
        st.success(f"Sent straight to **{TEAMS[k]}** (confidence {conf:.0%} is at or above the {GATE:.0%} gate).")
    else:
        st.warning(f"Confidence {conf:.0%} is below the {GATE:.0%} gate, so a **person (the Routing Lead)** picks the team. The model's best guess is shown to help them.")
    left, right = st.columns(2)
    with left:
        st.subheader("Step 1. Self-help offered first")
        title, steps = KB[tname]
        st.markdown(f"**{title}**  \n" + "  \n".join(f"{i + 1}. {s}" for i, s in enumerate(steps)))
        st.caption(f"Assumed to solve {TYPES[tname]['sh']:.0%} of this kind of ticket (an assumption in the taxonomy, not measured). If it does not, the ticket goes on.")
    with right:
        st.subheader("Where the model thinks the issue lies")
        st.dataframe(pd.DataFrame({"issue type": [TYPE_NAMES[i] for i in top_types], "team": [TYPE_TEAM[TYPE_NAMES[i]] for i in top_types],
                                   "probability": [f"{Pt[i]:.0%}" for i in top_types]}), hide_index=True, width="stretch")
    if TYPES[tname]["priv"]:
        st.info(f"**Privileged request.** A human approver always decides. The fast lane only removes waiting: the form is checked for completeness, "
                f"a reminder goes after {APP['reminder_h']:.0f} working hours, and a backup approver is asked after {APP['backup_h']:.0f}. Nothing is auto-approved.")
    else:
        st.caption("Next steps: matched to the best-suited available person in the team, then a 'was it fixed?' check after closing.")
    st.divider()
    priv = bool(TYPES[tname]["priv"])
    b1, b2, _ = st.columns([1.2, 1, 2.5])
    if not priv and TYPES[tname]["sh"] > 0 and b1.button("The article fixed it (no ticket)"):
        st.success("Great, no ticket created. This is the self-help saving.")
    if b2.button("Submit ticket", type="primary"):
        tid = submit_ticket(category, text, system, device, error, Pk, tname, priv)
        where = f"went straight to **{TEAMS[k]}**" if auto else "is **waiting for the Routing Lead** (open tab 2)"
        extra = " It also **needs an approver** (open tab 3)." if (priv and auto) else (" The Routing Lead will also decide whether it needs an approver." if priv else "")
        st.session_state["flash"] = f"Ticket #{tid} created. It {where}.{extra} Follow it in tab 4."
        st.rerun()

with tab2:
    st.write("Tickets from the live stream (including phrasing the model never saw in training). Each row is what the pipeline would do.")
    n = st.slider("How many tickets", 10, 60, 25)
    seed = st.number_input("Random draw", 0, 9999, 7)
    samp = pilot_df.sample(n, random_state=int(seed)).reset_index(drop=True)
    Pt = model.predict_type_proba(samp)
    Pk = team_proba(Pt)
    pred = Pk.argmax(1)
    conf = Pk.max(1)
    out = pd.DataFrame({"ticket": samp.text.str[:80], "picked category": samp.category, "today sends to": samp.default_team,
                        "pipeline predicts": [TEAMS[i] for i in pred], "confidence": [f"{c:.0%}" for c in conf],
                        "route": np.where(conf >= GATE, "automatic", "Routing Lead"), "true team": samp.true_team})
    out["right first time (today)"] = samp.default_team.values == samp.true_team.values
    out["right first time (pipeline)"] = np.where(conf >= GATE, pred == samp.team_idx.values, True)
    st.dataframe(out, hide_index=True, width="stretch")
    st.caption("'Pipeline' counts a Routing Lead ticket as right, because a person checks it. Hidden labels are known only because the data is synthetic.")
    x, y, z = st.columns(3)
    x.metric("Right first time today", f"{out['right first time (today)'].mean():.0%}")
    y.metric("Right first time with pipeline", f"{out['right first time (pipeline)'].mean():.0%}")
    z.metric("Sent to Routing Lead", f"{(conf < GATE).mean():.0%}")

with tab3:
    m = result_file("main.json")
    if m is None:
        st.info("Run the experiments first (see README).")
    else:
        s = m["summary"]
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Pilot average, old process", f"{s['pilot_old']['mean_h']['mean']:.1f} h")
        r2.metric("Pilot average, pipeline", f"{s['pilot_new']['mean_h']['mean']:.1f} h", f"{-s['saving_pilot_h']['mean']:.1f} h")
        r3.metric("Whole company (weighted)", f"{s['company_new']['weighted']['mean']:.1f} h", f"{s['company_new']['weighted']['mean'] - s['company_old']['weighted']['mean']:.1f} h")
        r4.metric("Wrong team first", f"{s['pilot_new']['wrong_team']['mean']:.1%}", f"{s['pilot_new']['wrong_team']['mean'] - s['pilot_old']['wrong_team']['mean']:.0%}")
        fig_dir = os.path.join(HERE, "report", "figures")
        for f, cap in [("headline.png", "Old vs new, same tickets"), ("ablation.png", "Which change does the work"), ("sensitivity.png", "Which assumptions matter"), ("guardrail.png", "Plan B")]:
            if os.path.exists(os.path.join(fig_dir, f)):
                st.image(os.path.join(fig_dir, f), caption=cap)
        st.caption("The full write-up is report/dashboard.html.")
