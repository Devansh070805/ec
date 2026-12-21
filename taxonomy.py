"""Issue types, teams, text pools and category mixes for the synthetic ticket generator.

Everything here is SYNTHETIC and written by us. Each issue type has 8 ways to describe the
problem: the first 6 are "seen" (used in history), the last 2 are "unseen" (new phrasing that
only shows up in live traffic, so the models must generalise or be retrained).
"""

TEAMS = ["Identity", "Network", "Endpoint", "BusinessApps", "Messaging", "ServiceDesk"]

DEFAULT_TEAM = {            # where a ticket goes today, based on the category the employee picked
    "password_reset": "Identity", "vpn_access": "Network", "laptop_performance": "Endpoint",
    "software_installation": "Endpoint", "travel_expense": "BusinessApps",
    "finance_system_access": "BusinessApps", "email_issue": "Messaging", "other_unclear": "ServiceDesk",
}

SYSTEMS = ["vpn", "email", "laptop", "finance", "software", "account", "room_periph", "notsure"]

# name: (team, privileged, selfhelp_success, work_hours_prior, (sys_primary, sys_secondary, p_primary), symptoms, errors)
TYPES = {}


def _t(name, team, priv, sh, work, sysm, symptoms, errors):
    assert len(symptoms) == 8, name
    TYPES[name] = dict(team=team, priv=priv, sh=sh, work=work, sys=sysm, symptoms=symptoms, errors=errors)


_t("password_reset", "Identity", False, 0.85, 0.3, ("account", "email", 0.85), [
    "I forgot my password and cannot log in to my laptop", "need to reset my network password",
    "my password is not accepted any more", "password reset link is not arriving",
    "unable to sign in, says wrong password", "locked out after changing my password yesterday",
    "need password reset for my corporate id", "my login credentials stopped working this morning"],
    ["Incorrect username or password", "AUTH_FAILED 401"])
_t("account_locked", "Identity", False, 0.60, 0.4, ("account", "email", 0.80), [
    "my account got locked after too many attempts", "account locked out, please unlock",
    "it says my account is disabled temporarily", "unable to log in since account is locked",
    "my user id shows locked status", "multiple failed sign ins and now I am locked",
    "please unlock my domain account", "I keep getting account locked message"],
    ["Your account has been locked", "ACCT_LOCKED 423"])
_t("mfa_problem", "Identity", False, 0.35, 0.6, ("account", "vpn", 0.60), [
    "authenticator app is not giving me the code", "I got a new phone and the MFA is not working",
    "the verification code never arrives on my mobile", "need to re-register my authenticator",
    "two factor prompt keeps failing", "token code rejected when I sign in",
    "lost my phone and cannot approve the sign in", "push notification for login approval does not come"],
    ["MFA verification failed", "Invalid token code"])
_t("password_expired_remote", "Identity", False, 0.60, 0.35, ("vpn", "account", 0.55), [
    "cannot connect remotely because my password has expired", "vpn login fails and I think my password needs changing",
    "remote login asks to change password but fails", "after the password expiry notice I cannot log in from home",
    "my password expired while I was travelling and now remote sign in fails",
    "login failing on vpn and email since password expired", "prompted to update password but the page errors out",
    "outside the office and unable to change my expired password"],
    ["Password expired", "Credentials rejected: password must be changed"])

_t("vpn_cannot_connect", "Network", False, 0.35, 0.8, ("vpn", "laptop", 0.90), [
    "unable to connect to the vpn", "vpn keeps showing connecting and never connects",
    "cannot access the company network from home", "vpn is not working since morning",
    "vpn connection fails right away", "remote access to office network is down for me",
    "the vpn client stays stuck on authenticating", "can't reach internal sites because vpn won't connect"],
    ["Connection failed: timeout", "VPN error 800"])
_t("vpn_certificate_error", "Network", False, 0.15, 1.2, ("vpn", "laptop", 0.90), [
    "vpn says certificate is invalid", "getting a certificate expired message on vpn",
    "vpn client complains about the security certificate", "certificate error when connecting to remote gateway",
    "my device certificate seems to be missing for vpn", "vpn blocked because of untrusted certificate",
    "need new vpn certificate installed", "cert validation failed on the vpn app"],
    ["Certificate validation failed", "CERT_EXPIRED 0x2746"])
_t("vpn_slow_or_drops", "Network", False, 0.15, 1.5, ("vpn", "laptop", 0.85), [
    "vpn disconnects every few minutes", "vpn is extremely slow during the day",
    "my vpn session keeps dropping during calls", "file downloads over vpn crawl",
    "vpn connects but pages take forever to load", "frequent disconnects on vpn, losing my work",
    "remote desktop over vpn is laggy", "vpn speed is terrible compared to last week"],
    ["Connection lost, reconnecting", "Tunnel dropped 721"])
_t("vpn_access_request", "Network", True, 0.0, 0.5, ("vpn", "account", 0.85), [
    "I need vpn access for my new role", "please grant me vpn access",
    "requesting remote access permission for the project", "new joiner needs vpn enabled",
    "my vpn access was removed, need it restored", "need access to the vpn group for travel next week",
    "please add me to the remote access group", "request for vpn permission for contractor on my team"],
    ["Access denied: not in vpn users group", "Remote access not authorised"])
_t("wifi_office_issue", "Network", False, 0.25, 1.0, ("laptop", "vpn", 0.60), [
    "office wifi keeps dropping on my floor", "cannot connect to the corporate wifi",
    "wifi is very slow in the meeting rooms", "my laptop does not see the office wireless network",
    "guest wifi works but corporate wifi does not", "wireless connection unstable at my desk",
    "wifi asks for credentials again and again", "no internet on wifi in the east wing"],
    ["Cannot connect to this network", "DHCP lease failed"])

_t("laptop_slow", "Endpoint", False, 0.25, 2.0, ("laptop", "software", 0.80), [
    "my laptop has become very slow", "laptop freezes when I open more than two applications",
    "everything takes ages to load on my laptop", "fan is loud and the machine is sluggish",
    "laptop takes ten minutes to boot", "applications hang and my laptop lags badly",
    "performance of my laptop dropped after the last update", "disk is almost full and the laptop crawls"],
    ["Not responding", "Low disk space warning"])
_t("laptop_hardware_fault", "Endpoint", False, 0.05, 3.5, ("laptop", "room_periph", 0.85), [
    "laptop battery drains in an hour", "my laptop shuts down suddenly and overheats",
    "blue screen appears every few hours", "screen flickers and goes black",
    "keyboard keys have stopped working", "laptop does not charge when plugged in",
    "touchpad is dead and the hinge is loose", "laptop will not turn on at all"],
    ["Stop code CRITICAL_PROCESS_DIED", "Battery health: replace soon"])
_t("software_install_request", "Endpoint", True, 0.05, 0.7, ("software", "laptop", 0.85), [
    "I need photoshop installed on my laptop", "please install the licensed analytics tool for my project",
    "request to install visual studio", "need admin approval to install a software package",
    "can you install python and docker on my machine", "requesting installation of the design software from the catalogue",
    "need a pdf editor installed, I do not have rights", "software installation request for the new team tool"],
    ["Administrator privileges required", "Installation blocked by policy"])
_t("software_update_failure", "Endpoint", False, 0.30, 1.2, ("software", "laptop", 0.75), [
    "windows update keeps failing with an error", "office update stuck at 30 percent",
    "application will not update to the latest version", "security patch fails to install and restarts in a loop",
    "update downloaded but installation rolls back", "browser update is blocked on my laptop",
    "endpoint agent update failed again", "software update error after restart"],
    ["Update failed 0x80070643", "Installation rolled back"])
_t("vpn_client_issue", "Endpoint", False, 0.30, 1.0, ("vpn", "software", 0.75), [
    "vpn client is missing from my laptop", "the vpn app crashes when I open it",
    "need the vpn client reinstalled after the laptop refresh", "vpn software shows an outdated version and will not start",
    "vpn app not available in the software centre", "vpn adapter disappeared after a windows update",
    "the vpn application will not launch", "vpn client installation fails on the new laptop"],
    ["VPN client failed to start", "Driver install error 1603"])

_t("finance_access_request", "BusinessApps", True, 0.0, 0.6, ("finance", "account", 0.85), [
    "need access to the finance system for month end", "please give me access to the expense approval module",
    "request for ledger view access in the finance application", "my role needs access to the payments dashboard",
    "access to budget reports in the finance tool is required", "adding a new analyst to the finance system, need permissions",
    "need read access to the accounts payable screens", "please extend my finance system access to the new cost centre"],
    ["You do not have permission to view this page", "Access denied 403 finance"])
_t("expense_report_error", "BusinessApps", False, 0.20, 1.2, ("finance", "software", 0.85), [
    "my expense report will not submit", "receipt upload fails in the expense tool",
    "expense claim shows policy violation but I do not know why", "unable to attach receipts to my claim",
    "expense report is stuck in draft", "wrong currency applied to my expenses",
    "expense approval status is not updating", "the expense app throws an error on submit"],
    ["Policy violation EXP-203", "Upload failed: file too large"])
_t("travel_reimbursement", "BusinessApps", False, 0.15, 1.5, ("finance", "email", 0.85), [
    "my travel reimbursement has not been paid", "travel booking shows pending for days",
    "need to change my flight booking in the travel portal", "hotel booking did not go through",
    "reimbursement for last month trip is missing", "travel request was approved but I cannot book",
    "per diem amount looks wrong on my claim", "trip cancelled and I need the refund processed"],
    ["Booking failed: policy check", "Payment pending"])
_t("finance_app_error", "BusinessApps", False, 0.20, 2.0, ("finance", "software", 0.85), [
    "finance application shows an error when I open reports", "purchase order screen keeps crashing",
    "invoice posting fails with an error", "the finance system is very slow at month end",
    "cannot post journal entries, page times out", "report export from the finance tool is blank",
    "ERP login works but dashboards do not load", "approval workflow in the finance system is not triggering"],
    ["Unexpected error ERP-5001", "Request timed out"])

_t("email_sync_issue", "Messaging", False, 0.35, 1.0, ("email", "account", 0.80), [
    "my email is not syncing on my phone", "outlook is not receiving new mails",
    "emails stuck in outbox", "mailbox shows disconnected in outlook",
    "mails are delayed by several hours", "cannot send emails, they bounce back",
    "outlook keeps asking for credentials", "email on mobile stopped updating after the password change"],
    ["Outlook disconnected", "Send/receive error 0x800CCC0E"])
_t("mailbox_full", "Messaging", False, 0.50, 0.5, ("email", "software", 0.90), [
    "mailbox is full and I cannot receive mail", "need more mailbox space",
    "storage quota exceeded on my email", "archive is not working and mailbox is almost full",
    "unable to send mails, mailbox over limit", "please increase my mailbox size",
    "deleted a lot of mails but the mailbox still shows full", "mailbox limit warning every day"],
    ["Mailbox quota exceeded", "552 5.2.2 over quota"])
_t("calendar_meeting_issue", "Messaging", False, 0.30, 1.0, ("email", "room_periph", 0.80), [
    "meeting invites are not showing in my calendar", "calendar shows wrong time zone for meetings",
    "cannot create teams meetings from outlook", "my calendar is not syncing with phone",
    "meeting room booking from calendar fails", "recurring meetings disappeared from my calendar",
    "unable to see colleague availability in scheduling assistant", "calendar permissions are not working for my delegate"],
    ["Free/busy information unavailable", "Meeting could not be created"])
_t("shared_mailbox_access", "Messaging", True, 0.0, 0.5, ("email", "account", 0.80), [
    "please give me access to the team shared mailbox", "need permission to send as the support mailbox",
    "add me to the shared inbox of the sales team", "request access to the finance shared mailbox",
    "new member needs access to the distribution list", "delegate access to my manager's mailbox is needed",
    "need shared mailbox added to my outlook", "request to be added to the group mailbox"],
    ["Access denied to mailbox", "You do not have permission to send as this mailbox"])

_t("how_to_question", "ServiceDesk", False, 0.60, 0.6, ("notsure", "software", 0.55), [
    "how do I set up my out of office reply", "where can I find the policy for working from abroad",
    "how to share a large file with an external partner", "how do I request a new headset",
    "need help finding the form for leave encashment", "how can I join the guest network for visitors",
    "can you tell me how to print from my laptop", "where do I submit a request for a standing desk"],
    ["", ""])
_t("meeting_room_av", "ServiceDesk", False, 0.20, 1.2, ("room_periph", "laptop", 0.85), [
    "projector in meeting room 4 is not working", "video conferencing screen in the board room shows no signal",
    "microphone in the meeting room is dead", "cannot cast my screen in the conference room",
    "the room panel does not show my meeting", "speakers in the training room crackle",
    "camera in the meeting room is not detected", "hdmi cable broken in room 12"],
    ["No signal", "Device not detected"])
_t("peripheral_request", "ServiceDesk", False, 0.10, 0.8, ("room_periph", "laptop", 0.85), [
    "need a new monitor for my desk", "my keyboard is faulty please replace",
    "request for a docking station", "need a wireless mouse and headset",
    "second monitor flickers, can I get a replacement", "please issue a laptop bag and charger",
    "need a webcam for video calls", "headset microphone is not working, need a new one"],
    ["", ""])

TYPE_NAMES = list(TYPES)
TYPE_TEAM = {k: v["team"] for k, v in TYPES.items()}

# category -> distribution of issue types. "correct" = types owned by the default team,
# "wrong" = types owned by another team (the employee picked the wrong category).
MIX = {
    "password_reset": dict(correct={"password_reset": .55, "account_locked": .30, "mfa_problem": .15},
                           wrong={"vpn_cannot_connect": .3, "email_sync_issue": .3, "laptop_slow": .2, "how_to_question": .2}),
    "vpn_access": dict(correct={"vpn_cannot_connect": .30, "vpn_certificate_error": .12, "vpn_slow_or_drops": .13,
                                "vpn_access_request": .35, "wifi_office_issue": .10},
                       wrong={"mfa_problem": .30, "password_expired_remote": .30, "vpn_client_issue": .25, "laptop_slow": .15}),
    "laptop_performance": dict(correct={"laptop_slow": .5, "laptop_hardware_fault": .25, "software_update_failure": .25},
                               wrong={"wifi_office_issue": .25, "vpn_slow_or_drops": .25, "email_sync_issue": .25, "peripheral_request": .25}),
    "software_installation": dict(correct={"software_install_request": .6, "software_update_failure": .25, "vpn_client_issue": .15},
                                  wrong={"finance_app_error": .25, "shared_mailbox_access": .2, "how_to_question": .3, "peripheral_request": .25}),
    "travel_expense": dict(correct={"expense_report_error": .45, "travel_reimbursement": .40, "finance_app_error": .15},
                           wrong={"how_to_question": .4, "email_sync_issue": .2, "password_reset": .2, "laptop_slow": .2}),
    "finance_system_access": dict(correct={"finance_access_request": .6, "finance_app_error": .25, "expense_report_error": .15},
                                  wrong={"shared_mailbox_access": .3, "vpn_access_request": .3, "software_install_request": .2, "account_locked": .2}),
    "email_issue": dict(correct={"email_sync_issue": .4, "mailbox_full": .3, "calendar_meeting_issue": .2, "shared_mailbox_access": .1},
                        wrong={"password_reset": .3, "mfa_problem": .3, "laptop_slow": .2, "vpn_cannot_connect": .2}),
    "other_unclear": dict(correct={"how_to_question": .5, "meeting_room_av": .25, "peripheral_request": .25},
                          wrong={"vpn_access_request": .10, "software_install_request": .14, "finance_access_request": .07,
                                 "shared_mailbox_access": .07, "laptop_slow": .10, "laptop_hardware_fault": .05,
                                 "mfa_problem": .07, "email_sync_issue": .08, "mailbox_full": .04,
                                 "calendar_meeting_issue": .05, "expense_report_error": .06, "travel_reimbursement": .04,
                                 "wifi_office_issue": .05, "account_locked": .04, "password_expired_remote": .04}),
}
for _c, _m in MIX.items():     # sanity: weights sum to 1 and correct/wrong teams are what they claim to be
    for _k in ("correct", "wrong"):
        assert abs(sum(_m[_k].values()) - 1) < 1e-9, (_c, _k)
    assert all(TYPE_TEAM[t] == DEFAULT_TEAM[_c] for t in _m["correct"]), _c
    assert all(TYPE_TEAM[t] != DEFAULT_TEAM[_c] for t in _m["wrong"]), _c

OPENERS = ["Hi team,", "Hello,", "Hi,", "Dear support,", "", "", ""]
CLOSERS = ["Thanks.", "Thanks in advance.", "Regards", "Please help.", "Urgent!", "", "", ""]
DETAILS = ["I am working from home today.", "This started this morning.", "I tried restarting but it did not help.",
           "I have a deadline today.", "It was working fine last week.", "Other people on my team face the same.",
           "I am travelling next week so this is a bit urgent.", "Please advise.", "", "", ""]
PRIV_DETAILS = ["My manager has approved this by email.", "It is needed for the audit project.",
                "This is for a new joiner starting Monday.", "Approval is attached to the request."]
MENTIONS = ["I also noticed my email acting up.", "My laptop has been slow lately too.", "Vpn was fine yesterday.",
            "Might be related to the recent update.", "I changed my password last week.", "I recently got a new phone.",
            "Wifi at home is fine.", "The finance tool works normally."]
VAGUE = ["not working", "need help urgently", "facing an issue with my system", "please check my request",
         "something is wrong since morning", "issue with access", "cannot do my work", "system problem, kindly resolve",
         "it is not opening", "please assist asap", "facing problem again", "help needed"]

# Simple keyword rules ("rules only" baseline). First match wins; no match = no decision.
RULES = [("certificate", "Network"), ("vpn", "Network"), ("wifi", "Network"), ("wireless", "Network"),
         ("password", "Identity"), ("locked", "Identity"), ("authenticator", "Identity"), ("mfa", "Identity"),
         ("verification code", "Identity"), ("expense", "BusinessApps"), ("reimbursement", "BusinessApps"),
         ("travel", "BusinessApps"), ("finance", "BusinessApps"), ("outlook", "Messaging"), ("mailbox", "Messaging"),
         ("email", "Messaging"), ("calendar", "Messaging"), ("install", "Endpoint"), ("update", "Endpoint"),
         ("laptop", "Endpoint"), ("battery", "Endpoint"), ("projector", "ServiceDesk"), ("monitor", "ServiceDesk"),
         ("meeting room", "ServiceDesk")]
