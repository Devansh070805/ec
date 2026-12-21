# Employee Support Desk: working prototype

Ericsson NextGen Innovate 2026-27, Employee Support Desk case. This turns our slide proposal into something that runs: synthetic tickets, trained routing models, a simulation of the desk, and old-vs-new comparisons on identical tickets.

**Everything here is synthetic.** The data is generated and calibrated to the table in the case brief. Savings come out of simulated process mechanics, but several mechanisms rest on our assumptions. All of them live in `config.yaml`. This shows that the mechanism works and which assumptions matter. It does not prove real-world savings.

## Run it

```bash
pip install -r requirements.txt
./run_all.sh                 # rebuilds everything (about 25-30 min on 2 CPU cores)
open report/dashboard.html   # the full write-up, self-contained
streamlit run app.py         # live demo: type a ticket, see what the pipeline does
```

| File | What it does |
|---|---|
| `config.yaml` | every assumption (section `brief` is copied from the case study) |
| `taxonomy.py`, `generator.py` | 25 issue types, 6 teams, ticket text and smart-form answers; hidden ground truth per ticket |
| `models.py` | TF-IDF + logistic regression, probability calibration, 85% gate, weekly retraining |
| `sim.py` | event simulation of the desk (agents, queues, bounces, approvals, repeats), working hours Mon-Fri 09-18 |
| `calibrate.py` | fits hands-on hours and approver speed so the **old** process reproduces the brief |
| `experiments.py` | main comparison, ablation, sensitivity |
| `scenarios.py` | harder data, and the failing-classifier (Plan B) test |
| `report.py`, `app.py` | charts and dashboard; live demo |

## Live demo tabs (`streamlit run app.py`)

1. **Employee**: fill the smart form, see the predicted team, confidence, self-help article, then submit the ticket.
2. **Routing Lead**: tickets below the 85% gate wait here. The Routing Lead picks the team and says whether it is an access request.
3. **Approver**: access requests wait here for a human Approve or Reject. Nothing is ever auto-approved.
4. **Ticket tracker**: what the employee sees as the ticket moves through the steps.

The tabs share a small demo queue (`data/demo_queue.db`, created on first use, cleared with the sidebar button).

## What was built, mapped to the deck

| Deck element | In the prototype |
|---|---|
| Smart form (3 questions) | form fields (system, error text, device) feed the classifier |
| Smart routing with a 85% gate | TF-IDF word and word-pair features + logistic regression (not embeddings); classifier gives team probabilities; at or above 85% goes straight to the team, below goes to the Routing Lead (a person, 2.5 min per ticket, taken from the ServiceDesk team) |
| Self-help article first | a fixed article per predicted issue type (25 hand-written articles, looked up by the classifier's output, no semantic search); success rate per type (assumption) |
| Expert matching | ticket goes to the best-scoring person in the team who can start within 15 minutes |
| Approval fast lane | complete requests, reminder after 2 h, backup approver after 4 h. Never auto-approved |
| Close the loop | "did this fix it?" check removes 15% of repeat contacts |
| Weekly retraining | six weekly models trained on resolved, corrected tickets |
| Control group | 10% of pilot tickets stay on the old process inside the new arm |
| Plan B | failing-classifier scenario with a weekly 50-ticket hand-check |

## How "with vs without the pipeline" is compared

1. Both arms process **the same tickets with the same random numbers** (per-ticket common random numbers), so differences are caused by the process, not luck.
2. Hidden truth per ticket (true issue type and team) lets us score routing, which a real desk can only guess at.
3. The old-process arm is calibrated on a **separate** ticket stream and then checked on the experiment stream.
4. Results are averaged over 8 independent ticket streams (new random tickets each time, with models trained only on history).
5. Checks: all components switched off equals the old process exactly (0.00 h difference); perfect routing as an upper bound; categories outside the pilot do not move; the 10% comparison group inside the new arm behaves like the old process.

## Results (pilot weeks 9-12 equivalent, pilot categories Other + VPN)

| Measure | Old | Pipeline |
|---|---|---|
| Average resolution time | 22.8 h | **9.95 h** (95% interval 9.9 to 10.0; target < 10 h; deck modeled 9.0 h) |
| Other / unclear alone | 25.7 h | 12.2 h |
| VPN access alone | 20.1 h | 8.1 h |
| Reaches wrong team first | 40% | 1% |
| Repeat contacts | 23% | 13% |
| Whole company, volume-weighted | 17.06 h | 13.7 h (deck 12.9 h) |

Median ticket drops from 16.8 h to 1.9 h, but the slowest tenth still take about 23 h (old: 69 h).

Where the saving comes from (pilot hours saved, switched on one at a time): routing 5.8, self-help 1.3, expert matching 1.9, approval fast lane 3.9, close-the-loop 0 on hours (it cuts repeats). Removing one component from the full pipeline costs: routing +4.7 h, approval +3.9 h, expert +1.9 h, self-help +0.9 h.

## What the prototype says about the deck

- **The result is at the target, not safely under it.** 9.95 h against a 10 h goal. Plausible changes to our own assumptions move it from about 9 h to about 12 h (sensitivity chart).
- **The approval fast lane depends on requests really arriving complete.** We assumed the smart form cuts incomplete requests from 45% to 5%. If it only gets them to 45% (no improvement), the pilot ends at 11.2 h. Measure this first in a real pilot.
- **Routing and approvals are the two big wins.** The deck had self-help and expert matching as larger contributors; here they save less, because tickets people can fix themselves are the easy ones, and expert matching only helps if it avoids queues.
- **Wrong-team tickets cost more than the deck assumed**: about 14 h each (5.8 h saved across the pilot, divided by the 40% that were misrouted), against 8 h assumed in the deck.
- **Other / unclear alone does not reach 10 h** (12.2 h). The target holds only as the two-category average.
- **The Routing Lead is the single point of failure.** About 230 tickets a week fall below the gate. At 2.5 minutes each that is fine; at 20 minutes the queue grows without limit and the pilot becomes slower than today (41 h). Name and test a backup person.
- **The 85% gate barely changes hours** (60% to 95% gives 9.9 to 10.0 h). It controls accuracy of automatic routing, about 99%.
- **Deck's "unresolved tickets rise" alarm would not catch a failing classifier**: with 40% of tickets misrouted the pilot still has fewer open tickets than the comparison group. The weekly 50-ticket hand-check catches it in the first bad week.
- **Switching everything off is not always right.** At 40% failures the pipeline (17 h) still beats the old process (23 h); break-even is around 70-80% failures. A better Plan B is to switch off auto-routing only and keep the approval fast lane (not simulated).
- Generator vs deck: the deck assumed about half of Other tickets need approval; our generator has about 18% (VPN about 24%). Self-help share of tickets is about 22% in the prototype, against about 25% in the deck.

## Classifier results (held-out tickets, 20% new phrasing)

| Inputs | Right team first time |
|---|---|
| Today: employee's category decides | 60.3% |
| Keyword rules | 66.8% |
| Text only | 82% |
| Text + category | 85% |
| Text + smart form | 94.7% |
| Text + form + category (used) | 95.4%; 88% routed automatically at 98.7% accuracy |

The smart form is the biggest single gain. These numbers are flattering: the text is written by us and a real desk will be messier. The "hard" scenario (vaguer text, noisier forms, 40% new phrasing, model not retrained) gives 88% accuracy and 67% auto-routed; the pilot still reaches about 10.9 h but the Routing Lead then sees about 850 tickets a week.

## Honest limits and things we changed

- **Synthetic data, assumed mechanisms.** Calibrated to the brief: today's hours, wrong-routing and repeat rates by category (all within about 10%: Finance +10%, Software +6%). Not observed anywhere: approver speed after the fast lane, how many people follow self-help articles, how much reminders help, expert speed advantage, how much close-the-loop cuts repeats.
- **Employee satisfaction is not simulated.** It needs real people. The other five of the deck's six measures are.
- **Design change made after seeing results.** In the first run the expert-matching rule allowed a 2-hour wait for the best expert. That made it worthless (net +0.2 h), so we changed the default to 0.25 h (the deck says "available person"). With the original 2 h setting the pilot lands at **11.6 h, above the target**. Sensitivity chart shows the whole range; first run is kept in `results/archive_run1_queuecap2h/`.
- **Another post-hoc change.** The first generator made form noise independent of vague text and gave 96.1% accuracy; we made vague writers also fill the form badly (95.4%). First metrics kept in `results/model_metrics_run1_independent_noise.json`.
- **Elapsed hours include nights and weekends**, so shaving one hand-off often saves a whole overnight gap.
- The live window is 6 weeks (go-live at week 7), 4 of them measured.
- Calibration residuals: simulated Finance 33.0 h vs brief 30; Software 19.1 vs 18.
