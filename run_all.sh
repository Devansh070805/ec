#!/usr/bin/env bash
# Rebuilds everything from scratch (about 25-30 minutes on 2 CPU cores). Run from this folder.
set -euo pipefail
python3 generator.py            # synthetic tickets -> data/*.joblib  (validated against the brief)
python3 models.py               # train routing models, weekly retraining -> results/model_metrics.json
python3 calibrate.py            # fit hands-on hours and approver speed so the OLD process matches the brief
python3 experiments.py main     # old vs new on 8 independent ticket streams
python3 experiments.py ablation 4
python3 experiments.py sensitivity 2
python3 scenarios.py hard
python3 scenarios.py guardrail
python3 report.py               # charts + report/dashboard.html
echo "done. Open report/dashboard.html or run: streamlit run app.py"
