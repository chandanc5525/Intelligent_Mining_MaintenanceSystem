"""
Rebuild data/interim tables and docs/images charts for the planner data.

Usage (from the repo root):
    python src/data/generate_dataset.py
    python src/visualization/run_eda.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eda  # noqa: E402

RAW, INTERIM, IMAGES = ROOT / "data/raw", ROOT / "data/interim", ROOT / "docs/images"
INTERIM.mkdir(parents=True, exist_ok=True); IMAGES.mkdir(parents=True, exist_ok=True)

risk = pd.read_csv(RAW / "bearing_risk_scores.csv")
spares = pd.read_csv(RAW / "spares_inventory.csv")
crew = pd.read_csv(RAW / "crew_roster.csv")
win = pd.read_csv(RAW / "shutdown_windows.csv", parse_dates=["window_start", "window_end"])
sc = pd.read_csv(RAW / "scenarios.csv")

rb = pd.crosstab(risk.conveyor_id, risk.risk_band)[["Low", "Medium", "High"]]
rb.to_csv(INTERIM / "risk_band_by_conveyor.csv")
sc.expected_outcome.value_counts().to_frame("scenarios").to_csv(INTERIM / "scenario_outcomes.csv")
cov = crew[crew.available == 1].assign(mech=crew.skills.str.contains("Mechanical")).groupby(["mine_id", "shift"]).mech.mean().unstack()
cov.round(3).to_csv(INTERIM / "mechanical_crew_coverage.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))
axes[0].hist(risk.failure_risk, bins=40, color=eda.TEAL, edgecolor="white"); axes[0].set_title("Failure risk across 500 idlers")
axes[0].axvline(0.5, color=eda.CORAL, ls="--", label="High risk (>= 0.5)"); axes[0].axvline(0.2, color=eda.GREY, ls="--", label="Medium risk (>= 0.2)")
axes[0].legend(frameon=False); axes[0].set_xlabel("predicted probability of failure within 7 days")
rb.plot(kind="barh", stacked=True, ax=axes[1], color=[eda.TEAL, eda.GREY, eda.CORAL]); axes[1].set_title("Risk bands by conveyor")
axes[1].legend(frameon=False, ncol=3)
eda._save(fig, IMAGES / "risk_overview.png")

start = pd.Timestamp("2026-01-26")
fig, ax = plt.subplots(figsize=(12, 3.4))
convs = sorted(win.conveyor_id.unique())
for i, c in enumerate(convs):
    for _, w in win[win.conveyor_id == c].iterrows():
        d0 = (w.window_start - start).total_seconds() / 86400
        d1 = (w.window_end - start).total_seconds() / 86400
        ax.barh(i, d1 - d0, left=d0, color=eda.CORAL if w.window_start.hour >= 22 else eda.NAVY, height=0.5)
ax.axvline(7, color=eda.CORAL, ls="--", lw=1.5); ax.text(7.15, -0.35, "7-day failure horizon", color=eda.CORAL, va="center")
ax.set_yticks(range(len(convs)), convs); ax.set_xlabel("days from planning start (2026-01-26)"); ax.set_xlim(0, 14)
ax.set_title("Shutdown windows (night-shift windows in coral)")
eda._save(fig, IMAGES / "shutdown_windows.png")
print("EDA outputs written")
