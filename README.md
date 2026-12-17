# The Butterfly Effect of Baseball

Research code by **Jordan Nix** (University of North Alabama) for an unreviewed
research working paper on competition in Major League Baseball free agency.

The study asks two questions:

1. Can historical free-agent signing timing be predicted from player features
   (age, WAR, role, within-role rank)?
2. In a simulated 30-team bidding market, does better prediction of market
   disruption ("ripple" effects from rival signings) actually produce better
   recruitment decisions?

## What's here

| File | Purpose |
|---|---|
| `study.py` | Bidding-engine module: historical signing-timing models plus the original 30-team auction simulation |
| `extension.py` | Revision 4 extension: expanded historical sample, rolling-origin evaluation, fresh-market simulation across three rival regimes, adaptive-policy and ripple-predictor validation |
| `diagnostics.py` | Transfer-cohort forecasts, block-bootstrap Brier comparison, and paper figures |
| `test_extension.py` | Automated checks on the generated datasets and policy metrics |
| `requirements.txt` | Pinned Python dependencies (NumPy, pandas, scikit-learn, matplotlib) |

## Headline results (working paper, revision 4)

- Rank logistic model: pooled rolling AUC **0.724**, Brier **0.216** vs. 0.251
  for the historical-rate baseline. Latest-year AUC 0.654; unseen-name AUC 0.545.
- Simulated ripple predictor: event AUC **0.807**, R² 0.216 — but a zero
  forecast still wins on MAE.
- Selected adaptive policy: mean gain **+0.011** units in the primary regime
  (95% interval includes zero), +0.006 with mixed rivals, −0.087 under higher
  rival offers. An apparent 16.2% advantage in the initial experiment did not
  survive more demanding market assumptions.

Better prediction of market disruption did not necessarily produce better
recruitment decisions. No causal MLB effect or advantage over actual front
offices is claimed.

## Data

This repository contains **code only**. The historical dataset was transcribed
from MLB.com free-agent lists; redistribution rights have not been cleared, so
the data files (`original_players.csv`, `extra_players.txt`,
`transfer_players.txt`, `players_raw.txt`) and the manuscript are not included.
The code is deterministic by fixed seed and asserts its constraints on each of
6,250 simulated allocations; all prices, payrolls, and performance shocks in
the simulation are synthetic.

## Disclosure

This project received substantial AI assistance (ChatGPT) with code, data
transcription, execution, analysis, and drafting. The author supplied the
topic, objectives, prior code, and revision direction. The paper is a learning
project and has not been peer reviewed, submitted, or endorsed by any faculty
or journal.
