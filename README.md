# Training a small LLM with GRPO to make NFL betting decisions

Zeke Romero, Nathan Khazam, Dukhwan Kim · Deep Reinforcement Learning final project, CU Boulder, Fall 2026

Can GRPO teach a small LLM useful reasoning when the reward is extremely noisy?
We fine-tune Qwen2.5-1.5B with LoRA + GRPO to pick NFL games against the
spread, and compare it with the untrained model and simple baselines on seasons
it never trained on.

**Report:** [`docs/report.pdf`](docs/report.pdf)

[![Open training notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZekeRomero/nfl-grpo/blob/main/notebooks/train_grpo.ipynb) training (GPU)
[![Open analysis notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ZekeRomero/nfl-grpo/blob/main/notebooks/analysis.ipynb) reproduce every table and figure (no GPU)

## Results

GRPO taught the model to answer in the right format, but not to pick games.
Every trained model fell into a one-rule shortcut, and no model beat the market.

Test seasons 2023-2025 (672 games, 15 pushes), final runs:

| Model | Unparseable | Bets | Win rate (95% CI) | Units at -110 | Home picks | Favorite picks | Brier | ECE |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Untrained | 118 | 539 | 46.8% (42.5-50.8) | -57.9 | 4.9% | 42.8% | 0.385 | 0.357 |
| GRPO, win reward | 0 | 657 | 46.7% (42.8-50.5) | -70.9 | 39.4% | 6.4% | 0.381 | 0.357 |
| GRPO, Brier reward | 3 | 654 | 52.0% (48.2-56.0) | -4.9 | 81.0% | 48.4% | 0.268 | 0.126 |
| Always home | 0 | 657 | 51.3% (47.3-55.1) | -13.6 | 100% | 58.6% | | |
| Always favorite | 0 | 657 | 52.1% (48.2-55.9) | -4.1 | 58.6% | 100% | | |
| Logistic regression | 0 | 657 | 49.9% (46.1-53.7) | -30.8 | 15.6% | 41.2% | 0.250 | 0.018 |

Break-even at -110 is 52.4%. Every interval includes 50%.

- **Format:** unparseable answers fell from 118 of 672 to 3 or fewer.
- **Picks:** the win-reward model matched the untrained model; the Brier-reward
  model tied always-favorite. Neither difference from the untrained model is
  significant (paired McNemar p = 0.68 and 0.11).
- **Shortcuts:** the win-reward model picks the underdog 94% of the time and the
  Brier-reward model picks home 81%. The two pilot runs fell into two other
  rules (away 96%, favorite 81%). Each model's win rate tracks its rule's.
- **Validation was misleading:** the win-reward model won 54.4% on 2022 and
  46.7% on test, because underdogs covered 53.5% in 2022 and 47.9% after.
- **Calibration:** the Brier reward cut ECE from 0.357 to 0.126, but its Brier
  score (0.268) is still worse than always saying 50% (0.250).
- **Consistency:** listing the home team's stats first changes 67% of the
  win-reward model's picks; renaming the teams changes 17-35%.

<p align="center">
  <img src="figures/fig3_shortcut_map.png" width="640" alt="Home-pick rate against favorite-pick rate for each model, next to the four one-rule strategies">
</p>

**Limits.** One seed per setting, 300 training games per run (12% of the
training set), and about 650 test bets per model. Detecting a true 55% win
rate against break-even would take roughly 2,200 bets.

## Two rounds of runs

| Round | Folder suffix | What changed | Used for |
| --- | --- | --- | --- |
| Pilot | `_v2` | System prompt showed `<pick>HOME</pick> or <pick>AWAY</pick>`; many answers copied both | A second look at stability, scored on single-pick answers only |
| Final | `_v3` | Prompt shows one `<pick>SIDE</pick>` line; the parser rejects answers naming both sides | Every headline number |

Both rounds use the same seed (0), data split and hyperparameters.

## Quick start

```bash
pip install -r requirements.txt
python scripts/build_dataset.py     # downloads nflverse data, writes data/*.jsonl
python scripts/check_leakage.py     # verifies features only use earlier games
python scripts/run_baselines.py     # always-home, always-favorite, logistic regression
python scripts/analyze_runs.py results results/final_v3 v3   # tables from the saved runs
python scripts/make_figures.py      # figures/ from the saved runs
```

Training runs on a free Colab T4: open `notebooks/train_grpo.ipynb`, run all.
Run it once with `REWARD = "win"` and once with `"brier"`. The notebook installs
Unsloth and TRL itself; `requirements.txt` covers only the CPU-side scripts.
Training takes about 45 minutes per run, and about 75 minutes end to end with the before-and-after evaluations. Results are written to Google Drive.

## Layout

| Path | What it is |
| --- | --- |
| `nflgrpo/data.py` | Downloads nflverse games + weekly team stats, builds season-to-date features |
| `nflgrpo/prompts.py` | Row -> chat prompt; metamorphic prompt variants |
| `nflgrpo/rewards.py` | Output parser and the two GRPO reward sets (`win`, `brier`) |
| `nflgrpo/baselines.py` | Always-home, always-favorite, logistic regression |
| `nflgrpo/evaluate.py` | Win rate, profit at -110, Brier, ECE, bootstrap CIs, shortcut and consistency checks |
| `notebooks/train_grpo.ipynb` | Untrained eval -> GRPO training -> trained eval, on Colab |
| `notebooks/analysis.ipynb` | Rebuilds the data, baselines, tables and figures from saved outputs, no GPU |
| `scripts/build_dataset.py` | Writes `data/games_features.csv` and the train/val/test prompt files |
| `scripts/check_leakage.py` | Checks that no feature uses the game itself or later games |
| `scripts/run_baselines.py` | Scores the three baselines on validation and test |
| `scripts/analyze_runs.py` | Metrics, paired tests, answer types and reasoning audit for a pair of runs |
| `scripts/make_figures.py` | The five figures in the report |
| `data/` | The released pre-game prompt dataset (`train.jsonl`, `val.jsonl`, `test.jsonl`) and features |
| `results/win_300steps_v3/`, `results/brier_300steps_v3/` | Final runs: every model answer, training log, metrics, metamorphic tests |
| `results/final_v3/` | Analysis of the final runs (`analyze_runs.py` output) |
| `results/*_v2/`, `results/pilot_v2/` | Pilot runs and their analysis |
| `figures/` | Report figures for the final runs |
| `docs/report.pdf` | Final report |

## Trained weights

The two LoRA adapters (about 74 MB each, rank 16 on `unsloth/Qwen2.5-1.5B-Instruct`)
are not stored in git, to keep the clone in the training notebook small.
<!-- TODO: upload lora/ from each v3 run to Hugging Face and replace this line with the two links. -->
Weights: to be published on Hugging Face.

## Design decisions

- **Split:** train 2010-2021, tune on 2022, test on 2023-2025. Regular season only.
- **No leakage:** every stat is the mean of that team's *earlier* games in the same
  season. Games where either team has played fewer than 3 games are dropped
  (`--min-games`).
- **Spread:** nflverse `spread_line` (positive = home favored). Home covers when
  `home_score - away_score > spread_line`. Pushes are excluded from win rate and
  profit.
- **Anonymised prompts:** teams appear as "Team A at Team B" with no season year,
  so the model cannot answer by recalling the real game. The `real_names_season`
  variant measures how much it would have gained from recall.
- **Rewards:** wrong and unparseable picks both score 0, so the model is never
  paid for refusing to answer. `win` = 1 if the pick covered. `brier` =
  1 - (confidence - outcome)^2.
- **Metamorphic tests:** renaming the teams, swapping the labels, or reordering
  the stat blocks must not change the pick. `evaluate.consistency` reports how
  often it does.
- **Break-even:** 52.38% at -110. A result "beats the market" only if the lower
  end of its 95% bootstrap interval is above that.

## Data and license

Game results, closing spreads and team statistics come from
[nflverse](https://github.com/nflverse); see their repositories for data terms.
Code in this repository is released under the [MIT License](LICENSE).
