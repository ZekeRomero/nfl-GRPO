"""Draw the five figures used in the final report and slides.

Reads the saved run files in results/, so it needs no GPU and no retraining.

    python scripts/make_figures.py                 # final runs (v3) -> figures/
    python scripts/make_figures.py results figures v3

Figures:
    fig1_learning_curves.png   reward terms per training step, both final runs
    fig2_win_rates.png         win rate vs the spread with 95% intervals, val and test
    fig3_shortcut_map.png      home-pick rate vs favorite-pick rate, with the one-rule strategies
    fig4_consistency.png       metamorphic tests: share of picks unchanged by rewording
    fig5_confidence.png        stated confidence vs actual win rate, test seasons
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figures")
SUFFIX = sys.argv[3] if len(sys.argv) > 3 else "v3"
PILOT = RUNS / "pilot_v2" / "metrics.csv"  # optional: adds the pilot runs to the shortcut map
OUT.mkdir(parents=True, exist_ok=True)

W, B = RUNS / f"win_300steps_{SUFFIX}", RUNS / f"brier_300steps_{SUFFIX}"
BREAKEVEN = 100 * 110 / 210

BLUE, ORANGE, AQUA, GREY, INK, SUB = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#cccccc", "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB,
    "text.color": INK, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 200, "savefig.facecolor": "white",
})
NAMES = {"untrained": "Untrained", "grpo_win": "GRPO win reward", "grpo_brier": "GRPO Brier reward",
         "always_home": "Always home", "always_favorite": "Always favorite",
         "logistic_regression": "Logistic regression"}
COL = {"Untrained": AQUA, "GRPO win reward": BLUE, "GRPO Brier reward": ORANGE}


def summary():
    """One row per (model, split) from the two runs' results.csv and baselines."""
    rows = []
    for run in (W, B):
        r = pd.read_csv(run / "results.csv", index_col=0)
        for key, row in r.iterrows():
            model, split = key.rsplit("_", 1)
            rows.append({"model": NAMES[model], "split": split, **row.to_dict()})
    for split, f in (("val", "baselines_validation.csv"), ("test", "baselines_test.csv")):
        r = pd.read_csv(B / f, index_col=0)
        for key, row in r.iterrows():
            rows.append({"model": NAMES[key], "split": split, **row.to_dict()})
    return pd.DataFrame(rows).drop_duplicates(["model", "split"]).set_index(["model", "split"])


def train_log(run, outcome):
    t = pd.read_csv(run / "train_log.csv")
    t = t[t["step"].notna() & t["rewards/format_reward/mean"].notna()]
    return pd.DataFrame({"step": t["step"], "format": t["rewards/format_reward/mean"],
                         "outcome": t[f"rewards/{outcome}_reward/mean"],
                         "home": t["rewards/home_pick_monitor/mean"]})


S = summary()
win_log, brier_log = train_log(W, "win"), train_log(B, "brier")
roll = lambda s: s.rolling(6, min_periods=1).mean()  # noqa: E731  (6 log points = 30 steps)


def curve(ax, log, col, color, label):
    ax.plot(log.step, log[col], color=color, alpha=0.25, lw=1)
    ax.plot(log.step, roll(log[col]), color=color, lw=2, label=label)


# ---------- Figure 1: learning curves ----------
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True)
ax = axes[0, 0]
curve(ax, win_log, "format", BLUE, "Win-reward run")
curve(ax, brier_log, "format", ORANGE, "Brier-reward run")
ax.axhline(0.25, color=GREY, lw=1, ls="--")
ax.text(4, 0.253, "maximum 0.25", fontsize=8, color=SUB, va="bottom")
ax.set_title("(a) Format reward", loc="left", fontsize=10)
ax.set_ylabel("Mean reward per sampled answer")
ax.set_ylim(0.05, 0.275)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ax = axes[0, 1]
curve(ax, win_log, "home", BLUE, None)
curve(ax, brier_log, "home", ORANGE, None)
ax.axhline(0.5, color=GREY, lw=1, ls="--")
ax.text(4, 0.51, "balanced 0.5", fontsize=8, color=SUB, va="bottom")
ax.set_title("(b) Share of sampled answers picking HOME", loc="left", fontsize=10)
ax.set_ylabel("Share of 8 samples")
ax.set_ylim(0.1, 0.85)
ax = axes[1, 0]
curve(ax, win_log, "outcome", BLUE, None)
ax.axhline(0.5, color=GREY, lw=1, ls="--")
ax.text(296, 0.36, "coin flip with a valid pick = 0.5", fontsize=8, color=SUB, va="top", ha="right")
ax.set_title("(c) Outcome reward, win-reward run (1 if pick covered)", loc="left", fontsize=10)
ax.set_ylabel("Mean reward per sampled answer")
ax.set_ylim(0.1, 0.85)
ax.set_xlabel("Training step (1 game x 8 sampled answers)")
ax = axes[1, 1]
curve(ax, brier_log, "outcome", ORANGE, None)
ax.axhline(0.75, color=GREY, lw=1, ls="--")
ax.text(4, 0.76, "always answering confidence 0.5 = 0.75", fontsize=8, color=SUB, va="bottom")
ax.set_title("(d) Outcome reward, Brier-reward run (1 - squared error)", loc="left", fontsize=10)
ax.set_ylim(0.1, 0.85)
ax.set_xlabel("Training step (1 game x 8 sampled answers)")
fig.suptitle("Figure 1. Learning curves, final runs (thin: logged every 5 steps; thick: 30-step rolling mean)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig1_learning_curves.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: win rates ----------
order = ["Always favorite", "Always home", "Logistic regression", "Untrained", "GRPO win reward", "GRPO Brier reward"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
for ax, split, title in zip(axes, ("val", "test"), ("Validation season 2022", "Test seasons 2023-2025")):
    for i, m in enumerate(order):
        r = S.loc[(m, split)]
        c = COL.get(m, GREY)
        ax.errorbar(r.win_rate, i, xerr=[[r.win_rate - r.win_rate_lo], [r.win_rate_hi - r.win_rate]],
                    fmt="o", color=c, ms=8, lw=2, capsize=3)
        ax.text(63.5, i, f"{r.win_rate:.1f}%  (n={int(r.n_bets)})", va="center", fontsize=9, color=INK)
    ax.axvline(BREAKEVEN, color=INK, lw=1, ls="--")
    ax.axvline(50, color=GREY, lw=1)
    ax.text(52.7, len(order) - 0.45, "break-even 52.4%", fontsize=8, color=SUB)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, color=INK)
    ax.set_xlim(36, 74)
    ax.set_ylim(-0.6, len(order) - 0.15)
    ax.set_xlabel("Win rate against the spread, 95% bootstrap interval")
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="y", visible=False)
fig.suptitle("Figure 2. Win rate against the spread, final runs (n = bets placed; pushes and unparseable answers excluded)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig2_win_rates.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure 3: shortcut map ----------
base = S.loc[("Always home", "test")]
home_fav = base.favorite_pick_rate  # % of games where the home team is favored
fig, ax = plt.subplots(figsize=(7.4, 5.6))
corners = [("Always home", 100, home_fav, (-8, 10), "right"), ("Always away", 0, 100 - home_fav, (8, -16), "left"),
           ("Always favorite", home_fav, 100, (10, -3), "left"), ("Always underdog", 100 - home_fav, 0, (10, 0), "left")]
for name, x, y, off, ha in corners:
    ax.scatter(x, y, marker="s", s=70, color="white", edgecolor=GREY, lw=1.5, zorder=2)
    ax.annotate(name, (x, y), off, textcoords="offset points", ha=ha, fontsize=9, color=SUB)
pts = [("Untrained", "Untrained (final prompt)" if PILOT.exists() else "Untrained", AQUA, "o", (10, 6), "left"),
       ("GRPO win reward", "Win reward, final run", BLUE, "o", (-10, 8), "right"),
       ("GRPO Brier reward", "Brier reward, final run", ORANGE, "o", (-4, -18), "center"),
       ("Logistic regression", "Logistic regression", GREY, "o", (10, -14), "left")]
for m, lab, c, mk, off, ha in pts:
    r = S.loc[(m, "test")]
    ax.scatter(r.home_pick_rate, r.favorite_pick_rate, s=110, color=c, marker=mk, edgecolor="white", lw=1.5, zorder=3)
    ax.annotate(lab, (r.home_pick_rate, r.favorite_pick_rate), off, textcoords="offset points", ha=ha, fontsize=9)
note = "Circles: final runs."
if PILOT.exists():
    p = pd.read_csv(PILOT).set_index(["model", "split", "scoring"])
    for m, lab, c, off, ha in (("win", "Win reward, pilot run", BLUE, (10, 18), "left"),
                               ("brier", "Brier reward, pilot run", ORANGE, (12, -4), "left"),
                               ("untrained", "Untrained (pilot prompt)", AQUA, (-10, 6), "right")):
        r = p.loc[(m, "test", "strict")]
        ax.scatter(r.home_pick_pct, r.favorite_pick_pct, s=110, color=c, marker="D", edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(lab, (r.home_pick_pct, r.favorite_pick_pct), off, textcoords="offset points", ha=ha, fontsize=9)
    note += " Diamonds: pilot runs (earlier prompt, single-pick answers only)."
ax.set_xlim(-6, 108)
ax.set_ylim(-8, 108)
ax.set_xlabel("Share of picks on the HOME team (%), test seasons")
ax.set_ylabel("Share of picks on the FAVORITE (%), test seasons")
ax.set_title("Figure 3. Where each model's picks land. Squares mark the four one-rule strategies.\n" + note,
             loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig3_shortcut_map.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure 4: metamorphic consistency ----------
variants = [("renamed", "Teams renamed (X/Y)"), ("names_swapped", "Labels swapped (B/A)"),
            ("home_first", "Stat blocks reordered"), ("real_names", "Real team names"),
            ("real_names_season", "Real names + season")]
cons = {"Untrained": json.load(open(W / "consistency_before.json")),
        "GRPO win reward": json.load(open(W / "consistency_after.json")),
        "GRPO Brier reward": json.load(open(B / "consistency_after.json"))}
fig, ax = plt.subplots(figsize=(9.5, 3.8))
y = np.arange(len(variants))[::-1]
h = 0.25
for k, m in enumerate(cons):
    vals = [100 * cons[m][v] for v, _ in variants]
    yy = y + (1 - k) * (h + 0.02)
    ax.barh(yy, vals, height=h, color=COL[m], label=m)
    for a, v in zip(yy, vals):
        ax.text(v + 1, a, f"{v:.0f}%", va="center", fontsize=8, color=INK)
ax.axvline(100, color=GREY, lw=1, ls="--")
ax.set_yticks(y)
ax.set_yticklabels([lab for _, lab in variants], color=INK)
ax.set_xlim(0, 112)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Games where the pick is unchanged from the base prompt (%)   -   100% = fully consistent")
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3)
n = cons["GRPO win reward"]["n_compared"]
fig.suptitle(f"Figure 4. Metamorphic tests on {n} test games: same game, reworded prompt",
             x=0.01, y=0.98, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig4_consistency.png", bbox_inches="tight")
plt.close(fig)

# ---------- Figure 5: stated confidence vs actual win rate ----------
fig, ax = plt.subplots(figsize=(8.6, 3.0))
rows = ["Logistic regression", "Untrained", "GRPO win reward", "GRPO Brier reward"]
for i, m in enumerate(rows):
    r = S.loc[(m, "test")]
    c = COL.get(m, GREY)
    ax.plot([r.win_rate, 100 * r.mean_conf], [i, i], color=c, lw=3, alpha=0.35, solid_capstyle="round")
    ax.scatter(r.win_rate, i, s=90, color=c, edgecolor="white", lw=1.5, zorder=3)
    ax.scatter(100 * r.mean_conf, i, s=90, color="white", edgecolor=c, lw=2, zorder=3)
    ax.text(92, i, f"Brier {r.brier:.3f}   ECE {r.ece:.3f}", va="center", fontsize=9, color=INK)
ax.scatter([], [], s=70, color=SUB, label="Actual win rate")
ax.scatter([], [], s=70, color="white", edgecolor=SUB, lw=2, label="Mean stated confidence")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(rows, color=INK)
ax.set_xlim(40, 118)
ax.set_ylim(-0.6, len(rows) - 0.3)
ax.set_xticks([40, 50, 60, 70, 80, 90])
ax.set_xlabel("Percent, test seasons 2023-2025")
ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.4, 1.2), ncol=2)
fig.suptitle("Figure 5. Stated confidence against actual win rate (gap = overconfidence)",
             x=0.01, y=0.99, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig5_confidence.png", bbox_inches="tight")
plt.close(fig)

print(f"wrote 5 figures to {OUT}/")
