"""Build one English Word report per routing algorithm from the final full-MMMU experiment outputs.

Inputs (all computed offline from result_all.csv):
    bandit/output/final/online/summary.json              python -m bandit.online_all
    bandit/output/final/directions/direction{1,2,3}.json python -m bandit.direction_trials N --output-dir ...

    python -m bandit.final_reports                        # charts + specs -> bandit/output/final/
    node bandit/render_docx.js bandit/output/final/specs final
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path("bandit/output/final")
MODELS = ("Haiku", "Luna", "Gemini", "Sonnet")  # ascending price
COLORS = {"Haiku": "#257de0", "Luna": "#f47230", "Gemini": "#00b894", "Sonnet": "#f2a600"}
HIGHLIGHT, OTHER, INK, MUTED, LINE = "#257de0", "#c3ccd3", "#1f2328", "#5f6b76", "#d0d5dd"
SECOND = "#f47230"
WIDTH = 6.4
DIRECTION_GOALS = (0.85, 0.88, 0.90)

plt.rcParams.update({
    "font.family": "Calibri", "font.size": 8, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 8.5, "axes.titlecolor": INK,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": True, "grid.color": "#eceff2",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 7.5, "savefig.dpi": 220, "figure.dpi": 110,
})


# ------------------------------------------------------------------ formatting

def pct(x, d=2):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def usd(x):
    return "n/a" if x is None else f"${x:.2f}"


def tl(t):
    return f"{100 * t:g}%"


def pp(x, d=2):
    return f"{100 * x:+.{d}f} pp"


def count(x):
    return f"{x:,.0f}"


# ------------------------------------------------------------------ data access

class Online:
    def __init__(self, s):
        self.s = s
        self.idx = {(a["policy"], a["target"]): a for a in s["aggregates"]}
        self.n = s["questions"]
        self.fixed = s["fixed"]

    def a(self, pid, t):
        return self.idx[pid, t]

    def oracle(self, scope, t):
        return self.s["oracle"][f"{scope}:{t}"]

    def passes(self, pid, t):
        a = self.a(pid, t)
        return f"{a['passes']}/{a['orders']}"


class Offline:
    def __init__(self, s):
        self.s = s
        self.rows = {(r["method"], r["goal"]): r for r in s["rows"]}

    def r(self, method, goal=None, subset="all"):
        return self.rows[method, goal][subset]


def save(fig, name):
    path = ROOT / "charts" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def image(path, caption, height, width=WIDTH):
    return {"t": "image", "path": path, "w_in": width, "h_in": height, "caption": caption}


# ------------------------------------------------------------------ charts

def model_legend(fig, y=1.02):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS]
    fig.legend(handles, MODELS, loc="lower center", ncol=4, bbox_to_anchor=(0.5, y), handlelength=1.2,
               columnspacing=1.4)


def mix_panels(on, pid, name):
    """Share of questions sent to each model, per 250-question window, one panel per target."""
    marks = np.array(on.s["checkpoints"])
    targets = on.s["targets"]
    fig, axes = plt.subplots(1, len(targets), figsize=(WIDTH, 1.75), sharey=True)
    for ax, t in zip(axes, targets):
        shares = np.array(on.a(pid, t)["window_shares"]) * 100  # windows x models (data order)
        order = on.s["models"]
        stack = [shares[:, order.index(m)] for m in MODELS]
        ax.stackplot(marks, stack, colors=[COLORS[m] for m in MODELS], edgecolor="white", linewidth=0.4)
        ax.set_title(f"Target {tl(t)}")
        ax.set_xlim(marks[0], marks[-1])
        ax.set_ylim(0, 100)
        ax.set_xticks([2000, 6000, 10000], ["2k", "6k", "10k"])
        ax.grid(False)
    axes[0].set_ylabel("Share of questions (%)")
    model_legend(fig)
    fig.tight_layout(w_pad=0.6, rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.0, "Questions answered so far", ha="center", fontsize=7.5, color=MUTED)
    return save(fig, name)


def accuracy_panels(on, pids, name):
    """Running accuracy (mean over orders) against the target, one panel per target."""
    marks = np.array(on.s["checkpoints"])
    targets = on.s["targets"]
    colors = (HIGHLIGHT, SECOND)
    fig, axes = plt.subplots(1, len(targets), figsize=(WIDTH, 1.8))
    for ax, t in zip(axes, targets):
        for (pid, label), color in zip(pids, colors):
            a = on.a(pid, t)
            mean = np.array(a["curves"]["accuracy"]) * 100
            sd = np.array(a["curves"]["accuracy_sd"]) * 100
            ax.fill_between(marks, mean - sd, mean + sd, color=color, alpha=0.15, linewidth=0)
            ax.plot(marks, mean, color=color, linewidth=1.4, label=label)
        ax.axhline(100 * t, color=INK, linewidth=0.8)
        ax.text(marks[-1], 100 * t, " target", va="center", ha="left", fontsize=6.5, color=INK)
        low = 100 * min(t - 0.02, 0.83 if t > 0.88 else t - 0.02)
        ax.set_ylim(low, 100 * t + 1.5)
        ax.set_xlim(marks[0], marks[-1])
        ax.set_xticks([2000, 6000, 10000], ["2k", "6k", "10k"])
        ax.set_title(f"Target {tl(t)}")
    axes[0].set_ylabel("Running accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(pids), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=1.2, rect=(0, 0.07, 1, 1))
    fig.text(0.5, 0.0, "Questions answered so far", ha="center", fontsize=7.5, color=MUTED)
    return save(fig, name)


COMPARE = (
    ("ft_ucb", "Original FT-UCB"), ("ft_tight", "Tight FT-UCB"), ("ft_kl", "FT KL-UCB"), ("ft_lcb", "FT LCB"),
    ("kl_per_subject", "Per-subject KL-UCB"), ("pd_ucb_k50", "Domain PD-UCB"),
    ("pd_ucb_k50_margin", "Domain PD-UCB + margin"), ("pd_ts_k50", "Domain PD-TS"),
    ("pd_ts_k50_margin", "Domain PD-TS + margin"), ("prior_subject_kinf", "Subject-prior PD-TS"),
    ("prior_subject_kinf_margin", "Subject-prior PD-TS + margin"),
)


def cost_bars(on, highlight, name, targets=(0.825, 0.85)):
    """Mean cost of every online policy at two targets; the report's policy is highlighted."""
    fig, axes = plt.subplots(1, len(targets), figsize=(WIDTH, 2.9), sharey=True)
    positions = np.arange(len(COMPARE))[::-1]
    for ax, t in zip(axes, targets):
        for y, (pid, label) in zip(positions, COMPARE):
            a = on.a(pid, t)
            ax.barh(y, a["cost"], height=0.62, color=HIGHLIGHT if pid in highlight else OTHER)
            ax.text(a["cost"] + 0.05, y, f"{pct(a['accuracy'])} · {a['passes']}/{a['orders']}", va="center",
                    fontsize=6.3, color=INK, zorder=4, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3})
        lp = on.oracle("subject", t)["cost"]
        ax.axvline(lp, color=INK, linewidth=0.8)
        ax.text(lp, positions[0] + 0.9, f"hindsight optimum {usd(lp)}", fontsize=6.3, color=INK, ha="left")
        ax.set_xlim(0, 3.6)
        ax.set_ylim(-0.6, len(COMPARE) + 0.4)
        ax.set_title(f"Target {tl(t)}", pad=10)
        ax.set_xlabel("USD per 1,000 questions")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, [label for _, label in COMPARE])
    fig.tight_layout(w_pad=1.5)
    return save(fig, name)


def cost_accuracy_map(points, highlight_group, name, title_x="USD per 1,000 questions", height=2.7,
                      xlim=None, ylim=None):
    """Every method as one dot; single models labelled; the report's methods highlighted."""
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    for label, cost, acc, group, show in points:
        if group == "model":
            ax.scatter(cost, 100 * acc, s=34, color=INK, zorder=3)
            ax.annotate(label, (cost, 100 * acc), xytext=(5, -3), textcoords="offset points", fontsize=7, color=INK)
        elif group == highlight_group:
            ax.scatter(cost, 100 * acc, s=40, color=HIGHLIGHT, edgecolor="white", linewidth=1.2, zorder=4)
            if show:
                ax.annotate(label, (cost, 100 * acc), xytext=(5, 4), textcoords="offset points", fontsize=7,
                            color=INK, zorder=5)
        else:
            ax.scatter(cost, 100 * acc, s=22, color=OTHER, zorder=2)
    ax.set_xlabel(title_x)
    ax.set_ylabel("Accuracy (%)")
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    fig.tight_layout()
    return save(fig, name)


# ------------------------------------------------------------------ shared text

def bound_answers(kind, mu, t, horizon, c=0.0):
    """Approximate number of answers from one model before its bound crosses the target at t = horizon."""
    log_t = math.log(horizon)
    if kind in ("ucb_original", "ucb_tight"):
        coef = 2.0 if kind == "ucb_original" else 0.5
        return coef * log_t / (t - mu) ** 2 if mu < t else None
    if kind == "kl":
        if mu >= t:
            return None
        kl = mu * math.log(mu / t) + (1 - mu) * math.log((1 - mu) / (1 - t))
        return (log_t + c * math.log(log_t)) / kl
    if kind == "lcb":
        return 2.0 * log_t / (mu - t) ** 2 if mu > t else None
    raise ValueError(kind)


def model_table(fixed):
    return {"t": "table", "header": ["Model", "Accuracy (all 11,550 questions)", "USD per 1,000 questions"],
            "rows": [[m, pct(fixed[m]["accuracy"]), usd(fixed[m]["cost"])] for m in MODELS],
            "widths": [1.2, 2, 2]}


def online_setup(on, extra=None):
    s = on.s
    blocks = [
        {"t": "h1", "text": "Data and test protocol"},
        {"t": "p", "text": (
            f"**Data.** {count(s['questions'])} MMMU test questions ({count(s['multiple_choice'])} multiple-choice, "
            f"{count(s['open'])} open-ended) from {s['subjects']} subjects. result_all.csv holds one saved answer per "
            f"question from each of four models ({count(s['saved_answers'])} answers), graded against the reference "
            f"answer with option-aware grading. No model was called during the experiment ({s['network_attempts']} "
            "network connections).")},
        {"t": "p", "text": (
            "**Protocol.** Questions arrive one at a time. For each question the policy picks one model, pays that "
            "model's price (its mean recorded charge) and then learns only whether that model was right (bandit "
            f"feedback). Every policy replays the same {s['orders']} random question orders (seeds {s['seeds'][0]}–"
            f"{s['seeds'][-1]}), each a full pass over all {count(s['questions'])} questions, at four accuracy targets. "
            "An order **passes** when its final accuracy is at least the target.")},
        model_table(on.fixed),
        {"t": "p", "text": (
            f"**What the targets mean.** At 80% Haiku alone already suffices ({pct(on.fixed['Haiku']['accuracy'])}), so "
            "the best answer is to always use Haiku. At 82.5% and 85% no cheap model is accurate enough and a policy "
            "must mix in Gemini or Sonnet. The cheapest mix chosen in hindsight with full knowledge of all answers "
            f"(a linear program over per-subject model mixes) costs {usd(on.oracle('subject', 0.825)['cost'])} at "
            f"82.5% and {usd(on.oracle('subject', 0.85)['cost'])} at 85% per 1,000 questions. 89% is unreachable: "
            f"even the best model in every subject gives only {pct(on.oracle('subject', 0.89)['accuracy'])}.")},
    ]
    if extra:
        blocks.append(extra)
    return blocks


def mix_cells(a):
    return [pct(a["shares"][m], 0) for m in MODELS]


def online_results_table(on, pid, regret=False, note=None):
    header = ["Target", "Accuracy (mean ± SD)", "USD / 1k", "Orders passing", *MODELS]
    widths = [0.8, 1.55, 0.85, 1.0, 0.7, 0.7, 0.75, 0.75]
    rows = []
    for t in on.s["targets"]:
        a = on.a(pid, t)
        rows.append([tl(t), f"{pct(a['accuracy'])} ± {100 * a['accuracy_sd']:.2f}", usd(a["cost"]),
                     on.passes(pid, t), *mix_cells(a)])
    table = {"t": "table", "header": header, "rows": rows, "widths": widths,
             "note": note or "Model columns: share of questions sent to each model, averaged over the 30 orders."}
    if regret:
        table["header"] = header[:4] + ["Quality regret", "Fallback rounds"]
        table["widths"] = [0.8, 1.55, 0.85, 1.0, 1.1, 1.1]
        table["rows"] = [r[:4] + [count(on.a(pid, t)["quality_regret"]), count(on.a(pid, t)["fallbacks"])]
                         for r, t in zip(rows, on.s["targets"])]
    return table


def regret_note():
    return ("Quality regret (the paper's definition, empirical version): the sum over all questions of max(0, target "
            "− accuracy of the chosen model), i.e. expected correct answers short of the target. Fallback rounds: "
            "questions where no model qualified and the policy chose at random.")


def reproduce(command):
    return {"t": "note", "text": f"Reproduce: {command}, then python -m bandit.final_reports and node "
            "bandit/render_docx.js bandit/output/final/specs final."}


def spec(file, title, subtitle, blocks, header=None):
    return {"file": file, "title": title, "subtitle": subtitle, "header": header or title, "blocks": blocks}


ONLINE_SUB = "Online bandit routing on the full MMMU test set · 11,550 questions · 4 models · offline replay of result_all.csv"


# ------------------------------------------------------------------ FT family (reports 1-5)

def ft_bound_table(on, kind, c=0.0, label="Answers needed"):
    rows = []
    n = on.n
    for m in MODELS:
        mu = on.fixed[m]["accuracy"]
        cells = []
        for t in on.s["targets"]:
            need = bound_answers(kind, mu, t, n, c)
            if need is None:
                cells.append("never" if kind == "lcb" else "–")
            else:
                cells.append(count(need) + (" (> run)" if need > n else ""))
        rows.append([f"{m} ({pct(mu)})", *cells])
    return {"t": "table", "header": [label, *(f"Target {tl(t)}" for t in on.s["targets"])], "rows": rows,
            "widths": [1.6, 1, 1, 1, 1]}


def report_ft_ucb(on):
    pid = "ft_ucb"
    a80, a825, a85, a89 = (on.a(pid, t) for t in on.s["targets"])
    need85 = bound_answers("ucb_original", on.fixed["Haiku"]["accuracy"], 0.85, on.n)
    need825 = bound_answers("ucb_original", on.fixed["Haiku"]["accuracy"], 0.825, on.n)
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            f"Original FT-UCB is only right when the cheapest model already meets the target. At 80% it sends "
            f"{pct(a80['shares']['Haiku'], 0)} of questions to Haiku and meets the target in all 30 orders for "
            f"{usd(a80['cost'])} per 1,000 questions. At 82.5% and 85% it never leaves Haiku: its confidence bound is "
            f"so wide that Haiku still looks good enough after all {count(on.n)} questions. Accuracy stays at "
            f"{pct(a85['accuracy'])} and **0 of 30 orders** meet either target.")},
        {"t": "kpis", "items": [
            {"value": pct(a85["accuracy"]), "label": "Accuracy at the 85% target"},
            {"value": f"{a85['passes']}/30", "label": "Orders meeting 85%"},
            {"value": pct(a85["shares"]["Haiku"], 0), "label": "Questions sent to Haiku at 85%"},
            {"value": count(need85), "label": "Haiku answers needed to rule it out at 85%"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "FT-UCB is Algorithm 6 (Appendix H) of Juneja et al., ICLR 2025. Models are sorted by fixed cost. Each "
            "model is tried once; afterwards, for every question, the policy keeps the models whose optimistic "
            "accuracy estimate reaches the target and sends the question to the cheapest of them:")},
        {"t": "formula", "text": "UCBₘ(t) = meanₘ + √(2 ln t / nₘ),    choose the cheapest m with UCBₘ(t) ≥ target"},
        {"t": "bullets", "items": [
            "meanₘ is the model's observed accuracy so far and nₘ the number of times it was chosen.",
            "If no model qualifies, the policy picks a model uniformly at random (fallback).",
            "Only the chosen model's correctness is observed, so a model is learned about only while it is used.",
        ]},
        *online_setup(on),
        {"t": "h1", "text": "Results"},
        online_results_table(on, pid),
        image(mix_panels(on, pid, "01_mix"), "Figure 1. Share of each 250-question window sent to each model, "
              "averaged over 30 orders. At 80%, 82.5% and 85% the policy stays on Haiku for the whole run.", 1.95),
        {"t": "h2", "text": "Why it never leaves Haiku"},
        {"t": "p", "text": (
            "A model is ruled out only when its upper bound falls below the target, which needs roughly "
            "n ≥ 2 ln t / (target − mean)² answers from it. Haiku is close to the middle targets, so the number "
            f"of Haiku answers needed exceeds the run: about {count(need85)} at 85% and {count(need825)} at 82.5%, "
            f"against {count(on.n)} questions in total.")},
        ft_bound_table(on, "ucb_original", label="Answers needed to rule out"),
        {"t": "note", "text": "Approximation at t = 11,550 using each model's full-data accuracy. '–' means the model "
                              "meets the target and is never ruled out."},
        regret_table_block(on, pid),
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid}, "01_compare"), "Figure 2. Mean cost of all online policies at the two "
              "informative targets. Labels: mean accuracy · orders meeting the target. Vertical line: cheapest "
              "per-subject model mix chosen in hindsight.", 3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Right only in the easy case.** At 80% Haiku is the cheapest model that meets the target, and FT-UCB "
            f"finds it immediately ({usd(a80['cost'])} per 1,000 questions, 30/30 orders).",
            f"**Stuck below 82.5% and 85%.** The wide bound keeps Haiku eligible: accuracy {pct(a825['accuracy'])} and "
            f"{pct(a85['accuracy'])}, quality regret of {count(a825['quality_regret'])} and "
            f"{count(a85['quality_regret'])} expected correct answers short of the targets.",
            f"**Moves only when the gap is large.** At the unreachable 89% target Haiku and Luna are ruled out after "
            f"a few thousand answers; the policy ends on Gemini ({pct(a89['shares']['Gemini'], 0)} of questions) "
            f"with {pct(a89['accuracy'])} at {usd(a89['cost'])}.",
            f"**Other policies do better at 85%.** FT KL-UCB meets 85% in "
            f"{on.passes('ft_kl', 0.85)} orders for {usd(on.a('ft_kl', 0.85)['cost'])}; the subject-prior primal-dual "
            f"policy with a margin meets it in {on.passes('prior_subject_kinf_margin', 0.85)} for "
            f"{usd(on.a('prior_subject_kinf_margin', 0.85)['cost'])}.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The paper's guarantee is asymptotic. 11,550 questions is far shorter than the exploration needed when a "
            "cheap model sits 1–4 points below the target.",
            "Prices are fixed at each model's mean recorded charge. The spread across orders reflects question order "
            "only: one dataset and one price list.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("01_Original_FT-UCB.docx", "Original FT-UCB", ONLINE_SUB, blocks)


def regret_table_block(on, pid):
    return {"t": "table", "header": ["Target", "Quality regret (answers)", "Cost regret (USD)", "Fallback rounds"],
            "rows": [[tl(t), count(on.a(pid, t)["quality_regret"]),
                      f"{on.a(pid, t)['cost_regret'] / 1000:.4f}" if on.s["reference_model"][str(t)] else "n/a",
                      count(on.a(pid, t)["fallbacks"])] for t in on.s["targets"]],
            "widths": [1, 1.6, 1.4, 1.3], "note": regret_note() + " Cost regret: total extra price paid over the "
            "cheapest single model that meets the target (none exists at 89%)."}


def report_tight(on):
    pid = "ft_tight"
    a825, a85, a89 = (on.a(pid, t) for t in (0.825, 0.85, 0.89))
    o85 = on.a("ft_ucb", 0.85)
    need85 = bound_answers("ucb_tight", on.fixed["Haiku"]["accuracy"], 0.85, on.n)
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "Shrinking the confidence radius from √(2 ln t / n) to √(0.5 ln t / n) makes FT-UCB leave Haiku four "
            f"times sooner. At 85% it now reaches **{pct(a85['accuracy'])}** on average and meets the target in "
            f"**{a85['passes']} of 30 orders** for {usd(a85['cost'])} per 1,000 questions; the original reached "
            f"{pct(o85['accuracy'])} and never met it. At 82.5% Haiku is still too close to the target to be ruled "
            "out (0/30).")},
        {"t": "kpis", "items": [
            {"value": pct(a85["accuracy"]), "label": "Accuracy at the 85% target"},
            {"value": f"{a85['passes']}/30", "label": "Orders meeting 85%"},
            {"value": usd(a85["cost"]), "label": "USD per 1,000 questions at 85%"},
            {"value": count(need85), "label": "Haiku answers needed to rule it out at 85%"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "Tight FT-UCB keeps every rule of the original FT-UCB (cost ordering, one initial try per model, cheapest "
            "model whose bound reaches the target, random fallback) and changes only the width of the bound:")},
        {"t": "formula", "text": "UCBₘ(t) = meanₘ + √(0.5 ln t / nₘ)"},
        {"t": "p", "text": (
            "The radius is half the original, so a model whose accuracy is below the target is ruled out after "
            "about a quarter as many answers: n ≥ 0.5 ln t / (target − mean)². The price is a weaker "
            "theoretical guarantee: the bound no longer covers the true accuracy with the probability the paper's "
            "proof needs.")},
        *online_setup(on),
        {"t": "h1", "text": "Results"},
        online_results_table(on, pid),
        image(mix_panels(on, pid, "02_mix"), "Figure 1. Share of each 250-question window sent to each model, "
              "averaged over 30 orders. At 85% the policy moves from Haiku to Luna after roughly "
              f"{count(need85)} questions, then to Gemini once Luna is ruled out too.", 1.95),
        {"t": "h2", "text": "Answers needed before a model is ruled out"},
        ft_bound_table(on, "ucb_tight", label="Answers needed to rule out"),
        {"t": "note", "text": "Approximation at t = 11,550 using full-data accuracies. At 82.5% Haiku needs more answers "
                              "than the run has; at 85% it is ruled out within the run."},
        regret_table_block(on, pid),
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid}, "02_compare"), "Figure 2. Mean cost of all online policies. Labels: mean "
              "accuracy · orders meeting the target. Vertical line: cheapest per-subject mix chosen in hindsight.",
              3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**A large gain at 85%.** From {pct(o85['accuracy'])} (0/30) to {pct(a85['accuracy'])} "
            f"({a85['passes']}/30) at {usd(a85['cost'])} per 1,000 questions.",
            f"**Not reliable.** The final accuracy varies by ±{100 * a85['accuracy_sd']:.2f} points across orders, "
            f"from {pct(a85['accuracy_min'])} to {pct(a85['accuracy_max'])}, so {30 - a85['passes']} orders still "
            "miss 85%. The policy switches whole models: the outcome depends on when Haiku is ruled out.",
            f"**Still stuck at 82.5%.** Haiku is only {100 * (0.825 - on.fixed['Haiku']['accuracy']):.1f} points below "
            f"the target, so the policy stays on Haiku ({pct(a825['accuracy'])}, 0/30).",
            f"**89% is unreachable** for every policy; Tight FT-UCB ends at {pct(a89['accuracy'])} with "
            f"{pct(a89['shares']['Gemini'], 0)} of questions on Gemini.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The 0.5 coefficient is a heuristic; the original FT-UCB guarantee does not carry over.",
            "Results come from one dataset and one price list; the spread reflects question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("02_Tight_FT-UCB.docx", "Tight FT-UCB", ONLINE_SUB, blocks)


def report_kl(on):
    pid, c3 = "ft_kl", "ft_kl_c3"
    a825, a85, a89 = (on.a(pid, t) for t in (0.825, 0.85, 0.89))
    b85 = on.a(c3, 0.85)
    need85 = bound_answers("kl", on.fixed["Haiku"]["accuracy"], 0.85, on.n)
    need85c3 = bound_answers("kl", on.fixed["Haiku"]["accuracy"], 0.85, on.n, 3.0)
    gem = on.fixed["Gemini"]
    rows = []
    for t in on.s["targets"]:
        x, y = on.a(pid, t), on.a(c3, t)
        rows.append([tl(t), f"{pct(x['accuracy'])} · {usd(x['cost'])} · {on.passes(pid, t)}",
                     f"{pct(y['accuracy'])} · {usd(y['cost'])} · {on.passes(c3, t)}"])
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "Replacing the Hoeffding bound with the Bernoulli KL bound makes FT-UCB the most reliable "
            f"fixed-threshold policy at 85%: **{a85['passes']} of 30 orders** meet the target, with "
            f"{pct(a85['accuracy'])} accuracy for {usd(a85['cost'])} per 1,000 questions, "
            f"{1 - a85['cost'] / gem['cost']:.0%} less than Gemini alone. It overshoots the target, though, because "
            "it moves almost everything to Gemini. At 82.5% Haiku is still too close to be ruled out (1/30).")},
        {"t": "kpis", "items": [
            {"value": pct(a85["accuracy"]), "label": "Accuracy at the 85% target"},
            {"value": f"{a85['passes']}/30", "label": "Orders meeting 85%"},
            {"value": usd(a85["cost"]), "label": "USD per 1,000 questions at 85%"},
            {"value": pct(a85["shares"]["Gemini"], 0), "label": "Questions sent to Gemini at 85%"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "FT KL-UCB keeps the FT-UCB decision rule (cheapest model whose optimistic accuracy reaches the target, "
            "random fallback) and replaces the bound. For each model it takes the largest accuracy q that is still "
            "statistically compatible with the observed mean:")},
        {"t": "formula", "text": "UCBₘ(t) = max { q ≥ meanₘ :  nₘ · KL(meanₘ ‖ q) ≤ ln t + c · ln ln t }"},
        {"t": "bullets", "items": [
            "KL(p ‖ q) is the Kullback–Leibler divergence between two Bernoulli distributions. It is tighter than "
            "the Hoeffding radius when accuracies are far from 50%, as here (80–89%).",
            "**c** scales an extra ln ln t term in the exploration budget. c = 3 is the value the original KL-UCB "
            "proof needs; c = 0 is the practical choice. The main runs use c = 0; c = 3 is a sensitivity check.",
            "A model is ruled out after about n ≥ (ln t + c ln ln t) / KL(mean ‖ target) answers: "
            f"{count(need85)} Haiku answers at 85% with c = 0 and {count(need85c3)} with c = 3.",
        ]},
        *online_setup(on),
        {"t": "h1", "text": "Results (c = 0)"},
        online_results_table(on, pid),
        image(mix_panels(on, pid, "03_mix"), "Figure 1. Share of each 250-question window sent to each model "
              f"(c = 0), averaged over 30 orders. At 85% Haiku is ruled out after roughly {count(need85)} questions, "
              "then Luna, and Gemini takes over.", 1.95),
        {"t": "h2", "text": "Sensitivity to c"},
        {"t": "table", "header": ["Target", "c = 0: accuracy · USD/1k · pass", "c = 3: accuracy · USD/1k · pass"],
         "rows": rows, "widths": [0.8, 2.2, 2.2], "highlight": [2]},
        {"t": "p", "text": (
            f"c = 3 nearly doubles the exploration budget at this horizon, so Haiku stays eligible longer. At 85% "
            f"this lowers cost to {usd(b85['cost'])} but also accuracy to {pct(b85['accuracy'])}, and only "
            f"{b85['passes']} of 30 orders pass.")},
        {"t": "h2", "text": "Answers needed before a model is ruled out (c = 0)"},
        ft_bound_table(on, "kl", 0.0, label="Answers needed to rule out"),
        regret_table_block(on, pid),
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid}, "03_compare"), "Figure 2. Mean cost of all online policies. Labels: mean "
              "accuracy · orders meeting the target. Vertical line: cheapest per-subject mix chosen in hindsight.",
              3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Best fixed-threshold policy at 85%.** {a85['passes']}/30 orders, against "
            f"{on.passes('ft_tight', 0.85)} for Tight FT-UCB and {on.passes('ft_ucb', 0.85)} for the original.",
            f"**It overshoots.** Mean accuracy {pct(a85['accuracy'])} is {100 * (a85['accuracy'] - 0.85):.2f} points "
            f"above the target, and the cost ({usd(a85['cost'])}) is "
            f"{a85['cost'] / on.oracle('subject', 0.85)['cost']:.1f}× the hindsight per-subject optimum "
            f"({usd(on.oracle('subject', 0.85)['cost'])}). A fixed-threshold policy can only switch whole models, "
            "so once Haiku is ruled out nearly every question goes to Gemini.",
            f"**Still stuck at 82.5%.** {pct(a825['accuracy'])}, {on.passes(pid, 0.825)} orders: Haiku is "
            f"{100 * (0.825 - on.fixed['Haiku']['accuracy']):.1f} points below the target and needs about "
            f"{count(bound_answers('kl', on.fixed['Haiku']['accuracy'], 0.825, on.n))} answers to be ruled out.",
            f"**Closest fixed-threshold policy at 89%**: {pct(a89['accuracy'])}, as it ends almost entirely on Gemini "
            f"({pct(gem['accuracy'])} alone).",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The cost-constrained KL rule is not covered by the original KL-UCB regret proof; this is an empirical test.",
            "One dataset, one price list; the spread reflects question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("03_FT_KL-UCB.docx", "FT KL-UCB", ONLINE_SUB, blocks)


def report_lcb(on):
    pid = "ft_lcb"
    a80, a825, a85 = (on.a(pid, t) for t in (0.80, 0.825, 0.85))
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "Using a lower confidence bound makes the policy demand proof that a model meets the target before using "
            "it. With accuracies this close to the targets that proof almost never arrives: at 82.5% and above "
            f"**{a825['fallbacks'] / on.n:.0%} of questions** fall back to a uniformly random model. The result is a "
            f"random 25/25/25/25 mix ({pct(a825['accuracy'])} at {usd(a825['cost'])}), which passes 82.5% by "
            f"accident and fails 85%. At 80% it pays {a80['cost'] / on.fixed['Haiku']['cost']:.1f}× the cost of "
            "Haiku alone.")},
        {"t": "kpis", "items": [
            {"value": f"{a825['fallbacks'] / on.n:.0%}", "label": "Random-fallback questions at 82.5–89%"},
            {"value": pct(a85["accuracy"]), "label": "Accuracy at the 85% target"},
            {"value": usd(a80["cost"]), "label": "USD per 1,000 questions at 80% (Haiku: "
                                                 f"{usd(on.fixed['Haiku']['cost'])})"},
            {"value": f"{a85['passes']}/30", "label": "Orders meeting 85%"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": "FT LCB keeps every rule of FT-UCB and flips the sign of the confidence radius:"},
        {"t": "formula", "text": "LCBₘ(t) = meanₘ − √(2 ln t / nₘ),    choose the cheapest m with LCBₘ(t) ≥ target"},
        {"t": "p", "text": (
            "A model qualifies only once its pessimistic estimate reaches the target, i.e. after about "
            "n ≥ 2 ln t / (mean − target)² answers. When no model qualifies, the policy chooses uniformly at "
            "random, exactly as FT-UCB does. The variant was tested because a pessimistic bound should never keep "
            "a model that is too weak.")},
        *online_setup(on),
        {"t": "h1", "text": "Results"},
        online_results_table(on, pid, regret=True, note=regret_note()),
        image(mix_panels(on, pid, "04_mix"), "Figure 1. Share of each 250-question window sent to each model, "
              "averaged over 30 orders. At 80% the mix stays uniform until Gemini is certified late in the run; at "
              "higher targets no model is ever certified and the mix stays uniform throughout.", 1.95),
        {"t": "h2", "text": "Answers needed before a model is certified"},
        ft_bound_table(on, "lcb", label="Answers needed to certify"),
        {"t": "note", "text": "Approximation at t = 11,550. 'never': the model's accuracy is below the target. Haiku "
                              "would need far more answers than the run has even at 80%."},
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid}, "04_compare"), "Figure 2. Mean cost of all online policies. Labels: mean "
              "accuracy · orders meeting the target. Vertical line: cheapest per-subject mix chosen in hindsight.",
              3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            "**Too conservative to learn.** Haiku is only 1.1 points above 80%, so certifying it would take "
            f"about {count(bound_answers('lcb', on.fixed['Haiku']['accuracy'], 0.80, on.n))} answers. Only Gemini "
            "and Sonnet, which are far above 80%, get certified within the run.",
            f"**Expensive at 80%.** {pct(a80['accuracy'])} at {usd(a80['cost'])}: the target is met, but at "
            f"{a80['cost'] / on.fixed['Haiku']['cost']:.1f}× the price of the right answer (Haiku alone).",
            f"**Random at higher targets.** No model can be shown to reach 82.5% or more, so "
            f"{count(a825['fallbacks'])} of {count(on.n)} questions are routed at random. The random mix happens to "
            f"score {pct(a825['accuracy'])}, which passes 82.5% but not 85%.",
            "**Not recommended.** Every other online policy is cheaper at 80% and the primal-dual policies are "
            "cheaper at 82.5% and 85%.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "LCB is a diagnostic variant, not a policy from the paper. Its 82.5% passes come from the random fallback, "
            "not from learning.",
            "One dataset, one price list; the spread reflects question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("04_FT_LCB.docx", "FT LCB (lower confidence bound)", ONLINE_SUB, blocks)


def report_per_subject(on):
    pid = "kl_per_subject"
    a80, a825, a85, a89 = (on.a(pid, t) for t in on.s["targets"])
    sizes = [r["questions"] for r in on.s["subject_accuracy"]]
    reach = {t: sum(max(r["accuracy"].values()) >= t for r in on.s["subject_accuracy"]) for t in on.s["targets"]}
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "Running a separate KL-UCB in each of the 30 subjects splits the data into short streams of "
            f"{min(sizes)}–{max(sizes)} questions and asks every subject to meet the target on its own. That is "
            "both too little data and a harder goal. The policy never meets 82.5% or 85% "
            f"({pct(a825['accuracy'])} and {pct(a85['accuracy'])}, 0/30). It meets 80% at {usd(a80['cost'])}, "
            f"{a80['cost'] / on.fixed['Haiku']['cost'] - 1:.0%} more than Haiku alone.")},
        {"t": "kpis", "items": [
            {"value": pct(a85["accuracy"]), "label": "Accuracy at the 85% target"},
            {"value": f"{a85['passes']}/30", "label": "Orders meeting 85%"},
            {"value": usd(a80["cost"]), "label": "USD per 1,000 questions at 80%"},
            {"value": f"{round(np.mean(sizes))}", "label": "Questions per subject (mean)"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "The policy keeps one independent FT KL-UCB (c = 0) per subject, each with the same target. A question "
            "is routed by the instance of its subject, which learns only from that subject's questions:")},
        {"t": "formula", "text": "for subject d:  choose the cheapest m with UCB_KL(d, m, t_d) ≥ target"},
        {"t": "bullets", "items": [
            "t_d counts the questions seen in subject d, so every subject starts exploring from scratch.",
            "Each subject must reach the target on its own; the overall constraint is only an average over subjects.",
            "When no model qualifies in a subject, that subject's instance picks a model at random.",
        ]},
        {"t": "p", "text": (
            f"It served as the domain baseline for the primal-dual policies (reports 6–8). Subjects where at least "
            f"one model reaches the target: {reach[0.80]} of 30 at 80%, {reach[0.825]} at 82.5%, "
            f"{reach[0.85]} at 85% and {reach[0.89]} at 89%.")},
        *online_setup(on),
        {"t": "h1", "text": "Results"},
        online_results_table(on, pid),
        image(mix_panels(on, pid, "05_mix"), "Figure 1. Share of each 250-question window sent to each model, "
              "averaged over 30 orders. Haiku dominates at every target because each subject sees too few "
              "questions to rule it out.", 1.95),
        regret_table_block(on, pid),
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid}, "05_compare"), "Figure 2. Mean cost of all online policies. Labels: mean "
              "accuracy · orders meeting the target. Vertical line: cheapest per-subject mix chosen in hindsight.",
              3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Too little data per subject.** With about {round(np.mean(sizes))} questions per subject, bounds stay "
            "wide and Haiku is rarely ruled out, which is the global FT-UCB problem made worse.",
            f"**The wrong constraint.** Subjects where no model reaches the target exclude every model and fall "
            f"back to random choice ({count(a85['fallbacks'])} questions at 85%, {count(a89['fallbacks'])} at 89%), "
            "spreading questions over all four models without learning anything.",
            f"**Costly where it passes.** At 80% the per-subject exploration costs {usd(a80['cost'])} against "
            f"{usd(on.a('ft_kl', 0.80)['cost'])} for one global KL-UCB.",
            f"**Subject information pays off only with pooling.** The domain primal-dual policies (reports 6–7) "
            f"also use subjects, but share data across them and price accuracy globally; with a margin they meet "
            f"85% in {on.passes('pd_ts_k50_margin', 0.85)} orders.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "Subject sizes range from a few dozen to several hundred questions; small subjects never leave the "
            "exploration phase.",
            "One dataset, one price list; the spread reflects question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("05_Per-Subject_KL-UCB.docx", "Per-subject KL-UCB", ONLINE_SUB, blocks)


# ------------------------------------------------------------------ primal-dual family (reports 6-8)

def kappa_table(on, ids, labels, margin_id):
    rows, marked = [], []
    for pid, label in zip(ids + [margin_id], labels + ["κ = 50 + margin"]):
        rows.append([label, *(f"{pct(on.a(pid, t)['accuracy'])} · {usd(on.a(pid, t)['cost'])} · "
                              f"{on.passes(pid, t)}" for t in (0.825, 0.85, 0.89))])
    marked = [2, len(rows) - 1]
    return {"t": "table", "header": ["Setting", "Target 82.5%", "Target 85%", "Target 89%"], "rows": rows,
            "widths": [1.2, 1.7, 1.7, 1.7], "highlight": marked,
            "note": "Each cell: mean accuracy · USD per 1,000 questions · orders meeting the target. "
                    "Highlighted: the main setting (κ = 50) without and with the margin."}


def pd_results_table(on, pid, margin_id):
    rows = []
    for label, p in (("plain", pid), ("+ margin", margin_id)):
        for t in on.s["targets"]:
            a = on.a(p, t)
            rows.append([f"{tl(t)} {label}", f"{pct(a['accuracy'])} ± {100 * a['accuracy_sd']:.2f}", usd(a["cost"]),
                         on.passes(p, t), *mix_cells(a)])
    return {"t": "table", "header": ["Target", "Accuracy (mean ± SD)", "USD / 1k", "Orders passing", *MODELS],
            "rows": rows, "widths": [1.15, 1.45, 0.8, 0.95, 0.65, 0.65, 0.7, 0.7], "highlight": [5, 6],
            "note": "'+ margin': the policy aims at target + 0.25 pp internally; it is judged against the real target. "
                    "Model columns: share of questions sent to each model."}


def report_pd(on, kind):
    ucb = kind == "ucb"
    pid = "pd_ucb_k50" if ucb else "pd_ts_k50"
    mid = pid + "_margin"
    other = "pd_ts_k50_margin" if ucb else "pd_ucb_k50_margin"
    name = "Domain primal-dual UCB" if ucb else "Domain primal-dual Thompson sampling"
    short = "Domain PD-UCB" if ucb else "Domain PD-TS"
    p825, p85, m825, m85 = on.a(pid, 0.825), on.a(pid, 0.85), on.a(mid, 0.825), on.a(mid, 0.85)
    lp85, gl85 = on.oracle("subject", 0.85)["cost"], on.oracle("global", 0.85)["cost"]
    gem = on.fixed["Gemini"]
    prefix = "pd_ucb" if ucb else "pd_ts"
    ids = [f"{prefix}_k5", f"{prefix}_k20", f"{prefix}_k50", f"{prefix}_kinf"]
    labels = ["κ = 5", "κ = 20", "κ = 50", "κ = ∞ (no subjects)"]
    number = "06" if ucb else "07"
    accuracy_rule = (
        "an optimistic estimate: posterior mean plus √(β ln t) posterior standard deviations, with β = 0.5"
        if ucb else "a random draw from the posterior (Thompson sampling): first the model's overall accuracy "
        "m ~ Beta(1 + successes, 1 + failures), then its subject accuracy θ ~ Beta(κm + s_d, κ(1 − m) + f_d)")
    formula = ("choose argminₘ  costₘ / max cost − λₜ · UCB(d, m)" if ucb
               else "choose argminₘ  costₘ / max cost − λₜ · θ(d, m),   θ drawn from the posterior")
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            f"{short} mixes cheap and strong models question by question and lands almost exactly on any reachable "
            f"target, but without a margin it settles just below it ({pct(p85['accuracy'])} at 85%, "
            f"{p85['passes']}/30). Aiming 0.25 points higher fixes this: **{m85['passes']} of 30 orders** meet 85% "
            f"at {usd(m85['cost'])} per 1,000 questions, {1 - m85['cost'] / gem['cost']:.0%} less than Gemini alone "
            f"and close to the best single global mix chosen in hindsight ({usd(gl85)}).")},
        {"t": "kpis", "items": [
            {"value": pct(m85["accuracy"]), "label": "Accuracy at 85% (with margin)"},
            {"value": f"{m85['passes']}/30", "label": "Orders meeting 85% (with margin)"},
            {"value": usd(m85["cost"]), "label": "USD per 1,000 questions at 85%"},
            {"value": f"{m825['passes']}/30", "label": f"Orders meeting 82.5% ({usd(m825['cost'])})"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "Instead of searching for one model that meets the target, the policy treats accuracy as something it "
            "can buy. It keeps a price λ for one unit of accuracy and, for each question from subject d, picks the "
            "model with the best trade-off between price and expected correctness:")},
        {"t": "formula", "text": formula},
        {"t": "formula", "text": "λₜ = max(0, Σₛ₌₁ᵗ⁻¹ (target − correctₛ))"},
        {"t": "bullets", "items": [
            "λ rises while running accuracy is below the target and falls when it is above, so strong models are "
            "bought only as needed.",
            "The accuracy of a model in a subject has a Beta prior centred on the model's overall accuracy and worth "
            "κ questions. Subjects with little data follow the overall estimate; κ = ∞ ignores subjects. Main "
            "setting: κ = 50.",
            f"The accuracy used for the choice is {accuracy_rule}.",
            "λ is positive only while accuracy is below the target, so the plain policy hovers just under it. The "
            "'+ margin' runs aim 0.25 points higher internally; the margin was fixed in advance, not tuned.",
        ]},
        *online_setup(on),
        {"t": "h1", "text": "Results (κ = 50)"},
        pd_results_table(on, pid, mid),
        image(accuracy_panels(on, [(pid, short), (mid, f"{short} + margin")], f"{number}_accuracy"),
              "Figure 1. Running accuracy, mean ± SD over 30 orders. The plain policy converges to just below the "
              "target; the margin moves it just above.", 2.0),
        image(mix_panels(on, mid, f"{number}_mix"), "Figure 2. Share of each 250-question window sent to each "
              "model (with margin). At 82.5% and 85% the policy settles into a stable mix of cheap and strong models "
              "within the first few thousand questions.", 1.95),
        {"t": "h2", "text": "Sensitivity to κ (strength of the subject prior)"},
        kappa_table(on, ids, labels, mid),
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid, mid}, f"{number}_compare"), "Figure 3. Mean cost of all online policies. Labels: "
              "mean accuracy · orders meeting the target. Vertical line: cheapest per-subject mix chosen in "
              "hindsight.", 3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Mixing beats switching.** At 85% the margin version pays {usd(m85['cost'])}, against "
            f"{usd(on.a('ft_kl', 0.85)['cost'])} for FT KL-UCB, the only fixed-threshold policy that always meets "
            f"85%. At 82.5% the fixed-threshold policies either stay on Haiku or, like LCB, route at random for "
            f"{usd(on.a('ft_lcb', 0.825)['cost'])}; this policy meets the target in {m825['passes']}/30 orders for "
            f"{usd(m825['cost'])}.",
            f"**It needs the margin.** The plain policy finishes {100 * (0.85 - p85['accuracy']):.2f} points under "
            f"85% and {100 * (0.825 - p825['accuracy']):.2f} under 82.5% on average and meets them in "
            f"{p85['passes']} and {p825['passes']} orders. The 0.25-point margin costs {usd(m85['cost'] - p85['cost'])}"
            f" more per 1,000 questions at 85%.",
            f"**Still above the hindsight optimum.** The best per-subject mix in hindsight costs {usd(lp85)} at 85%; "
            "the policy pays for exploration and for learning subject accuracies online.",
            f"**{'UCB and TS are close.' if ucb else 'Thompson sampling is the steadier of the two.'}** With the "
            f"margin, {'Thompson sampling' if ucb else 'the UCB version'} meets 85% in {on.passes(other, 0.85)} "
            f"orders at {usd(on.a(other, 0.85)['cost'])}.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "89% is unreachable for any policy; the plain and margin runs both miss it.",
            "The margin and κ were fixed before the runs. One dataset, one price list; the spread reflects "
            "question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    file = "06_Domain_Primal-Dual_UCB.docx" if ucb else "07_Domain_Primal-Dual_Thompson_Sampling.docx"
    return spec(file, name, ONLINE_SUB, blocks)


def report_prior(on):
    pid, mid = "prior_subject_kinf", "prior_subject_kinf_margin"
    hid = "prior_handcrafted_kinf_margin"
    p85, m825, m85, m80 = on.a(pid, 0.85), on.a(mid, 0.825), on.a(mid, 0.85), on.a(mid, 0.80)
    gem = on.fixed["Gemini"]
    lp85 = on.oracle("subject", 0.85)["cost"]
    quality = {q["predictor"]: q for q in on.s["predictor_quality"]}
    edges = [r["accuracy"]["Sonnet"] - r["accuracy"]["Gemini"] for r in on.s["subject_accuracy"]]
    sonnet_wins, sonnet_edge = sum(e > 0 for e in edges), max(edges)
    qrows = [[name, *(f"{quality[key]['auc'][m]:.3f}" for m in MODELS), f"{np.mean(list(quality[key]['brier'].values())):.4f}"]
             for key, name in (("pooled", "Overall accuracy only"), ("subject", "Subject (main)"),
                               ("handcrafted", "Handcrafted features"))]
    variants = [("prior_subject_kinf", "Subject prior, κ = ∞"), ("prior_subject_kinf_margin", "Subject prior, κ = ∞ + margin"),
                ("prior_subject_k20", "Subject prior, κ = 20"), ("prior_handcrafted_kinf", "Handcrafted prior, κ = ∞"),
                ("prior_handcrafted_kinf_margin", "Handcrafted prior, κ = ∞ + margin"),
                ("prior_handcrafted_k20", "Handcrafted prior, κ = 20")]
    vrows = [[label, *(f"{pct(on.a(p, t)['accuracy'])} · {usd(on.a(p, t)['cost'])} · {on.passes(p, t)}"
                       for t in (0.825, 0.85, 0.89))] for p, label in variants]
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "Starting each question from a cross-fitted estimate of every model's accuracy in its subject makes "
            "primal-dual routing the cheapest online policy that reliably meets the reachable targets. With a "
            f"0.25-point margin it meets **85% in {m85['passes']} of 30 orders at {usd(m85['cost'])}** per 1,000 "
            f"questions, {1 - m85['cost'] / gem['cost']:.0%} less than Gemini alone, and 82.5% in "
            f"{m825['passes']}/30 at {usd(m825['cost'])}. Unlike the other online policies it starts with "
            "labelled data from the other folds.")},
        {"t": "kpis", "items": [
            {"value": usd(m85["cost"]), "label": "USD per 1,000 questions at 85% (with margin)"},
            {"value": f"{m85['passes']}/30", "label": "Orders meeting 85%"},
            {"value": f"{1 - m85['cost'] / gem['cost']:.0%}", "label": "Saving against Gemini alone"},
            {"value": f"{m85['cost'] / lp85 - 1:.0%}", "label": f"Above the hindsight optimum ({usd(lp85)})"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "The policy is the primal-dual Thompson sampler of report 7 with one change: the accuracy of model m on "
            "question q is centred on an offline prediction p(q, m) instead of being learned from scratch. The "
            "choice rule and the accuracy price λ are unchanged:")},
        {"t": "formula", "text": "choose argminₘ  costₘ / max cost − λₜ · θ(q, m),   θ centred on p(q, m) + learned offset"},
        {"t": "bullets", "items": [
            "**Subject prior (main).** p(q, m) is model m's accuracy in q's subject on the other four folds, shrunk "
            "toward its overall accuracy with a weight of 20 questions. Each question's estimate comes from folds that "
            "do not contain it (5-fold cross-fitting).",
            "**Handcrafted prior.** A logistic regression per model on the subject and seven question counts (images, "
            "length, LaTeX, numbers, options, format), also cross-fitted.",
            "**κ** sets how much the policy corrects the predictions online. κ = ∞ uses them as they are and adapts only "
            "λ; κ = 20 learns a per-subject offset that has half weight after 20 outcomes.",
            "'+ margin' aims 0.25 points above the target internally, as in reports 6 and 7.",
        ]},
        *online_setup(on),
        {"t": "h1", "text": "Results (subject prior, κ = ∞)"},
        pd_results_table(on, pid, mid),
        image(accuracy_panels(on, [(pid, "Subject-prior PD-TS"), (mid, "+ margin")], "08_accuracy"),
              "Figure 1. Running accuracy, mean ± SD over 30 orders. The margin moves the final accuracy just above "
              "every reachable target.", 2.0),
        image(mix_panels(on, mid, "08_mix"), "Figure 2. Share of each 250-question window sent to each model "
              "(with margin). Sonnet is never bought: where it beats Gemini at all, the edge is too small for its "
              "higher price.", 1.95),
        {"t": "h2", "text": "Prior variants"},
        {"t": "table", "header": ["Variant", "Target 82.5%", "Target 85%", "Target 89%"], "rows": vrows,
         "widths": [1.9, 1.5, 1.5, 1.5], "highlight": [1],
         "note": "Each cell: mean accuracy · USD per 1,000 questions · orders meeting the target."},
        {"t": "h2", "text": "How good are the predictions?"},
        {"t": "table", "header": ["Predictor", *(f"AUC {m}" for m in MODELS), "Brier (mean)"], "rows": qrows,
         "widths": [1.7, 0.9, 0.9, 0.9, 0.9, 1], "highlight": [1],
         "note": "Out-of-fold ability to tell which questions a model gets right (AUC 0.5 = chance). Brier: mean "
                 "squared error of the predicted probability."},
        {"t": "h1", "text": "How it compares"},
        image(cost_bars(on, {pid, mid}, "08_compare"), "Figure 3. Mean cost of all online policies. Labels: mean "
              "accuracy · orders meeting the target. Vertical line: cheapest per-subject mix chosen in hindsight.",
              3.0),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Cheapest reliable online policy.** {usd(m85['cost'])} at 85% against {usd(on.a('pd_ts_k50_margin', 0.85)['cost'])}"
            f" for domain PD-TS with margin and {usd(on.a('ft_kl', 0.85)['cost'])} for FT KL-UCB, all meeting 85% in "
            "every order.",
            f"**Knowing subjects up front avoids exploration.** The policy almost never buys Sonnet "
            f"({pct(m85['shares']['Sonnet'], 1)} of questions at 85%): Sonnet beats Gemini in only {sonnet_wins} of "
            f"30 subjects, by at most {100 * sonnet_edge:.1f} points, while costing "
            f"{on.fixed['Sonnet']['cost'] / gem['cost'] - 1:.0%} more. The learning policies spend questions finding "
            "this out.",
            f"**Trusting the prior works better than correcting it.** κ = 20 costs {usd(on.a('prior_subject_k20', 0.85)['cost'])}"
            f" at 85% against {usd(p85['cost'])} for κ = ∞: online corrections add noise and exploration.",
            f"**Better AUC did not mean cheaper routing.** Handcrafted features rank questions slightly better "
            f"(AUC {min(quality['handcrafted']['auc'].values()):.2f}–{max(quality['handcrafted']['auc'].values()):.2f} "
            f"against {min(quality['subject']['auc'].values()):.2f}–{max(quality['subject']['auc'].values()):.2f}), "
            f"but cost more at 85% ({usd(on.a(hid, 0.85)['cost'])} with margin). All predictors are weak: question "
            "difficulty is hard to read from the question alone.",
            f"**Still {m85['cost'] / lp85 - 1:.0%} above the hindsight optimum** ({usd(lp85)}), which knows every "
            "subject's true accuracies.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The prior uses the saved outcomes of all four models on the other 80% of the questions. A router in "
            "service needs such labelled data before it starts; the other online policies start with none.",
            "The margin and κ values were fixed in advance. One dataset, one price list; the spread reflects "
            "question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("08_Prior-Centred_Primal-Dual_Thompson_Sampling.docx", "Prior-centred primal-dual Thompson sampling",
                ONLINE_SUB, blocks)


# ------------------------------------------------------------------ offline directions (reports 9-13)

OFFLINE_SUB = ("Cross-fitted offline routing on the full MMMU test set · 11,550 questions · 4 models · "
               "replay of result_all.csv")


def offline_setup(d, extra):
    s = d.s
    return [
        {"t": "h1", "text": "Data and test protocol"},
        {"t": "p", "text": (
            f"**Data.** {count(s['questions'])} MMMU test questions ({count(s['multiple_choice'])} multiple-choice, "
            f"{count(s['open'])} open-ended) with one saved answer from each of four models in result_all.csv "
            f"({count(s['saved_answers'])} answers, option-aware grading). Policies read saved answers only for the "
            f"models they query and never see the reference answer; {s['network_attempts']} network connections "
            "were made.")},
        {"t": "p", "text": (
            "**Protocol: 5-fold cross-fitting.** The questions are split into five folds stratified by subject and "
            "format. Each fold is the test fold once; the next fold is an inner validation fold that picks the "
            "setting (the cheapest setting whose validation accuracy reaches the goal, else the most accurate); the "
            "other three folds train. The chosen setting is refitted on all four non-test folds and applied to the "
            f"test fold. Every question is therefore scored once, by a policy that never saw its label. {extra}")},
        {"t": "p", "text": (
            "**Costs** are each model's mean recorded charge per question, summed over the models a policy queries. "
            "Upper bound for any policy that returns one of the queried answers: at least one model is right on "
            f"{pct(s['oracle']['all'])} of questions.")},
        model_table({m: {"accuracy": d.r(f"Fixed {m}")["accuracy"], "cost": s["prices_per_1k"][m]} for m in MODELS}),
    ]


def offline_points(d, highlight, label_fn, show):
    points = [(m, d.r(f"Fixed {m}")["cost"], d.r(f"Fixed {m}")["accuracy"], "model", True) for m in MODELS]
    for row in d.s["rows"]:
        method = row["method"]
        if method.startswith("Fixed ") and method[6:] in MODELS:
            continue
        group = "hl" if highlight(method) else "other"
        points.append((label_fn(row), row["all"]["cost"], row["all"]["accuracy"], group, show(row)))
    return points


def method_row(d, method, goal=None, label=None):
    a = d.r(method, goal)
    return [label or method, pct(a["accuracy"]), usd(a["cost"]), f"{a['calls']:.2f}",
            pct(d.r(method, goal, "multiple_choice")["accuracy"])]


def report_contextual(d1):
    s = d1.s
    variants = sorted({row["method"] for row in s["rows"] if " | " in row["method"]})
    goals = DIRECTION_GOALS
    gem = d1.r("Fixed Gemini")
    best = {g: max(variants, key=lambda v: d1.r(v, g)["accuracy"]) for g in goals}
    cheap = {g: min(variants, key=lambda v: d1.r(v, g)["cost"]) for g in goals}
    summary_rows = []
    for g in goals:
        accs = [d1.r(v, g)["accuracy"] for v in variants]
        summary_rows.append([tl(g), f"{pct(d1.r(best[g], g)['accuracy'])} at {usd(d1.r(best[g], g)['cost'])}",
                             best[g].replace(" | ", ", "), f"{pct(min(accs))}–{pct(max(accs))}",
                             f"{usd(min(d1.r(v, g)['cost'] for v in variants))}–{usd(max(d1.r(v, g)['cost'] for v in variants))}"])
    full_rows = [[v.replace(" | ", ", "), *(f"{pct(d1.r(v, g)['accuracy'])} · {usd(d1.r(v, g)['cost'])}" for g in goals)]
                 for v in variants]
    quality = {(q["model"], q["features"]): q for q in s["quality"]}
    qrows = [[f"{m}, {f}", *(f"{quality[m, f]['auc'][x]:.3f}" for x in MODELS), f"{quality[m, f]['rescue_auc']:.2f}"]
             for (m, f) in quality]
    lr88 = "Logistic regression | Earlier features | penalty"
    gb88 = "Gradient boosting | Listed + text embedding | threshold"
    # Out-of-fold cost-accuracy frontiers (multiple-choice questions).
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    shown = ((lr88, HIGHLIGHT, "Logistic regression, earlier features, penalty"),
             (gb88, SECOND, "Gradient boosting, listed + text embedding, threshold"))
    for key, color, label in shown:
        curve = np.array(s["curves"][key])
        ax.plot(curve[:, 0], 100 * curve[:, 1], color=color, linewidth=1.6, label=label)
    offsets = {"Haiku": (-27, 3), "Luna": (6, -8), "Gemini": (6, -3), "Sonnet": (6, -3)}
    for m in MODELS:
        r = d1.r(f"Fixed {m}", None, "multiple_choice")
        ax.scatter(r["cost"], 100 * r["accuracy"], s=30, color=INK, zorder=3)
        ax.annotate(m, (r["cost"], 100 * r["accuracy"]), xytext=offsets[m], textcoords="offset points", fontsize=7)
    ax.set_xlabel("USD per 1,000 questions")
    ax.set_ylabel("Accuracy, multiple-choice (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    frontier = save(fig, "09_frontier")
    a85, a88 = d1.r(lr88, 0.85), d1.r(lr88, 0.88)
    aucs = [v for q in s["quality"] for v in q["auc"].values()]
    rescue = [q["rescue_auc"] for q in s["quality"]]
    cost_range = {g: (min(d1.r(v, g)["cost"] for v in variants), max(d1.r(v, g)["cost"] for v in variants))
                  for g in goals}
    acc_range = {g: (min(d1.r(v, g)["accuracy"] for v in variants), max(d1.r(v, g)["accuracy"] for v in variants))
                 for g in goals}
    under = [g - d1.r(v, g)["accuracy"] for g in (0.85, 0.88) for v in variants]
    auc_gain = max(quality[m, f]["auc"][x] - quality[m, "Earlier features"]["auc"][x]
                   for (m, f) in quality for x in MODELS)
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "A supervised router that predicts, for each question, how likely each model is to be right and then "
            "picks one model gives a smooth cost–accuracy trade-off but no free lunch. Aimed at 85% it delivers "
            f"{pct(acc_range[0.85][0])}–{pct(acc_range[0.85][1])} for {usd(cost_range[0.85][0])}–"
            f"{usd(cost_range[0.85][1])} per 1,000 questions; aimed at 88% it delivers {pct(acc_range[0.88][0])}–"
            f"{pct(acc_range[0.88][1])} for {usd(cost_range[0.88][0])}–{usd(cost_range[0.88][1])}. It never beats "
            f"Gemini alone ({pct(gem['accuracy'])}, {usd(gem['cost'])}) in accuracy. The predictors are weak "
            f"(AUC {min(aucs):.2f}–{max(aucs):.2f}), and richer features or a text embedding barely help.")},
        {"t": "kpis", "items": [
            {"value": f"{pct(a85['accuracy'])}", "label": f"Accuracy aimed at 85% ({usd(a85['cost'])})"},
            {"value": f"{pct(a88['accuracy'])}", "label": f"Accuracy aimed at 88% ({usd(a88['cost'])})"},
            {"value": f"{1 - a88['cost'] / gem['cost']:.0%}", "label": "Cheaper than Gemini when aimed at 88%"},
            {"value": f"{min(aucs):.2f}–{max(aucs):.2f}", "label": "AUC of the correctness predictors"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "For each model the router trains a classifier on the training folds that predicts P(model m answers "
            "question q correctly) from features that are known before any model is called. Probabilities are "
            "calibrated with a sigmoid (3-fold). The router then queries exactly one model per question, using one "
            "of two decision rules:")},
        {"t": "formula", "text": "Penalty rule:   choose argmaxₘ  P(q, m) − λ · costₘ / max cost"},
        {"t": "formula", "text": "Threshold rule:   choose the cheapest m with P(q, m) ≥ s, else the most likely m"},
        {"t": "bullets", "items": [
            "λ (161 values) or s (52 values) is picked on the validation fold as the cheapest setting that reaches "
            "the goal (85%, 88% or 90%).",
            "**Estimators:** L2 logistic regression, or gradient-boosted trees (80 iterations, 8 leaves).",
            "**Feature sets:** earlier features (subject one-hot plus seven question counts); all listed features "
            "(adds input tokens per model, option lengths, a table mention and image size); listed + text embedding "
            "(adds a 32-dimension TF-IDF/SVD projection fitted on the training folds).",
            "2 estimators × 3 feature sets × 2 rules = 12 variants, each evaluated at the three goals.",
        ]},
        *offline_setup(d1, "Goals: 85%, 88% and 90% overall accuracy."),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Goal", "Best variant on test", "Which variant", "Accuracy range (12)", "Cost range"],
         "rows": summary_rows, "widths": [0.6, 1.4, 2.6, 1.4, 1.1], "align": ["left", "right", "left", "right", "right"],
         "note": "Accuracy and cost on all 11,550 test questions (each scored out of fold). USD per 1,000 questions."},
        image(frontier, "Figure 1. Out-of-fold cost–accuracy frontier of two router variants as the penalty λ or "
              "threshold s moves, on the 10,861 multiple-choice questions. Dots: single models.", 2.9),
        {"t": "h2", "text": "All 12 variants"},
        {"t": "table", "header": ["Estimator, features, rule", *(f"Goal {tl(g)}" for g in goals)], "rows": full_rows,
         "widths": [3.1, 1.3, 1.3, 1.3], "size": 16,
         "note": "Each cell: test accuracy · USD per 1,000 questions."},
        {"t": "h2", "text": "How good are the correctness predictors?"},
        {"t": "table", "header": ["Estimator, features", *(f"AUC {m}" for m in MODELS), "Rescue AUC"],
         "rows": qrows, "widths": [2.8, 0.8, 0.8, 0.8, 0.8, 0.9], "size": 16,
         "note": f"AUC 0.5 = chance. Rescue AUC: how well the predicted advantage of another model over Gemini ranks "
                 f"the {s['rescue_pool']} multiple-choice questions where Gemini is wrong but another model is right."},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**A usable trade-off below Gemini.** Aimed at 88%, logistic regression with the earlier features gives "
            f"{pct(a88['accuracy'])} for {usd(a88['cost'])}, {1 - a88['cost'] / gem['cost']:.0%} cheaper than "
            f"Gemini for {100 * (gem['accuracy'] - a88['accuracy']):.1f} points less accuracy.",
            f"**Goals are missed slightly on test.** Settings chosen on one validation fold land "
            f"{100 * min(under):.1f}–{100 * max(under):.1f} points under the 85% and 88% goals on the test folds; 90% "
            f"is out of reach (best: {pct(d1.r(best[0.9], 0.9)['accuracy'])}).",
            f"**Features hardly matter.** Across the 12 variants accuracy spans at most "
            f"{100 * max(hi - lo for lo, hi in acc_range.values()):.1f} points at any goal. The extra features and "
            f"the text embedding raise a model's AUC by at most {auc_gain:.3f}.",
            f"**The router cannot find Gemini's mistakes.** Rescue AUC is {min(rescue):.2f}–{max(rescue):.2f}, at or "
            "below chance, so routing each question to one model cannot beat Gemini alone.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The router is trained on labelled outcomes of all four models from the training folds (supervised); the "
            "online policies of reports 1–8 learn from bandit feedback.",
            "The goal is enforced on the validation fold, not guaranteed on the test fold.",
        ]},
        reproduce("python -m bandit.direction_trials 1 --output-dir bandit/output/final/directions"),
    ]
    return spec("09_Contextual_Router.docx", "Contextual router (Direction 1)", OFFLINE_SUB, blocks)


def report_voting(d2, d3):
    s = d2.s
    three, four = d2.r("Fixed three-model vote"), d2.r("Four-model weighted vote")
    gem = d2.r("Fixed Gemini")
    ind = d3.s["independence"]
    irows = [[x["models"], pct(x["majority_right_independent"]), pct(x["majority_right_observed"]),
              pct(x["all_wrong_independent"]), pct(x["all_wrong_observed"])] for x in ind]
    corr = s["error_correlation"]
    crow = [[k.replace("-", " – "), f"{v:.2f}"] for k, v in sorted(corr.items(), key=lambda kv: -kv[1])]
    points = offline_points(d2, lambda m: "vote" in m, lambda r: r["method"].replace("Fixed t", "T"),
                            lambda r: "vote" in r["method"])
    chart = cost_accuracy_map(points, "hl", "10_map", ylim=(79.5, 89.5))
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "Asking several models and taking the majority answer does not pay on this data. The three-model vote "
            f"(Haiku, Luna, Gemini) scores {pct(three['accuracy'])} for {usd(three['cost'])} per 1,000 questions and "
            f"the four-model weighted vote {pct(four['accuracy'])} for {usd(four['cost'])}. Gemini alone is both "
            f"more accurate ({pct(gem['accuracy'])}) and cheaper ({usd(gem['cost'])}). The models make the same "
            "mistakes too often for a vote to correct them.")},
        {"t": "kpis", "items": [
            {"value": pct(three["accuracy"]), "label": f"Three-model vote ({usd(three['cost'])})"},
            {"value": pct(four["accuracy"]), "label": f"Four-model weighted vote ({usd(four['cost'])})"},
            {"value": pct(gem["accuracy"]), "label": f"Gemini alone ({usd(gem['cost'])})"},
            {"value": f"{min(corr.values()):.2f}–{max(corr.values()):.2f}", "label": "Error correlation between models"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": "Both policies query a fixed set of models on every question and return the plurality answer:"},
        {"t": "bullets", "items": [
            "**Three-model vote:** Haiku, Luna and Gemini, equal weights. Ties go to the model with the highest "
            "training-fold accuracy.",
            "**Four-model weighted vote:** all four models, each vote weighted by the model's training-fold accuracy.",
            "Empty or invalid answers do not vote. Multiple-choice answers are option letters; open answers are "
            "normalised strings.",
        ]},
        {"t": "formula", "text": "answer(q) = argmaxₐ  Σₘ wₘ · 1[answerₘ(q) = a]"},
        *offline_setup(d2, "The votes need no tuning; only weights and tie-break order come from the training folds."),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Policy", "Accuracy", "USD / 1k", "Models asked", "Accuracy (multiple-choice)"],
         "rows": [method_row(d2, "Fixed three-model vote", label="Three-model vote"),
                  method_row(d2, "Four-model weighted vote", label="Four-model weighted vote"),
                  *[method_row(d2, f"Fixed {m}", label=f"{m} alone") for m in MODELS]],
         "widths": [2, 1, 1, 1, 1.4], "highlight": [0, 1]},
        image(chart, "Figure 1. Accuracy against cost of every Direction 2 policy (all questions). Blue: the two "
              "votes; grey: cascades and learned-stop variants; black: single models.", 2.8),
        {"t": "h2", "text": "Why voting does not help: correlated errors"},
        {"t": "table", "header": ["Three models", "Majority right if independent", "Majority right (observed)",
                                  "All wrong if independent", "All wrong (observed)"],
         "rows": irows, "widths": [1.9, 1.2, 1.2, 1.2, 1.2],
         "note": "Multiple-choice questions. 'If independent' assumes each model errs independently with its own "
                 "error rate."},
        {"t": "table", "header": ["Model pair", "Correlation of errors"], "rows": crow, "widths": [2, 1.5],
         "note": "Pearson correlation of the 0/1 error indicators on multiple-choice questions."},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Dominated by Gemini.** Both votes cost more than Gemini alone and are less accurate: "
            f"{100 * (three['accuracy'] - gem['accuracy']):+.2f} and {100 * (four['accuracy'] - gem['accuracy']):+.2f} "
            "points.",
            f"**Errors are shared.** Three models are all wrong on {pct(min(x['all_wrong_observed'] for x in ind), 1)}–"
            f"{pct(max(x['all_wrong_observed'] for x in ind), 1)} of questions, against "
            f"{pct(min(x['all_wrong_independent'] for x in ind), 1)}–{pct(max(x['all_wrong_independent'] for x in ind), 1)} "
            f"if errors were independent; error correlations are {min(corr.values()):.2f}–{max(corr.values()):.2f}. "
            "When Gemini is the only one right, the two weaker models outvote it.",
            f"**A cascade gives the same three-model answers at {usd(d2.r('Validation-selected cascade (Haiku + Luna first)')['cost'])}"
            "**: asking Gemini only when Haiku and Luna disagree returns exactly the vote's answer on every question "
            f"({s['equivalence']['three_vote_differences']} differences). See the cascade report.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "Open-ended answers are matched as normalised strings, so equivalent answers written differently do not "
            "count as agreeing.",
            "Single price list and one dataset; no randomness is involved, so there is one result per policy.",
        ]},
        reproduce("python -m bandit.direction_trials 2 --output-dir bandit/output/final/directions (and 3 for the "
                  "independence table)"),
    ]
    return spec("10_Fixed_Model_Voting.docx", "Fixed model voting (Direction 2 baseline)", OFFLINE_SUB, blocks)


def report_cascade(d2):
    s = d2.s
    main = "Validation-selected cascade (Haiku + Luna first)"
    a = d2.r(main)
    mc = d2.r(main, None, "multiple_choice")
    gem = d2.r("Fixed Gemini")
    cond = s["conditional"]
    cascades = sorted({row["method"] for row in s["rows"] if ", then " in row["method"]})
    crow = [method_row(d2, c) for c in cascades]
    hurt = ", ".join(x["subject"].replace("_", " ") for x in s["by_subject"][:3])
    worst = s["by_subject"][:6]
    srows = [[x["subject"], count(x["questions"]), count(x["lost"]), count(x["gained"]), f"{x['gained'] - x['lost']:+d}"]
             for x in worst]
    agree_rows = [[x["models"], pct(x["agreement"]), pct(x["accuracy_when_agree"])]
                  for x in sorted(s["agreement"], key=lambda x: -x["accuracy_when_agree"])]
    points = offline_points(d2, lambda m: ", then " in m or m == main,
                            lambda r: "Haiku + Luna first" if r["method"] == main else "",
                            lambda r: r["method"] == main)
    chart = cost_accuracy_map(points, "hl", "11_map", ylim=(79.5, 89.5))
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            f"Asking the two cheapest models first and calling Gemini only when they disagree gives "
            f"**{pct(a['accuracy'])} for {usd(a['cost'])}** per 1,000 questions: {1 - a['cost'] / gem['cost']:.0%} "
            f"cheaper than Gemini alone but {100 * (gem['accuracy'] - a['accuracy']):.1f} points less accurate. Haiku "
            f"and Luna agree on {pct(cond['agreement_rate'], 0)} of questions, and the cascade stops there; but when "
            f"they agree Gemini is still more often right ({pct(cond['gemini_when_agree'], 1)} against "
            f"{pct(cond['accuracy_when_agree'], 1)}), and that gap is what the saving costs.")},
        {"t": "kpis", "items": [
            {"value": pct(a["accuracy"]), "label": "Accuracy (all questions)"},
            {"value": usd(a["cost"]), "label": "USD per 1,000 questions"},
            {"value": pct(mc["escalation"], 1), "label": "Multiple-choice questions sent on to Gemini"},
            {"value": f"{a['calls']:.2f}", "label": "Models asked per question"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "bullets", "items": [
            "**Step 1.** Ask two models (main: Haiku and Luna, the two cheapest). If both give the same valid answer, "
            "return it.",
            "**Step 2.** Otherwise ask a third model (main: Gemini). If it agrees with either, return that answer.",
            "**Step 3.** If all three differ: either return Gemini's answer ('Gemini fallback'), or also ask Sonnet "
            "and take a weighted vote ('Sonnet tie-break').",
            "Six cascades were tested: three orders of the first pair × two endings. The validation fold picks the "
            "ending and the tie-break weights (equal, accuracy or log-odds) for the main cascade.",
        ]},
        *offline_setup(d2, "The cascade has no thresholds; validation only picks the ending and the vote weights."),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Cascade", "Accuracy", "USD / 1k", "Models asked", "Accuracy (multiple-choice)"],
         "rows": [method_row(d2, main, label="Validation-selected (Haiku + Luna first)"), *crow,
                  method_row(d2, "Fixed Gemini", label="Gemini alone")],
         "widths": [3, 0.9, 0.9, 0.9, 1.3], "highlight": [0], "size": 16,
         "note": "Every ordering returns the same answers (0 differing questions per ending); only the cost depends on "
                 "which models are asked first."},
        image(chart, "Figure 1. Accuracy against cost of every Direction 2 policy. Blue: the six cascades (the "
              "cheap group starts with Haiku + Luna; the dearer group starts with a pair that includes Gemini); grey: "
              "votes and learned-stop variants; black: single models.", 2.8),
        {"t": "h2", "text": "When the first two models agree"},
        {"t": "table", "header": ["Quantity (multiple-choice questions)", "Value"], "rows": [
            ["Haiku and Luna give the same answer", pct(cond["agreement_rate"])],
            ["Accuracy of that shared answer", pct(cond["accuracy_when_agree"])],
            ["Gemini's accuracy on the same questions", pct(cond["gemini_when_agree"])],
            ["Gemini's accuracy when they disagree", pct(cond["gemini_when_disagree"])],
            ["Questions lost by stopping (pair wrong, Gemini right)", count(cond["lost"])],
            ["Questions gained by stopping (pair right, Gemini wrong)", count(cond["gained"])],
            ["Escalation rate at which the cascade costs as much as Gemini", pct(s["break_even_escalation"], 1)],
        ], "widths": [4, 1.3]},
        {"t": "h2", "text": "Subjects where stopping on agreement hurts most"},
        {"t": "table", "header": ["Subject", "Questions", "Lost", "Gained", "Net"], "rows": srows,
         "widths": [2.2, 1, 0.9, 0.9, 0.9]},
        {"t": "h2", "text": "Agreement of every model pair"},
        {"t": "table", "header": ["Pair", "Agree on", "Accuracy when they agree"], "rows": agree_rows,
         "widths": [2.2, 1.4, 1.8]},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Same answers as the three-model vote at {a['cost'] / d2.r('Fixed three-model vote')['cost']:.0%} of "
            f"its cost.** The cascade reproduces the Haiku–Luna–Gemini majority on every question, but asks Gemini on "
            f"only {pct(mc['escalation'], 0)} of questions.",
            "**Ordering matters only for cost.** Starting with a pair that includes Gemini costs more than twice as "
            "much for identical answers.",
            f"**Agreement is not proof.** Stopping on agreement loses {count(cond['lost'])} multiple-choice questions "
            f"that Gemini would have answered correctly and gains {count(cond['gained'])}. The largest net losses are "
            f"in {hurt}.",
            f"**Sonnet tie-break does not help.** Asking Sonnet when all three differ adds cost "
            f"({usd(d2.r('Haiku + Luna, then Gemini; Sonnet tie-break')['cost'])}) and slightly lowers accuracy.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "Agreement on open-ended answers requires identical normalised strings.",
            "Deterministic policy: one result per configuration; one dataset and one price list.",
        ]},
        reproduce("python -m bandit.direction_trials 2 --output-dir bandit/output/final/directions"),
    ]
    return spec("11_Agreement_Cascade.docx", "Agreement cascade (Direction 2)", OFFLINE_SUB, blocks)


def report_learned_stop(d2):
    s = d2.s
    name = "Learned stop (extension)"
    cascade = "Validation-selected cascade (Haiku + Luna first)"
    gem = d2.r("Fixed Gemini")
    c = d2.r(cascade)
    rows = []
    for g in DIRECTION_GOALS:
        a = d2.r(name, g)
        mc = d2.r(name, g, "multiple_choice")
        rows.append([tl(g), pct(a["accuracy"]), usd(a["cost"]), f"{a['calls']:.2f}", pct(mc["escalation"], 1),
                     pct(mc["false_escalation"], 0)])
    rows.append(["Plain cascade", pct(c["accuracy"]), usd(c["cost"]), f"{c['calls']:.2f}",
                 pct(d2.r(cascade, None, "multiple_choice")["escalation"], 1),
                 pct(d2.r(cascade, None, "multiple_choice")["false_escalation"], 0)])
    rows.append(["Gemini alone", pct(gem["accuracy"]), usd(gem["cost"]), "1.00", "–", "–"])
    settings = {g: [x["threshold"] for x in d2.rows[name, g]["settings"]] for g in DIRECTION_GOALS}
    a90, a88 = d2.r(name, 0.9), d2.r(name, 0.88)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
    for m in MODELS:
        r = d2.r(f"Fixed {m}")
        ax.scatter(r["cost"], 100 * r["accuracy"], s=30, color=INK, zorder=3)
        ax.annotate(m, (r["cost"], 100 * r["accuracy"]), xytext=(5, -3), textcoords="offset points", fontsize=7)
    xs = [c["cost"]] + [d2.r(name, g)["cost"] for g in DIRECTION_GOALS]
    ys = [c["accuracy"]] + [d2.r(name, g)["accuracy"] for g in DIRECTION_GOALS]
    ax.plot(xs, 100 * np.array(ys), color=HIGHLIGHT, linewidth=1.4, marker="o", markersize=5, zorder=4)
    for x, y, label in zip(xs, ys, ["plain cascade", "goal 85%", "goal 88%", "goal 90%"]):
        ax.annotate(label, (x, 100 * y), xytext=(4, 5), textcoords="offset points", fontsize=6.8, color=INK)
    ax.set_xlabel("USD per 1,000 questions")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(79.5, 89.5)
    fig.tight_layout()
    chart = save(fig, "12_path")
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "A classifier that decides whether to trust a Haiku–Luna agreement lets the cascade trade cost for "
            f"accuracy. Aimed at 90% it reaches **{pct(a90['accuracy'])} for {usd(a90['cost'])}** per 1,000 "
            f"questions, {100 * (gem['accuracy'] - a90['accuracy']):.2f} points below Gemini alone at "
            f"{1 - a90['cost'] / gem['cost']:.0%} lower cost. At the 85% goal it falls back to the plain cascade; at "
            f"88% it adds little ({pct(a88['accuracy'])} for {usd(a88['cost'])}).")},
        {"t": "kpis", "items": [
            {"value": pct(a90["accuracy"]), "label": "Accuracy, goal 90%"},
            {"value": usd(a90["cost"]), "label": f"USD per 1,000 questions (Gemini {usd(gem['cost'])})"},
            {"value": pct(d2.r(name, 0.9, 'multiple_choice')["escalation"], 0), "label": "Questions sent on to Gemini, goal 90%"},
            {"value": pct(a88["accuracy"]), "label": f"Accuracy, goal 88% ({usd(a88['cost'])})"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "bullets", "items": [
            "Ask Haiku and Luna. If they give the same valid answer **and** a stop classifier trusts it "
            "(P(correct) ≥ threshold), return that answer.",
            "Otherwise ask Gemini and return its answer (or, if Gemini gives none, a weighted vote of the three).",
            "The stop classifier is a logistic regression (C = 0.5) trained on training-fold questions where Haiku and "
            "Luna agree, predicting whether the shared answer is correct. Features: subject, question counts, and "
            "Haiku's and Luna's output tokens, reasoning tokens and latency.",
            "The threshold is chosen on the validation fold (51 quantiles of the predicted probability) as the "
            "cheapest that reaches the goal; threshold 0 is the plain cascade.",
        ]},
        {"t": "formula", "text": "stop if  answer_Haiku = answer_Luna  and  P(correct | features) ≥ threshold"},
        *offline_setup(d2, "Goals: 85%, 88% and 90% overall accuracy."),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Goal", "Accuracy", "USD / 1k", "Models asked", "Escalated (MC)",
                                  "Escalations where the pair was right"],
         "rows": rows, "widths": [1.1, 0.9, 0.85, 0.9, 1.0, 1.6], "highlight": [2],
         "note": "Escalated: share of multiple-choice questions on which Gemini was asked. The last column shows the "
                 "share of escalations where Haiku or Luna was already right (wasted calls)."},
        image(chart, "Figure 1. Raising the goal moves the learned stop from the plain cascade toward Gemini alone. "
              "Black: single models.", 2.6),
        {"t": "p", "text": (
            "Chosen thresholds per fold: goal 85%: " + ", ".join(f"{x:.2f}" for x in settings[0.85]) +
            "; goal 88%: " + ", ".join(f"{x:.2f}" for x in settings[0.88]) + "; goal 90%: " +
            ", ".join(f"{x:.2f}" for x in settings[0.9]) + ".")},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Near Gemini's accuracy for less.** Goal 90% gives {pct(a90['accuracy'])} at {usd(a90['cost'])}: the "
            "most accurate Direction 2 policy that costs less than Gemini alone.",
            "**It cannot beat Gemini.** Once nearly every disagreement and doubtful agreement goes to Gemini, the "
            "answer is Gemini's; the pair adds cost without extra accuracy. At the 85% goal validation picks "
            "threshold 0 in every fold, which is the plain cascade.",
            f"**Escalation is imprecise.** At the 90% goal, in "
            f"{pct(d2.r(name, 0.9, 'multiple_choice')['false_escalation'], 0)} of escalations the pair was already "
            "right: the stop classifier cannot reliably tell good agreements from bad ones.",
            "**Goals are missed on test.** The 88% and 90% goals are not reached on the test folds; 90% is above "
            "Gemini's own accuracy.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The stop classifier uses response metadata (tokens, latency) of the two queried models, which is only "
            "available after those calls.",
            "Thresholds are chosen per fold; one dataset and one price list.",
        ]},
        reproduce("python -m bandit.direction_trials 2 --output-dir bandit/output/final/directions"),
    ]
    return spec("12_Learned-Stop_Cascade.docx", "Learned-stop cascade (Direction 2 extension)", OFFLINE_SUB, blocks)


def report_camvo(d3):
    s = d3.s
    gem = d3.r("Fixed Gemini")
    goals = (0.85, 0.88, 0.9, 0.92)
    names = ("Agreement-only CaMVo", "Label-calibrated CaMVo", "CaMVo + contextual reliability",
             "CaMVo + correlation-aware confidence")
    rows = []
    for name in names:
        for g in goals[:3]:
            a = d3.r(name, g)
            rows.append([f"{name.replace('CaMVo + ', '+ ')}, goal {tl(g)}", f"{pct(a['accuracy'])} ± {100 * a['accuracy_sd']:.2f}",
                         usd(a["cost"]), f"{a['calls']:.2f}", f"{a['passes'][str(g)]}/{a['orders']}"])
    rows.append(["Gemini alone", pct(gem["accuracy"]), usd(gem["cost"]), "1.00", "–"])
    lc88, lc90, ao85, lc85 = d3.r(names[1], 0.88), d3.r(names[1], 0.9), d3.r(names[0], 0.85), d3.r(names[1], 0.85)
    rel = s["reliability"]
    ratios = [x["all_wrong_observed"] / x["all_wrong_independent"] for x in s["independence"]]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    for name, color in ((names[0], OTHER), (names[1], HIGHLIGHT)):
        bins = [b for b in rel[name]["bins"] if b["share"] >= 0.01]
        ax.plot([100 * b["confidence"] for b in bins], [100 * b["accuracy"] for b in bins], color=color,
                linewidth=1.5, marker="o", markersize=4, label=name)
    ax.plot([70, 100], [70, 100], color=LINE, linewidth=1)
    ax.set_xlim(70, 100)
    ax.set_ylim(70, 100)
    ax.set_xlabel("Confidence CaMVo assigns to its chosen vote (%)")
    ax.set_ylabel("Observed accuracy (%)")
    ax.legend(loc="upper left")
    ax.text(97, 95, "perfect calibration", rotation=0, ha="right", fontsize=6.5, color=MUTED)
    fig.tight_layout()
    calibration = save(fig, "13_calibration")
    settings = {name: [(x["delta"], x["minimum"]) for x in d3.rows[name, 0.88]["settings"]] for name in names[:2]}
    order = [x for x in s["sensitivity"]["order"]]
    changed = sum(x["changed_answers"] for x in order) / max(1, sum(x["decisions"] for x in order))
    cost_rows = s["sensitivity"]["cost"]
    shift = np.mean([abs(x["perturbed"]["cost"] - x["base"]["cost"]) / x["base"]["cost"] for x in cost_rows])
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "CaMVo (cost-aware majority voting) chooses, for each question, the cheapest set of models whose vote it "
            "believes is right with probability at least δ. Learning only from agreement between models, it pays "
            f"too much: {pct(d3.r(names[0], 0.88)['accuracy'])} for {usd(d3.r(names[0], 0.88)['cost'])} when aimed "
            f"at 88%. With a warm start from training labels it reaches **{pct(lc90['accuracy'])} for "
            f"{usd(lc90['cost'])}**, mostly by asking Gemini. Neither version beats Gemini alone "
            f"({pct(gem['accuracy'])}, {usd(gem['cost'])}). The confidence model assumes independent errors, which "
            "these models do not have.")},
        {"t": "kpis", "items": [
            {"value": pct(lc85["accuracy"]), "label": f"Label-calibrated, goal 85% ({usd(lc85['cost'])})"},
            {"value": pct(lc90["accuracy"]), "label": f"Label-calibrated, goal 90% ({usd(lc90['cost'])})"},
            {"value": pct(d3.r(names[0], 0.88)["accuracy"]), "label": f"Agreement-only, goal 88% ({usd(d3.r(names[0], 0.88)['cost'])})"},
            {"value": f"{100 * (rel[names[0]]['mean_confidence'] - rel[names[0]]['accuracy']):+.1f} pp",
             "label": "Agreement-only: mean confidence minus accuracy"},
        ]},
        {"t": "h1", "text": "How the algorithm works"},
        {"t": "p", "text": (
            "CaMVo is Algorithm 1 of Elumar, Tekin and Yağan (2025) with the Beta-CDF approximation of their Appendix "
            "D. It is an online policy: each test fold is replayed as a stream in 30 random orders.")},
        {"t": "bullets", "items": [
            "**Context.** Each question is a 32-dimension TF-IDF/SVD vector of its text, fitted on the training folds.",
            "**Reliability.** For each model a LinUCB estimate q̂ₘ of how often it agrees with the final answer, taken "
            "pessimistically (minus 0.25 × the confidence width), plus a Beta-fitted estimate of correctness.",
            "**Subset confidence.** For every subset S of models it computes the probability that the weighted "
            "majority of S is right, assuming independent errors, via the regularised incomplete Beta function.",
            "**Choice.** Ask the cheapest subset whose confidence is at least δ (and has at least the minimum size); "
            "if none qualifies, ask all four. Return the weighted plurality. Update reliabilities from agreement with "
            "that answer — no reference answer is ever seen.",
            "**Agreement-only** starts with no labels. **Label-calibrated** warm-starts the LinUCB and Beta statistics "
            "from the training folds' true labels.",
        ]},
        {"t": "formula", "text": "choose the cheapest S with  P(weighted majority of S is correct) ≥ δ"},
        *offline_setup(d3, "δ ∈ {0.85, 0.88, 0.90, 0.92, 0.95, 0.975} and minimum subset size ∈ {1, 3} are chosen "
                           "on 3 orders of the validation fold; the test fold is replayed in 30 orders. Goals: 85%, "
                           "88% and 90%."),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Variant and goal", "Accuracy (mean ± SD)", "USD / 1k", "Models asked",
                                  "Orders meeting the goal"], "rows": rows,
         "widths": [3, 1.4, 0.8, 0.9, 0.9], "highlight": [3, 4, 5], "size": 16,
         "note": "'+ contextual reliability' and '+ correlation-aware confidence' are static extensions trained on "
                 "labels (one run each). Goal 92% selects the same settings as 90%."},
        {"t": "p", "text": (
            "Settings chosen per fold at the 88% goal (δ, minimum size): agreement-only "
            + ", ".join(f"({a:g}, {b})" for a, b in settings[names[0]]) + "; label-calibrated "
            + ", ".join(f"({a:g}, {b})" for a, b in settings[names[1]]) + ".")},
        image(calibration, "Figure 1. Reliability of CaMVo's confidence at the 88% goal (multiple-choice; bins "
              "holding at least 1% of decisions). Points below the diagonal mean the policy is more confident than "
              "it is right.", 2.7),
        {"t": "h2", "text": "Robustness"},
        {"t": "bullets", "items": [
            f"**Model order.** Relabelling the models (two random permutations) changed {changed:.2%} of answers, "
            "so tie-breaking matters little.",
            f"**Prices.** Scaling each model's price by a random factor between 1/1.5 and 1.5 changed the cost on "
            f"average by {shift:.0%}, through different subset choices.",
        ]},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Agreement alone is a poor teacher.** Without labels the policy cannot tell a confident wrong "
            f"majority from a right one; aimed at 85% it scores {pct(ao85['accuracy'])} and passes 85% in "
            f"{ao85['passes'][str(0.85)]} of 30 orders, and at higher goals it asks nearly all four models "
            f"({d3.r(names[0], 0.9)['calls']:.2f} per question, {usd(d3.r(names[0], 0.9)['cost'])}).",
            f"**Labels help, by steering it to Gemini.** Label-calibrated CaMVo at the 90% goal asks Gemini on "
            f"{pct(lc90['query_rates']['Gemini'], 0)} of questions and ends at {pct(lc90['accuracy'])} for "
            f"{usd(lc90['cost'])}: {100 * (gem['accuracy'] - lc90['accuracy']):.2f} points below Gemini alone at "
            f"{lc90['cost'] / gem['cost'] - 1:+.0%} cost.",
            f"**Overconfident by design.** The independence assumption overstates how often a majority is right. "
            f"Mean confidence exceeds accuracy by {100 * (rel[names[0]]['mean_confidence'] - rel[names[0]]['accuracy']):.1f}"
            f" points for agreement-only and {100 * (rel[names[1]]['mean_confidence'] - rel[names[1]]['accuracy']):.1f} "
            f"for label-calibrated CaMVo; three models are all wrong together {min(ratios):.0f}–{max(ratios):.0f} times "
            "more often than independence predicts (see the voting report).",
            f"**The extensions trade accuracy for cost.** With contextual reliability weights, CaMVo reaches "
            f"{pct(d3.r(names[2], 0.85)['accuracy'])} for {usd(d3.r(names[2], 0.85)['cost'])} at the 85% goal, cheaper "
            "than both online versions.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "The label-calibrated variant and both extensions use training-fold labels; agreement-only uses none.",
            "Each test fold is a separate stream of 2,310 questions, shorter than a full pass.",
        ]},
        reproduce("python -m bandit.direction_trials 3 --output-dir bandit/output/final/directions"),
    ]
    return spec("13_CaMVo.docx", "CaMVo: cost-aware majority voting (Direction 3)", OFFLINE_SUB, blocks)


# ------------------------------------------------------------------ main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    on = Online(json.loads((args.root / "online/summary.json").read_text(encoding="utf-8")))
    d1, d2, d3 = (Offline(json.loads((args.root / f"directions/direction{k}.json").read_text(encoding="utf-8")))
                  for k in (1, 2, 3))
    hashes = {on.s["source_sha256"], d1.s["source_sha256"], d2.s["source_sha256"], d3.s["source_sha256"]}
    if len(hashes) != 1:
        raise ValueError("The experiment outputs come from different versions of result_all.csv")
    specs = [report_ft_ucb(on), report_tight(on), report_kl(on), report_lcb(on), report_per_subject(on),
             report_pd(on, "ucb"), report_pd(on, "ts"), report_prior(on), report_contextual(d1),
             report_voting(d2, d3), report_cascade(d2), report_learned_stop(d2), report_camvo(d3)]
    out = args.root / "specs"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    for index, item in enumerate(specs, start=1):
        item["subtitle"] += f" · data SHA-256 {next(iter(hashes))[:12]}…"
        (out / f"{index:02d}.json").write_text(json.dumps(item, ensure_ascii=False, indent=1), encoding="utf-8")
        print(item["file"])


if __name__ == "__main__":
    main()
