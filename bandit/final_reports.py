"""Build five English Word reports covering the 13 routing algorithms from the final full-MMMU outputs.

Reports: 01-05 fixed-threshold bandit policies, 06-08 primal-dual routing, 09 contextual router,
10-12 voting and cascades, 13 CaMVo.

Inputs (all computed offline from result_all.csv):
    bandit/output/final/online/summary.json              python -m bandit.online_all
    bandit/output/final/directions/direction{1,2,3}.json python -m bandit.direction_trials N --output-dir ...

    python -m bandit.final_reports                        # charts + specs -> bandit/output/final/
    node bandit/render_docx.js bandit/output/final/specs final
"""

import argparse
import json
import math
import re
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

    def r(self, method, goal=None, subset="multiple_choice"):
        return self.rows[method, goal][subset]

    def row(self, method, goal=None):
        return self.rows[method, goal]


def save(fig, name):
    path = ROOT / "charts" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def image(path, caption, height, width=WIDTH):
    return {"t": "image", "path": path, "w_in": width, "h_in": height, "caption": caption}


# ------------------------------------------------------------------ charts

FAMILY_COLORS = ("#257de0", "#f47230", "#00b894")


def model_legend(fig, y=1.02):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS]
    fig.legend(handles, MODELS, loc="lower center", ncol=4, bbox_to_anchor=(0.5, y), handlelength=1.2,
               columnspacing=1.4)


def x_caption(fig):
    fig.text(0.5, 0.0, "Questions answered so far", ha="center", fontsize=7.5, color=MUTED)


def mix_by_policy(on, policies, target, name, height=1.85):
    """Share of each 250-question window sent to each model, one panel per policy, at one target."""
    marks = np.array(on.s["checkpoints"])
    order = on.s["models"]
    fig, axes = plt.subplots(1, len(policies), figsize=(WIDTH, height), sharey=True)
    for ax, (pid, label) in zip(axes, policies):
        shares = np.array(on.a(pid, target)["window_shares"]) * 100  # windows x models (data order)
        ax.stackplot(marks, [shares[:, order.index(m)] for m in MODELS], colors=[COLORS[m] for m in MODELS],
                     edgecolor="white", linewidth=0.4)
        ax.set_title(label, fontsize=7.6)
        ax.set_xlim(marks[0], marks[-1])
        ax.set_ylim(0, 100)
        ax.set_xticks([2000, 6000, 10000], ["2k", "6k", "10k"])
        ax.grid(False)
    axes[0].set_ylabel("Share of questions (%)")
    model_legend(fig)
    fig.tight_layout(w_pad=0.5, rect=(0, 0.07, 1, 1))
    x_caption(fig)
    return save(fig, name)


def accuracy_by_policy(on, panels, name, ylim):
    """Running accuracy (mean over orders) of several policies; one panel per (title, policies, target)."""
    marks = np.array(on.s["checkpoints"])
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 2.1), sharey=True)
    for ax, (title, policies, target) in zip(axes, panels):
        for (pid, label), color in zip(policies, FAMILY_COLORS):
            ax.plot(marks, np.array(on.a(pid, target)["curves"]["accuracy"]) * 100, color=color, linewidth=1.5,
                    label=label)
        ax.axhline(100 * target, color=INK, linewidth=0.8)
        ax.text(marks[-1], 100 * target, " target", va="center", ha="left", fontsize=6.5, color=INK)
        ax.set_xlim(marks[0], marks[-1])
        ax.set_ylim(*ylim)
        ax.set_xticks([2000, 4000, 6000, 8000, 10000], ["2k", "4k", "6k", "8k", "10k"])
        ax.set_title(title)
    axes[0].set_ylabel("Running accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2.5, rect=(0, 0.07, 1, 1))
    x_caption(fig)
    return save(fig, name)


COMPARE = (
    ("ft_ucb", "Original FT-UCB"), ("ft_tight", "Tight FT-UCB"), ("ft_kl", "FT KL-UCB"), ("ft_lcb", "FT LCB"),
    ("kl_per_subject", "Per-subject KL-UCB"), ("pd_ucb_k50", "Domain PD-UCB"),
    ("pd_ucb_k50_margin", "Domain PD-UCB + margin"), ("pd_ts_k50", "Domain PD-TS"),
    ("pd_ts_k50_margin", "Domain PD-TS + margin"), ("prior_subject_kinf", "Prior-centred PD-TS"),
    ("prior_subject_kinf_margin", "Prior-centred PD-TS + margin"),
)


def cost_bars(on, highlight, name, targets=(0.825, 0.85)):
    """Mean cost of every online policy at two targets; the report's policies are highlighted."""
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


def online_setup(on):
    s = on.s
    return [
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
            "An order **passes** when its final accuracy is at least the target; 'x/30' counts the passing orders.")},
        model_table(on.fixed),
        {"t": "p", "text": (
            f"**What the targets mean.** At 80% Haiku alone already suffices ({pct(on.fixed['Haiku']['accuracy'])}), so "
            "the best answer is to always use Haiku. At 82.5% and 85% no cheap model is accurate enough and a policy "
            "must mix in Gemini or Sonnet. The cheapest mix chosen in hindsight with full knowledge of all answers "
            f"(a linear program over per-subject model mixes) costs {usd(on.oracle('subject', 0.825)['cost'])} at "
            f"82.5% and {usd(on.oracle('subject', 0.85)['cost'])} at 85% per 1,000 questions. 89% is unreachable: "
            f"even the best model in every subject gives only {pct(on.oracle('subject', 0.89)['accuracy'])}.")},
    ]


def cell(a):
    return f"{pct(a['accuracy'])} · {usd(a['cost'])} · {a['passes']}/{a['orders']}"


def reproduce(command):
    return {"t": "note", "text": f"Reproduce: {command}, then python -m bandit.final_reports and node "
            "bandit/render_docx.js bandit/output/final/specs final."}


def spec(file, title, subtitle, blocks, header=None):
    return {"file": file, "title": title, "subtitle": subtitle, "header": header or title, "blocks": blocks}


ONLINE_SUB = "Online bandit routing on the full MMMU test set · 11,550 questions · 4 models · offline replay of result_all.csv"
CELL_NOTE = "Each cell: mean accuracy over 30 orders · USD per 1,000 questions · orders meeting the target."


# ------------------------------------------------------------------ fixed-threshold family (report 01-05)

FT_POLICIES = (("ft_ucb", "Original FT-UCB"), ("ft_tight", "Tight FT-UCB"), ("ft_kl", "FT KL-UCB"),
               ("ft_lcb", "FT LCB"), ("kl_per_subject", "Per-subject KL-UCB"))


def report_fixed_threshold(on):
    targets = on.s["targets"]
    a = {pid: {t: on.a(pid, t) for t in targets} for pid in [p for p, _ in FT_POLICIES] + ["ft_kl_c3"]}
    haiku, luna = on.fixed["Haiku"]["accuracy"], on.fixed["Luna"]["accuracy"]
    gem = on.fixed["Gemini"]
    lp85 = on.oracle("subject", 0.85)["cost"]

    def need(kind, target, mu=haiku, c=0.0):
        return bound_answers(kind, mu, target, on.n, c)

    reliable = [label for pid, label in FT_POLICIES if a[pid][0.85]["passes"] == a[pid][0.85]["orders"]]
    learners = ("ft_ucb", "ft_tight", "ft_kl", "kl_per_subject")
    stay = [a[p][0.825]["shares"]["Haiku"] for p in learners]
    kl85, ti85, or85 = a["ft_kl"][0.85], a["ft_tight"][0.85], a["ft_ucb"][0.85]
    c3 = a["ft_kl_c3"][0.85]
    lcb80, lcb825 = a["ft_lcb"][0.80], a["ft_lcb"][0.825]
    ps = a["kl_per_subject"]
    sizes = [r["questions"] for r in on.s["subject_accuracy"]]
    margin = [f"{p}_margin" for p in ("pd_ucb_k50", "pd_ts_k50", "prior_subject_kinf")]
    always85 = [on.a(p, 0.85)["cost"] for p in margin if on.a(p, 0.85)["passes"] == 30]

    rows, order = [], [("ft_ucb", "Original FT-UCB"), ("ft_tight", "Tight FT-UCB"), ("ft_kl", "FT KL-UCB (c = 0)"),
                       ("ft_kl_c3", "FT KL-UCB (c = 3)"), ("ft_lcb", "FT LCB"), ("kl_per_subject", "Per-subject KL-UCB")]
    for pid, label in order:
        rows.append([label, *(cell(a[pid][t]) for t in targets)])
    bound_rows = []
    for label, kind, c in (("Original FT-UCB (k = 2)", "ucb_original", 0.0), ("Tight FT-UCB (k = 0.5)", "ucb_tight", 0.0),
                           ("FT KL-UCB, c = 0", "kl", 0.0), ("FT KL-UCB, c = 3", "kl", 3.0)):
        cells = []
        for t in (0.825, 0.85, 0.89):
            n = need(kind, t, c=c)
            cells.append(count(n) + (" (> run)" if n > on.n else ""))
        bound_rows.append([label, *cells])
    regret_rows = [[label, *(count(a[pid][t]["quality_regret"]) for t in targets)] for pid, label in FT_POLICIES]

    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "The five policies share one rule: send each question to the cheapest model whose confidence bound "
            "still reaches the target. They differ only in the bound, and that one choice decides the outcome. At "
            f"85%, only **{' and '.join(reliable)} meets the target in all 30 orders** ({pct(kl85['accuracy'])} for "
            f"{usd(kl85['cost'])} per 1,000 questions); Tight FT-UCB meets it in {ti85['passes']}/30 and the original "
            f"FT-UCB in {or85['passes']}/30, because it never leaves Haiku. At 82.5%, where Haiku is only "
            f"{100 * (0.825 - haiku):.1f} points short, none of them learns to meet the target. Because these policies "
            f"switch whole models, even the reliable one overshoots and pays {kl85['cost'] / lp85:.1f}× the hindsight "
            "optimum.")},
        {"t": "kpis", "items": [
            {"value": f"{len(reliable)} of 5", "label": "Policies meeting 85% in all 30 orders"},
            {"value": usd(kl85["cost"]), "label": f"FT KL-UCB at 85% (Gemini alone {usd(gem['cost'])})"},
            {"value": pct(or85["accuracy"]), "label": f"Original FT-UCB at the 85% target ({or85['passes']}/30)"},
            {"value": count(need("ucb_original", 0.85)), "label": "Haiku answers the original needs to drop Haiku "
                                                                  "at 85% (run: 11,550)"},
        ]},
        {"t": "h1", "text": "How the policies work"},
        {"t": "p", "text": (
            "All five are online policies with bandit feedback. Models are sorted by price and each is tried once. "
            "For every later question the policy keeps the models whose confidence bound reaches the target and "
            "sends the question to the cheapest of them; if none qualifies, it picks a model at random.")},
        {"t": "formula", "text": "choose the cheapest model m with boundₘ(t) ≥ target   (a random model if none)"},
        {"t": "table", "header": ["Policy", "Bound", "What it changes"], "rows": [
            ["Original FT-UCB", "meanₘ + √(2 ln t / nₘ)", "Algorithm 6 (Appendix H) of Juneja et al., ICLR 2025"],
            ["Tight FT-UCB", "meanₘ + √(0.5 ln t / nₘ)", "Half the radius: weak models are dropped about 4× sooner"],
            ["FT KL-UCB", "largest q with nₘ · KL(meanₘ ‖ q) ≤ ln t + c · ln ln t",
             "Bernoulli-KL bound, tighter at 80–90% accuracy; c = 0 (c = 3 as a check)"],
            ["FT LCB", "meanₘ − √(2 ln t / nₘ)", "Pessimistic: a model must be shown to reach the target"],
            ["Per-subject KL-UCB", "FT KL-UCB, one copy per subject",
             "Each of the 30 subjects learns alone and must reach the target alone"],
        ], "widths": [1.3, 2.4, 2.6], "align": ["left", "left", "left"],
         "note": "meanₘ: observed accuracy of model m so far; nₘ: times it was chosen; t: questions so far. Only the "
                 "chosen model's correctness is observed, so a model is learned about only while it is used."},
        *online_setup(on),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Policy", *(f"Target {tl(t)}" for t in targets)], "rows": rows,
         "widths": [1.45, 1.3, 1.3, 1.3, 1.3], "highlight": [2], "size": 16,
         "note": f"{CELL_NOTE} Single models: Haiku {pct(haiku)} at {usd(on.fixed['Haiku']['cost'])}, Gemini "
                 f"{pct(gem['accuracy'])} at {usd(gem['cost'])}. Hindsight optimum: "
                 f"{usd(on.oracle('subject', 0.825)['cost'])} at 82.5%, {usd(lp85)} at 85%; 89% is unreachable."},
        image(cost_bars(on, {p for p, _ in FT_POLICIES}, "ft_compare"),
              "Figure 1. Mean cost of every online policy at the two informative targets; blue: the five "
              "fixed-threshold policies. Labels: mean accuracy · orders meeting the target. Vertical line: cheapest "
              "per-subject model mix chosen in hindsight.", 3.0),
        image(mix_by_policy(on, FT_POLICIES, 0.85, "ft_mix85"),
              "Figure 2. Which model each policy uses as the run goes on, at the 85% target: share of each "
              "250-question window sent to each model, averaged over 30 orders. The original never leaves Haiku; "
              "Tight FT-UCB and KL-UCB move Haiku → Luna → Gemini; LCB stays at random; per-subject KL-UCB "
              "mostly stays on Haiku.", 1.95),
        {"t": "h2", "text": "Why the bound decides the outcome"},
        {"t": "p", "text": (
            "A cheap model is dropped only when its bound falls below the target, which takes roughly "
            "n ≈ k · ln t / (target − accuracy)² of its answers (the KL bound needs ln t / KL(accuracy ‖ target)). "
            f"Haiku sits {100 * (0.825 - haiku):.1f} points below 82.5% and {100 * (0.85 - haiku):.1f} below 85%, so the "
            f"width of the bound decides whether Haiku is dropped within the {count(on.n)} questions:")},
        {"t": "table", "header": ["Haiku answers needed to drop it", "Target 82.5%", "Target 85%", "Target 89%"],
         "rows": bound_rows, "widths": [2.2, 1.3, 1.3, 1.3],
         "note": f"Approximation at t = {count(on.n)} with Haiku's full-data accuracy. LCB works the other way round: "
                 f"to use Haiku at 80% it must first show Haiku reaches 80%, which takes about "
                 f"{count(need('lcb', 0.80))} answers."},
        {"t": "h1", "text": "Policy by policy"},
        {"t": "p", "text": (
            f"**Original FT-UCB.** Right only when the cheapest model already meets the target: at 80% it sends "
            f"{pct(a['ft_ucb'][0.80]['shares']['Haiku'], 0)} of questions to Haiku for {usd(a['ft_ucb'][0.80]['cost'])}. "
            f"At 82.5% and 85% it never leaves Haiku ({pct(a['ft_ucb'][0.825]['accuracy'])} and {pct(or85['accuracy'])}; "
            f"0/30). At the unreachable 89% it drops Haiku and Luna after roughly {count(need('ucb_original', 0.89))} "
            f"and {count(need('ucb_original', 0.89, luna))} answers and ends on Gemini "
            f"({pct(a['ft_ucb'][0.89]['shares']['Gemini'], 0)} of questions, {pct(a['ft_ucb'][0.89]['accuracy'])} for "
            f"{usd(a['ft_ucb'][0.89]['cost'])}).")},
        {"t": "p", "text": (
            f"**Tight FT-UCB.** Halving the radius lets it drop Haiku after about {count(need('ucb_tight', 0.85))} "
            f"answers at 85%; it then moves to Luna and on to Gemini. Mean accuracy is {pct(ti85['accuracy'])} for "
            f"{usd(ti85['cost'])}, but the final accuracy ranges from {pct(ti85['accuracy_min'])} to "
            f"{pct(ti85['accuracy_max'])} across orders, so only {ti85['passes']}/30 meet 85%. At 82.5% it still never "
            "leaves Haiku. The 0.5 coefficient gives up the paper's guarantee.")},
        {"t": "p", "text": (
            f"**FT KL-UCB.** The Bernoulli-KL bound is tighter at these accuracies, so Haiku is dropped after about "
            f"{count(need('kl', 0.85))} answers at 85% and every order meets the target ({pct(kl85['accuracy'])}, "
            f"{usd(kl85['cost'])}). It overshoots by {100 * (kl85['accuracy'] - 0.85):.2f} points because it sends "
            f"{pct(kl85['shares']['Gemini'], 0)} of questions to Gemini. With c = 3 the bound widens: "
            f"{pct(c3['accuracy'])}, {usd(c3['cost'])} and {c3['passes']}/30 at 85%. At 89% it comes closest of the five "
            f"({pct(a['ft_kl'][0.89]['accuracy'])}).")},
        {"t": "p", "text": (
            "**FT LCB.** It must prove a model reaches the target before using it. Haiku, only "
            f"{100 * (haiku - 0.80):.1f} points above 80%, can never be proven within the run, so at 80% the policy "
            f"chooses at random until Gemini is certified late in the run ({pct(lcb80['accuracy'])} for "
            f"{usd(lcb80['cost'])}, {lcb80['cost'] / on.fixed['Haiku']['cost']:.1f}× Haiku alone). At 82.5% and above no "
            f"model is ever certified: {count(lcb825['fallbacks'])} of {count(on.n)} questions go to a random model, giving "
            f"{pct(lcb825['accuracy'])} for {usd(lcb825['cost'])}. That passes 82.5% by accident and fails 85%.")},
        {"t": "p", "text": (
            f"**Per-subject KL-UCB.** Splitting the stream into 30 subjects of {min(sizes)}–{max(sizes)} questions "
            f"(mean {round(np.mean(sizes))}) leaves each copy too little data, and every subject must reach the target on "
            f"its own. Subjects where no model can do so fall back to random choice ({count(ps[0.85]['fallbacks'])} "
            f"questions at 85%). It never meets 82.5% or 85% ({pct(ps[0.825]['accuracy'])}, {pct(ps[0.85]['accuracy'])}) "
            f"and pays {usd(ps[0.80]['cost'])} at 80%, {ps[0.80]['cost'] / on.fixed['Haiku']['cost'] - 1:.0%} more than "
            "Haiku alone.")},
        {"t": "table", "header": ["Quality regret (answers short)", *(tl(t) for t in targets)], "rows": regret_rows,
         "widths": [2.2, 1, 1, 1, 1],
         "note": "The paper's quality regret, empirical version: Σ max(0, target − accuracy of the chosen model) over all "
                 "questions, i.e. expected correct answers short of the target. LCB's lower values come from random "
                 "use of Gemini and Sonnet, not from learning."},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**One reliable policy, and it overshoots.** Only FT KL-UCB meets 85% in every order, at "
            f"{usd(kl85['cost'])}: {kl85['cost'] / lp85:.1f}× the hindsight optimum ({usd(lp85)}) and "
            f"{kl85['cost'] / gem['cost']:.0%} of Gemini's cost.",
            "**Switching whole models cannot land on an intermediate target.** A fixed-threshold policy uses one model "
            "at a time, so its accuracy ends near Haiku's (81%) or near Gemini's (88%). Targets in between are met "
            f"only by overshooting, or missed: at 82.5% the learning variants keep {min(stay):.0%}–{max(stay):.0%} of "
            "questions on Haiku.",
            "**The bound width is the whole story.** Wide bounds (original, KL with c = 3) keep Haiku too long; a "
            "pessimistic bound (LCB) certifies almost nothing; splitting the data by subject makes every bound wider.",
            f"**Mixing does better.** With a 0.25-point margin, all three primal-dual policies (report 06–08) meet 82.5% "
            f"in every order, and {len(always85)} of them meet 85% in every order, for as little as {usd(min(always85))}.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "Guarantees for these policies are asymptotic. 11,550 questions is shorter than the exploration needed "
            "when a cheap model sits 1–4 points below the target.",
            "Tight FT-UCB, KL-UCB under a cost constraint, LCB and the per-subject split are not covered by the "
            "paper's proof; these are empirical tests.",
            "Prices are fixed at each model's mean recorded charge. One dataset and one price list, so the spread "
            "across orders reflects question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("01-05_Fixed-Threshold_Bandit_Policies.docx",
                "Fixed-threshold bandit routing: FT-UCB and four variants", ONLINE_SUB, blocks,
                header="Reports 01–05 · Fixed-threshold bandit routing")


# ------------------------------------------------------------------ primal-dual family (report 06-08)

PD_POLICIES = (("pd_ucb_k50", "Domain PD-UCB"), ("pd_ts_k50", "Domain PD-TS"),
               ("prior_subject_kinf", "Prior-centred PD-TS"))


def report_primal_dual(on):
    plain = {pid: {t: on.a(pid, t) for t in on.s["targets"]} for pid, _ in PD_POLICIES}
    marg = {pid: {t: on.a(f"{pid}_margin", t) for t in on.s["targets"]} for pid, _ in PD_POLICIES}
    ucb, ts, pr = (marg[p][0.85] for p, _ in PD_POLICIES)
    gem = on.fixed["Gemini"]
    lp825, lp85 = on.oracle("subject", 0.825)["cost"], on.oracle("subject", 0.85)["cost"]
    kl85 = on.a("ft_kl", 0.85)
    plain85 = [plain[p][0.85] for p, _ in PD_POLICIES]
    m825 = [marg[p][0.825]["cost"] for p, _ in PD_POLICIES]
    m85 = [marg[p][0.85]["cost"] for p, _ in PD_POLICIES]
    extra = [marg[p][0.85]["cost"] - plain[p][0.85]["cost"] for p, _ in PD_POLICIES]
    at80 = [x[0.80]["cost"] for d in (plain, marg) for x in d.values()]
    quality = {q["predictor"]: q for q in on.s["predictor_quality"]}
    edges = [r["accuracy"]["Sonnet"] - r["accuracy"]["Gemini"] for r in on.s["subject_accuracy"]]
    hand = on.a("prior_handcrafted_kinf_margin", 0.85)
    k20 = on.a("prior_subject_k20", 0.85)

    rows = []
    for pid, label in PD_POLICIES:
        rows.append([label, *(cell(plain[pid][t]) for t in (0.825, 0.85, 0.89))])
        rows.append([f"{label} + margin", *(cell(marg[pid][t]) for t in (0.825, 0.85, 0.89))])
    kappa_rows = []
    for kappa, label in ((5, "κ = 5"), (20, "κ = 20"), (50, "κ = 50 (main)"), (math.inf, "κ = ∞ (no subjects)")):
        tag = "inf" if math.isinf(kappa) else f"{kappa:g}"
        kappa_rows.append([label, *(cell(on.a(f"{family}_k{tag}", t)) for family in ("pd_ucb", "pd_ts")
                                     for t in (0.825, 0.85))])
    saving = {f: 1 - on.a(f"{f}_k50", 0.85)["cost"] / on.a(f"{f}_kinf", 0.85)["cost"] for f in ("pd_ucb", "pd_ts")}
    variants = [("prior_subject_kinf", "Subject prior, κ = ∞"), ("prior_subject_kinf_margin", "Subject prior, κ = ∞ + margin"),
                ("prior_subject_k20", "Subject prior, κ = 20"), ("prior_handcrafted_kinf", "Handcrafted prior, κ = ∞"),
                ("prior_handcrafted_kinf_margin", "Handcrafted prior, κ = ∞ + margin"),
                ("prior_handcrafted_k20", "Handcrafted prior, κ = 20")]
    vrows = [[label, cell(on.a(p, 0.825)), cell(on.a(p, 0.85))] for p, label in variants]
    qrows = [[name, *(f"{quality[key]['auc'][m]:.3f}" for m in MODELS),
              f"{np.mean(list(quality[key]['brier'].values())):.4f}"]
             for key, name in (("pooled", "Overall accuracy only"), ("subject", "Subject (main)"),
                               ("handcrafted", "Handcrafted features"))]
    sub_auc = list(quality["subject"]["auc"].values())
    hand_auc = list(quality["handcrafted"]["auc"].values())

    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "The three primal-dual policies put a price on accuracy instead of searching for one good-enough model. "
            "They mix cheap and strong models question by question and land almost exactly on any reachable target, "
            f"but without a margin they settle just below it ({pct(min(x['accuracy'] for x in plain85))}–"
            f"{pct(max(x['accuracy'] for x in plain85))} at 85%, never passing). Aiming 0.25 points higher fixes this. "
            f"At 85%, **prior-centred PD-TS meets the target in {pr['passes']}/30 orders for {usd(pr['cost'])}** per "
            f"1,000 questions, {1 - pr['cost'] / gem['cost']:.0%} less than Gemini alone and the cheapest reliable "
            f"online policy; domain PD-TS meets it in {ts['passes']}/30 for {usd(ts['cost'])} and domain PD-UCB in "
            f"{ucb['passes']}/30 for {usd(ucb['cost'])}. The prior-centred policy starts with labelled data from the "
            "other folds; the other two learn from scratch.")},
        {"t": "kpis", "items": [
            {"value": usd(pr["cost"]), "label": f"Prior-centred PD-TS at 85% ({pr['passes']}/30)"},
            {"value": usd(ts["cost"]), "label": f"Domain PD-TS at 85% ({ts['passes']}/30)"},
            {"value": usd(ucb["cost"]), "label": f"Domain PD-UCB at 85% ({ucb['passes']}/30)"},
            {"value": usd(lp85), "label": f"Hindsight optimum at 85% (Gemini alone {usd(gem['cost'])})"},
        ]},
        {"t": "h1", "text": "How the policies work"},
        {"t": "p", "text": (
            "Instead of looking for one model that meets the target, a primal-dual policy treats accuracy as something "
            "it can buy. It keeps a price λ for one unit of accuracy and, for each question, picks the model with the "
            "best trade-off between price and expected correctness θₘ:")},
        {"t": "formula", "text": "choose argminₘ  costₘ / max cost − λₜ · θₘ"},
        {"t": "formula", "text": "λₜ = max(0, Σₛ₌₁ᵗ⁻¹ (target − correctₛ))"},
        {"t": "bullets", "items": [
            "λ rises while running accuracy is below the target and falls when it is above, so strong models are "
            "bought only when needed and models are mixed question by question.",
            "λ is positive only below the target, so the plain policy hovers just under it. The '+ margin' runs aim "
            "0.25 points higher internally and are judged against the real target; the margin was fixed in advance.",
            "The three policies differ only in how they estimate θₘ for the current question:",
        ]},
        {"t": "table", "header": ["Policy", "Accuracy estimate θₘ", "Labels before start"], "rows": [
            ["Domain PD-UCB", "Optimistic: posterior mean + √(0.5 ln t) posterior SDs of m's accuracy in the question's "
                              "subject. Beta prior centred on m's overall accuracy, worth κ = 50 questions.", "None"],
            ["Domain PD-TS", "A posterior draw: overall accuracy p ~ Beta(1 + successes, 1 + failures), then subject "
                             "accuracy θ ~ Beta(κp + s_d, κ(1 − p) + f_d), κ = 50.", "None"],
            ["Prior-centred PD-TS", "m's accuracy in the question's subject on the other four folds, shrunk toward "
                                    "its overall accuracy (20 pseudo-questions); used as is (κ = ∞).",
             "Saved outcomes of the other 80% of questions"],
        ], "widths": [1.3, 3.7, 1.5], "align": ["left", "left", "left"]},
        *online_setup(on),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Policy", "Target 82.5%", "Target 85%", "Target 89%"], "rows": rows,
         "widths": [1.9, 1.45, 1.45, 1.45], "highlight": [1, 3, 5], "size": 17,
         "note": f"{CELL_NOTE} At 80% every variant meets the target in all 30 orders for {usd(min(at80))}–"
                 f"{usd(max(at80))} (Haiku alone: {usd(on.fixed['Haiku']['cost'])}). Hindsight optimum: {usd(lp825)} "
                 f"at 82.5%, {usd(lp85)} at 85%."},
        image(accuracy_by_policy(on, [
            ("Without margin", PD_POLICIES, 0.85),
            ("With 0.25-point margin", [(f"{p}_margin", label) for p, label in PD_POLICIES], 0.85),
        ], "pd_accuracy85", (83.5, 85.8)),
              "Figure 1. Running accuracy at the 85% target, mean over 30 orders. Without a margin all three "
              "converge to just below the target; with it, just above.", 2.15),
        image(mix_by_policy(on, [(f"{p}_margin", label) for p, label in PD_POLICIES], 0.85, "pd_mix85"),
              "Figure 2. Share of each 250-question window sent to each model at the 85% target (with margin). "
              "All three settle into a stable mix of cheap and strong models; the prior-centred policy does not "
              "need Sonnet.", 1.95),
        image(cost_bars(on, {p for p, _ in PD_POLICIES} | {f"{p}_margin" for p, _ in PD_POLICIES}, "pd_compare"),
              "Figure 3. Mean cost of every online policy; blue: the primal-dual policies. Labels: mean accuracy · "
              "orders meeting the target. Vertical line: cheapest per-subject mix chosen in hindsight.", 3.0),
        {"t": "h2", "text": "Sensitivity to κ (domain policies, no margin)"},
        {"t": "table", "header": ["Prior weight", "PD-UCB 82.5%", "PD-UCB 85%", "PD-TS 82.5%", "PD-TS 85%"],
         "rows": kappa_rows, "widths": [1.3, 1.3, 1.3, 1.3, 1.3], "highlight": [2], "size": 15,
         "note": f"{CELL_NOTE} κ = ∞ ignores subjects."},
        {"t": "p", "text": (
            f"Learning subject accuracies (κ = 50) is {saving['pd_ucb']:.0%} (UCB) and {saving['pd_ts']:.0%} (TS) "
            "cheaper at 85% than ignoring subjects (κ = ∞), at the same accuracy. A small κ trusts noisy subject "
            "estimates too early and costs more.")},
        {"t": "h2", "text": "Prior-centred variants and prediction quality"},
        {"t": "table", "header": ["Variant", "Target 82.5%", "Target 85%"], "rows": vrows,
         "widths": [2.4, 1.7, 1.7], "highlight": [1], "note": CELL_NOTE},
        {"t": "table", "header": ["Predictor", *(f"AUC {m}" for m in MODELS), "Brier (mean)"], "rows": qrows,
         "widths": [1.7, 0.9, 0.9, 0.9, 0.9, 1], "highlight": [1],
         "note": "Out-of-fold ability to tell which questions a model gets right (AUC 0.5 = chance). Brier: mean "
                 "squared error of the predicted probability."},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Mixing lands on intermediate targets.** With the margin all three meet 82.5% in every order for "
            f"{usd(min(m825))}–{usd(max(m825))}, a target no fixed-threshold policy learns to meet. At 85% they cost "
            f"{usd(min(m85))}–{usd(max(m85))}, against {usd(kl85['cost'])} for FT KL-UCB, the only fixed-threshold "
            "policy that always meets 85%.",
            f"**The margin is needed.** Plain runs finish {100 * (0.85 - max(x['accuracy'] for x in plain85)):.2f}–"
            f"{100 * (0.85 - min(x['accuracy'] for x in plain85)):.2f} points below 85% on average; the margin costs "
            f"{usd(min(extra))}–{usd(max(extra))} more per 1,000 questions at 85%.",
            f"**Thompson sampling is steadier than UCB.** With the margin, PD-TS meets 85% in {ts['passes']}/30 orders "
            f"(SD {100 * ts['accuracy_sd']:.2f} points) against {ucb['passes']}/30 (SD {100 * ucb['accuracy_sd']:.2f}) "
            "for PD-UCB, at nearly the same cost.",
            f"**Knowing subjects up front helps most.** The prior-centred policy skips the exploration the learners "
            f"pay for ({usd(pr['cost'])} against {usd(ts['cost'])}). "
            + ("It never buys Sonnet" if pr["shares"]["Sonnet"] < 0.0005 else
               f"It buys Sonnet for only {pct(pr['shares']['Sonnet'], 1)} of questions")
            + f": Sonnet beats Gemini in only {sum(e > 0 for e in edges)} of 30 subjects, by at most "
            f"{100 * max(edges):.1f} points, while costing {on.fixed['Sonnet']['cost'] / gem['cost'] - 1:.0%} more. "
            f"Trusting the prior (κ = ∞) beats correcting it online (κ = 20: {usd(k20['cost'])} at 85% without margin), "
            f"and handcrafted features rank questions slightly better (AUC {min(hand_auc):.2f}–{max(hand_auc):.2f} "
            f"against {min(sub_auc):.2f}–{max(sub_auc):.2f}) yet route more expensively ({usd(hand['cost'])}).",
            f"**Still above the hindsight optimum** ({usd(lp85)} at 85%): +{pr['cost'] / lp85 - 1:.0%} for the "
            f"prior-centred policy, +{min(ucb['cost'], ts['cost']) / lp85 - 1:.0%} to "
            f"+{max(ucb['cost'], ts['cost']) / lp85 - 1:.0%} for the two learners.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "89% is unreachable for any policy; all variants miss it.",
            "The prior-centred policy uses the saved outcomes of all four models on the other 80% of questions. A "
            "router in service needs such labelled data before it starts.",
            "The margin and κ values were fixed in advance. One dataset and one price list; the spread reflects "
            "question order only.",
        ]},
        reproduce("python -m bandit.online_all"),
    ]
    return spec("06-08_Primal-Dual_Routing.docx",
                "Primal-dual routing: domain UCB, domain Thompson sampling and prior-centred Thompson sampling",
                ONLINE_SUB, blocks, header="Reports 06–08 · Primal-dual routing")


# ------------------------------------------------------------------ offline directions (reports 9-13)

OFFLINE_SUB = ("Held-out evaluation on the full MMMU test set · 10,861 multiple-choice questions (primary) and 689 "
               "open-ended · 4 models · offline replay of result_all.csv")
MC = "multiple_choice"
GOALS4 = (0.85, 0.88, 0.90, 0.92)
LR = "Logistic regression | All listed features | penalty"
GB = "Gradient boosting | All listed features | penalty"
SUBJECT = "Train-fold subject router"
CASCADE = "Validation-selected cascade (Haiku + Luna first)"
STOP = "Learned stop (extension)"
CAMVO = ("Agreement-only CaMVo", "Label-calibrated CaMVo", "CaMVo + contextual reliability",
         "CaMVo + correlation-aware confidence")
RESULT_HEADER = ["Policy", "Val. met", "Accuracy", "Δ accuracy vs Gemini, pp [95% CI]", "USD / 1k",
                 "Δ USD / 1k vs Gemini [95% CI]", "Calls"]
RESULT_WIDTHS = [2.35, 0.55, 0.7, 1.5, 0.6, 1.4, 0.45]
RESULT_ALIGN = ["left", "center", "right", "right", "right", "right", "right"]
CI_NOTE = ("10,861 multiple-choice questions, each scored once on its test fold. Δ: paired difference from fixed "
           "Gemini on the same questions; brackets: 95% paired bootstrap interval over question IDs (2,000 "
           "resamples). Val. met: folds (of 5) whose validation fold reached the goal. Calls: models asked per "
           "question.")


def ci_pp(a):
    lo, hi = a["accuracy_interval"]
    return f"{100 * a['delta_accuracy']:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]"


def ci_usd(a):
    lo, hi = a["cost_interval"]
    return f"{a['delta_cost']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def val_met(row):
    flags = [x["validation_feasible"] for x in row["settings"] or [] if "validation_feasible" in x]
    return f"{sum(flags)}/{len(flags)}" if flags else "–"


def share(x):
    return "0" if x == 0 else "<1" if x < 0.005 else f"{100 * x:.0f}"


def result_row(d, method, goal=None, name=None, subset=MC):
    row = d.row(method, goal)
    a = row[subset]
    return [name or method, val_met(row), pct(a["accuracy"]), ci_pp(a), usd(a["cost"]), ci_usd(a), f"{a['calls']:.2f}"]


def gemini_row(d, subset=MC):
    a = d.r("Fixed Gemini", None, subset)
    return ["Fixed Gemini (reference)", "–", pct(a["accuracy"]), "0", usd(a["cost"]), "0", "1.00"]


def oracle_row(d, subset=MC):
    return ["Question-level oracle (unattainable)", "–", pct(d.s["oracle"][subset]), "–", "–", "–", "–"]


def result_table(rows, note=CI_NOTE, highlight=(), header=None):
    return {"t": "table", "header": header or RESULT_HEADER, "rows": rows, "widths": RESULT_WIDTHS,
            "align": RESULT_ALIGN, "size": 15, "highlight": list(highlight), "note": note}


def open_table(d, items, note):
    rows = [gemini_row(d, "open")] + [result_row(d, m, g, name, "open") for name, m, g in items]
    return result_table(rows, note=(
        f"{count(d.s['open'])} open-ended questions; answers count as equal when their normalised strings match. "
        f"Δ and intervals as above, against Gemini on the same open-ended questions. {note}").strip())


def selection_table(d, items, note=""):
    rows = []
    for name, m, g in items:
        a = d.r(m, g)
        rows.append([name, *(share(a["query_rates"][x]) for x in MODELS), f"{a['calls']:.2f}",
                     f"{a['rescued']:.0f}", pct(a["rescue_recall"], 1), f"{a['lost']:.0f}"])
    pool = d.r("Fixed Gemini")["rescue_pool"]
    return {"t": "table", "header": ["Policy", *(f"{m} %" for m in MODELS), "Calls", f"Rescued (of {pool})",
                                     "Rescue recall", "Lost"],
            "rows": rows, "widths": [2.35, 0.55, 0.55, 0.6, 0.6, 0.5, 0.8, 0.7, 0.5], "size": 15,
            "note": ("Model columns: share of multiple-choice questions on which the policy asked that model. Rescued: "
                     f"rescue cases (Gemini wrong, another model right; {pool} in all) that the policy answers "
                     "correctly. Lost: questions Gemini answers correctly but the policy does not. Accuracy minus "
                     f"Gemini's accuracy = (rescued − lost) / {count(d.s['multiple_choice'])}. " + note).strip()}


def recorded_range(d, items):
    shifts = [d.r(m, g)["recorded_cost"] / d.r(m, g)["cost"] - 1 for m, g in items]
    return min(shifts), max(shifts)


def limitation_bullets(d, extra=()):
    pool = d.r("Fixed Gemini")["rescue_pool"]
    return [
        f"**Manual audit not yet done.** The plan asks for a manual check of the Gemini rescue questions and of "
        f"ambiguous open-ended labels. On the full dataset these are the {pool} multiple-choice rescue cases and "
        f"{count(d.s['review_flags'])} saved answers flagged for review (all open-ended answers and answers not "
        "parsed from an answer tag). A grading error there changes rescue counts directly.",
        "**Split.** Five-fold cross-fitting replaces the plan's single 1,800/600/600 split, with the same 60/20/20 "
        "proportions and the same rule that validation selects and test scores once (see the protocol).",
        *extra,
        "One dataset and one price list; the saved answers are one sample per model and question.",
    ]


def offline_setup(d, extra):
    s = d.s
    fixed = {m: d.r(f"Fixed {m}") for m in MODELS}
    opened = {m: d.r(f"Fixed {m}", None, "open") for m in MODELS}
    subject, subject_open = d.r(SUBJECT), d.r(SUBJECT, None, "open")
    pool = fixed["Gemini"]["rescue_pool"]
    rows = [[m, pct(fixed[m]["accuracy"]), pct(opened[m]["accuracy"]), usd(fixed[m]["cost"]),
             f"${fixed[m]['cost'] / 1000:.5f}"] for m in MODELS]
    rows.append(["Best model per subject (training folds only)", pct(subject["accuracy"]),
                 pct(subject_open["accuracy"]), usd(subject["cost"]), f"${subject['cost'] / 1000:.5f}"])
    rows.append(["Question-level oracle (unattainable reference)", pct(s["oracle"][MC]), pct(s["oracle"]["open"]),
                 "–", "–"])
    return [
        {"t": "h1", "text": "Data and evaluation protocol"},
        {"t": "p", "text": (
            "**Data.** The plan was written for a 3,000-question sample. At the supervisor's request the study was "
            f"extended to the full MMMU test set: {count(s['questions'])} questions, {count(s['multiple_choice'])} "
            f"multiple-choice and {count(s['open'])} open-ended, with one saved answer per question from each of four "
            f"models in result_all.csv ({count(s['saved_answers'])} answers, option-aware grading). As the plan asks, "
            "the main results use the multiple-choice questions; open-ended questions are reported separately, "
            "because string matching makes their votes less reliable.")},
        {"t": "p", "text": (
            "**Held-out split.** The questions are divided once into five folds, stratified by subject and question "
            "format; every question ID's fold is saved in artifacts/full_mmmu/folds.csv. For test fold k, fold k+1 "
            "is the validation fold and the other three are training folds, the plan's 60/20/20 proportions. "
            "Training folds fit predictors, reliabilities and vote weights. The validation fold alone selects every "
            "setting: the cheapest setting whose validation accuracy on multiple-choice questions reaches the goal, "
            "or the most accurate one if none does. The locked setting is refitted on all four non-test folds and "
            "run once on the test fold. Each question is a test question exactly once, so every result is held-out "
            "on all 10,861 multiple-choice questions instead of 600, and no method or setting was chosen from test "
            f"accuracy. {extra}")},
        {"t": "p", "text": (
            "**Hidden answers.** A policy receives only a question index and an ask function. ask(m) reveals model m's "
            "saved answer and records the query; reference answers and correctness labels are never passed to a "
            "policy. The replay rejects any returned answer that was not queried, and the network is disabled "
            f"({s['network_attempts']} connections). The unit test bandit/tests/test_hidden_labels.py runs the cascade "
            "and CaMVo on a data object that fails on any label access, and checks that two datasets with opposite "
            "labels give identical decisions. Labels are used only by the scorer and, where stated, to fit on "
            "training folds.")},
        {"t": "p", "text": (
            "**Invalid answers.** A request error, a blank reply or a multiple-choice answer outside the listed options "
            "is an empty vote, an abstention: votes and CaMVo ignore it, the cascade escalates to the next model, and "
            "an empty final answer is scored wrong.")},
        {"t": "p", "text": (
            "**Cost convention.** Each model has one fixed price, its mean recorded charge per question; a policy pays "
            "for the models it actually queries. Prompt-specific recorded charges are reported as a sensitivity "
            "check. **Uncertainty:** paired differences from fixed Gemini on the same questions, with 95% bootstrap "
            f"intervals over question IDs. **Rescue cases:** the {pool} multiple-choice questions that Gemini gets "
            f"wrong and at least one other model gets right; rescue recall = rescued / {pool}.")},
        {"t": "table", "header": ["Baseline", "Accuracy (multiple-choice)", "Accuracy (open-ended)", "USD / 1k",
                                  "USD / question"], "rows": rows,
         "widths": [2.6, 1.15, 1.15, 0.8, 0.95], "size": 16,
         "note": "Models in ascending price. The oracle counts a question as right if any model is right."},
    ]


# ------------------------------------------------------------------ report 09

def frontier_chart(d1):
    s = d1.s
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for key, color, label in ((LR, HIGHLIGHT, "Logistic regression"), (GB, SECOND, "Gradient boosting")):
        curve = np.array(s["curves"][key])
        ax.plot(curve[:, 0], 100 * curve[:, 1], color=color, linewidth=1.4, label=f"{label}, as λ varies")
        pts = [d1.r(key, g) for g in DIRECTION_GOALS]
        ax.scatter([p["cost"] for p in pts], [100 * p["accuracy"] for p in pts], s=30, color=color,
                   edgecolor="white", linewidth=0.8, zorder=4)
    for g, off in zip(DIRECTION_GOALS, ((8, -9), (8, -9), (-6, 6))):
        p = d1.r(LR, g)
        ax.annotate(f"goal {tl(g)}", (p["cost"], 100 * p["accuracy"]), xytext=off, textcoords="offset points",
                    fontsize=6.5, color=HIGHLIGHT, ha="left" if off[0] > 0 else "right")
    offsets = {"Haiku": (-6, 4), "Luna": (6, -6), "Gemini": (6, 2), "Sonnet": (6, -3)}
    for m in MODELS:
        r = d1.r(f"Fixed {m}")
        ax.scatter(r["cost"], 100 * r["accuracy"], s=26, color=INK, zorder=3)
        ax.annotate(m, (r["cost"], 100 * r["accuracy"]), xytext=offsets[m], textcoords="offset points", fontsize=7,
                    ha="right" if offsets[m][0] < 0 else "left")
    sub = d1.r(SUBJECT)
    ax.scatter(sub["cost"], 100 * sub["accuracy"], s=30, marker="s", facecolor="white", edgecolor=INK, zorder=3)
    ax.annotate("Best model per subject", (sub["cost"], 100 * sub["accuracy"]), xytext=(6, -9),
                textcoords="offset points", fontsize=7)
    ax.axhline(100 * d1.r("Fixed Gemini")["accuracy"], color=MUTED, linewidth=0.7, linestyle=":")
    ax.text(0.2, 100 * s["oracle"][MC] - 0.55, f"Oracle {pct(s['oracle'][MC])}", fontsize=6.5, color=MUTED)
    ax.axhline(100 * s["oracle"][MC], color=MUTED, linewidth=0.7, linestyle="--")
    ax.set_xlim(0, 5.2)
    ax.set_ylim(81, 95.2)
    ax.set_xlabel("USD per 1,000 questions")
    ax.set_ylabel("Accuracy, multiple-choice (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save(fig, "09_frontier")


def name_of(method, g):
    return f"{'logistic regression' if method == LR else 'gradient boosting'} at the {tl(g)} goal"


def both(first, second):
    return f"{first} folds each" if first == second else f"{first} and {second} folds"


def report_contextual(d1):
    s = d1.s
    goals = DIRECTION_GOALS
    gem = d1.r("Fixed Gemini")
    lr = {g: d1.r(LR, g) for g in goals}
    gb = {g: d1.r(GB, g) for g in goals}
    subj = d1.r(SUBJECT)
    pool = gem["rescue_pool"]
    variants = sorted({row["method"] for row in s["rows"] if " | " in row["method"]})
    quality = {(q["model"], q["features"]): q for q in s["quality"]}
    aucs = [v for q in s["quality"] for v in q["auc"].values()]
    rescue_auc = [q["rescue_auc"] for q in s["quality"]]
    accs = {g: [d1.r(v, g)["accuracy"] for v in variants] for g in goals}
    lo, hi = recorded_range(d1, [(m, g) for m in (LR, GB) for g in goals])
    gem_rec = gem["recorded_cost"] / gem["cost"] - 1
    a88, a90 = lr[0.88], lr[0.9]
    away = 1 - a88["query_rates"]["Gemini"]
    chance = [d1.r(f"Fixed {m}")["rescue_precision"] for m in ("Haiku", "Luna", "Sonnet")]

    closest = max(((name_of(m, g), d1.r(m, g)) for m in (LR, GB) for g in goals),
                  key=lambda x: x[1]["delta_accuracy"])

    def name(method, g):
        return f"{'Logistic regression' if method == LR else 'Gradient boosting'} router, goal {tl(g)}"

    routers = [(name(m, g), m, g) for m in (LR, GB) for g in goals]
    rows = [gemini_row(d1), result_row(d1, SUBJECT, name="Best model per subject (training folds)"),
            *(result_row(d1, m, g, label) for label, m, g in routers),
            *(result_row(d1, f"Fixed {m}", name=f"Fixed {m}") for m in ("Sonnet", "Haiku", "Luna")), oracle_row(d1)]
    variant_rows = [[v.replace(" | ", ", "), *(f"{pct(d1.r(v, g)['accuracy'])} · {usd(d1.r(v, g)['cost'])} · "
                                              f"{val_met(d1.row(v, g))}" for g in goals)] for v in variants]
    qrows = [[f"{m}, {f}", *(f"{quality[m, f]['auc'][x]:.3f}" for x in MODELS), f"{quality[m, f]['rescue_auc']:.2f}"]
             for (m, f) in quality]
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "As the plan specifies, the primary router is logistic regression on the listed pre-query features with "
            "the cost-penalty rule; gradient boosting is the second baseline. On the 10,861 held-out multiple-choice "
            "questions the router trades accuracy for cost along a smooth curve, but it is never more accurate than "
            f"fixed Gemini ({pct(gem['accuracy'])}, {usd(gem['cost'])} per 1,000 questions): every paired interval "
            f"lies below zero. Aimed at 88% it gives **{pct(a88['accuracy'])} for {usd(a88['cost'])}** "
            f"({pp(a88['delta_accuracy'])}, {1 - a88['cost'] / gem['cost']:.0%} cheaper); aimed at 90% "
            f"**{pct(a90['accuracy'])} for {usd(a90['cost'])}** ({pp(a90['delta_accuracy'])}, "
            f"{1 - a90['cost'] / gem['cost']:.0%} cheaper), a goal met on validation in only {val_met(d1.row(LR, 0.9))} "
            f"folds. The predictors barely find Gemini's {pool} rescue cases: rescue recall is "
            f"{pct(a88['rescue_recall'], 0)} at the 88% goal, and only {pct(a88['rescue_precision'], 1)} of the "
            "questions sent away from Gemini are rescues.")},
        {"t": "kpis", "items": [
            {"value": pct(a88["accuracy"]), "label": f"Logistic regression, goal 88% ({usd(a88['cost'])})"},
            {"value": pct(a90["accuracy"]), "label": f"Logistic regression, goal 90% ({usd(a90['cost'])})"},
            {"value": pp(a90["delta_accuracy"]), "label": "vs fixed Gemini at goal 90% (95% CI "
             f"{100 * a90['accuracy_interval'][0]:+.2f} to {100 * a90['accuracy_interval'][1]:+.2f})"},
            {"value": pct(a88["rescue_recall"], 0), "label": f"Rescue recall at goal 88% (precision "
             f"{pct(a88['rescue_precision'], 1)})"},
        ]},
        {"t": "h1", "text": "How the router works"},
        {"t": "p", "text": (
            "For each model the router trains a classifier on the training folds that predicts P(model m answers "
            "question q correctly) from features known before any model is called; probabilities are calibrated with "
            "a sigmoid (3-fold). The router then asks exactly one model per question:")},
        {"t": "formula", "text": "Penalty rule (primary):   choose argmaxₘ  P(q, m) − λ · costₘ / max cost"},
        {"t": "formula", "text": "Threshold rule:   choose the cheapest m with P(q, m) ≥ s, else the most likely m"},
        {"t": "bullets", "items": [
            "λ (161 values) or s (52 values) is chosen on the validation fold as the cheapest value whose validation "
            "accuracy reaches the goal (85%, 88% or 90%).",
            "**Estimators:** L2 logistic regression (first baseline) and small gradient-boosted trees (80 "
            "iterations, 8 leaves; second baseline).",
            "**Listed features (primary):** subject; number of images; prompt length; numbers of equations, numbers "
            "and answer choices; images in the options; input tokens per model; mean and longest option length; "
            "mention of a table; total image megapixels and largest image side. OCR-text length is not used: it "
            "cannot be recovered offline.",
            "**Ablations (appendix):** a smaller earlier feature set, the listed features plus a 32-dimension "
            "TF-IDF/SVD text embedding fitted on the training folds, and the threshold rule: 12 variants in all.",
        ]},
        *offline_setup(d1, "Router goals: 85%, 88% and 90%."),
        {"t": "h1", "text": "Results on multiple-choice questions"},
        result_table(rows, highlight=(3, 4)),
        image(frontier_chart(d1), "Figure 1. Accuracy–cost frontier of the two routers as the penalty λ varies "
              "(out-of-fold predictions on the 10,861 multiple-choice questions; descriptive only, not used to "
              "choose λ). Dots on the curves: the locked test results at the 85%, 88% and 90% goals. Dotted line: "
              "fixed Gemini; dashed line: oracle.", 3.05),
        {"t": "h2", "text": "Which models the router picks, and whom it rescues"},
        selection_table(d1, routers + [("Best model per subject", SUBJECT, None)]),
        {"t": "p", "text": (
            f"At the 88% goal the logistic router sends {pct(away, 0)} of questions away from Gemini. It recovers "
            f"{a88['rescued']:.0f} rescue cases there but loses {a88['lost']:.0f} questions Gemini had right; the net, "
            f"{a88['rescued'] - a88['lost']:+.0f} questions, is exactly its {pp(a88['delta_accuracy'])} gap. Rescue "
            f"precision (rescues among questions sent elsewhere) is {pct(a88['rescue_precision'], 1)} for logistic "
            f"regression and {pct(gb[0.88]['rescue_precision'], 1)} for gradient boosting, below the "
            f"{pct(min(chance), 1)}–{pct(max(chance), 1)} obtained by sending every question to Haiku, Luna or Sonnet: "
            "the router moves the easy questions, on which Gemini is rarely wrong.")},
        {"t": "h2", "text": "How well the correctness predictors rank questions"},
        {"t": "table", "header": ["Estimator, features", *(f"AUC {m}" for m in MODELS), "Rescue AUC"],
         "rows": qrows, "widths": [2.8, 0.8, 0.8, 0.8, 0.8, 0.9], "size": 15,
         "note": f"Out-of-fold, multiple-choice questions. AUC 0.5 = chance. Rescue AUC: how well the predicted "
                 f"advantage of the best other model over Gemini ranks the {pool} rescue cases."},
        {"t": "h2", "text": "Open-ended questions"},
        open_table(d1, [(label, m, g) for label, m, g in routers if g != 0.85] +
                   [("Best model per subject", SUBJECT, None), ("Fixed Sonnet", "Fixed Sonnet", None)],
                   "Settings locked on multiple-choice validation."),
        {"t": "h2", "text": "Sensitivity to the cost convention"},
        {"t": "p", "text": (
            f"With prompt-specific recorded charges instead of fixed mean prices, the routers' costs change by "
            f"{100 * lo:+.0f}% to {100 * hi:+.0f}% and Gemini's by {100 * gem_rec:+.0f}%. No comparison changes sign. "
            "The few queried answers without a recorded charge count as zero.")},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**No accuracy gain over Gemini.** At every goal both routers are below fixed Gemini, with the whole "
            f"95% interval below zero; the closest is {closest[0]} ({ci_pp(closest[1])} pp).",
            f"**Real savings, paid in accuracy.** Aimed at 88%, logistic regression saves "
            f"{1 - a88['cost'] / gem['cost']:.0%} of Gemini's cost for {100 * -a88['delta_accuracy']:.1f} points; "
            f"aimed at 90%, {1 - a90['cost'] / gem['cost']:.0%} for {100 * -a90['delta_accuracy']:.2f} points.",
            f"**Goals.** The 85% and 88% goals are met on validation in "
            f"{both(val_met(d1.row(LR, 0.85)), val_met(d1.row(LR, 0.88)))} and land close on test "
            f"({pct(lr[0.85]['accuracy'])}, {pct(a88['accuracy'])}); 90% is met on validation in "
            f"{val_met(d1.row(LR, 0.9))} folds and on test by none of the 12 variants (best {pct(max(accs[0.9]))}).",
            f"**Why: the features do not predict Gemini's mistakes.** Correctness AUCs are {min(aucs):.2f}–"
            f"{max(aucs):.2f} and rescue AUC {min(rescue_auc):.2f}–{max(rescue_auc):.2f}, at or below chance. Each "
            "question moved away from Gemini is more often a loss than a rescue.",
            f"**Topic-only routing is no better.** The best model per subject (training folds) picks Gemini on "
            f"{pct(subj['query_rates']['Gemini'], 0)} of questions: {pct(subj['accuracy'])} ({ci_pp(subj)} pp) "
            f"for {usd(subj['cost'])}.",
            f"**Model and features matter little.** Gradient boosting is within "
            f"{100 * max(abs(gb[g]['accuracy'] - lr[g]['accuracy']) for g in goals):.2f} points of logistic regression "
            f"at every goal, and the 12 variants span at most {100 * max(max(v) - min(v) for v in accs.values()):.1f} "
            "points at any goal (appendix).",
        ]},
        {"t": "h1", "text": "Limitations"},
        {"t": "bullets", "items": limitation_bullets(d1, (
            "Input-token counts come from the saved responses; they are fixed by the prompt and so known before a "
            "call, but are computed by each provider's tokenizer.",
        ))},
        {"t": "h1", "text": "Appendix: all 12 router variants"},
        {"t": "table", "header": ["Estimator, features, rule", *(f"Goal {tl(g)}" for g in goals)],
         "rows": variant_rows, "widths": [3.0, 1.35, 1.35, 1.35], "size": 15,
         "note": "Each cell: multiple-choice accuracy · USD per 1,000 questions · validation folds meeting the goal. "
                 "Shown for completeness: no variant was chosen from this table; the primary router was fixed in "
                 "advance by the plan."},
        reproduce("python -m bandit.direction_trials 1 --output-dir bandit/output/final/directions"),
    ]
    return spec("09_Contextual_Router.docx", "Contextual router (Direction 1)", OFFLINE_SUB, blocks,
                header="Report 09 · Contextual router (Direction 1)")


# ------------------------------------------------------------------ reports 10-12

def span(values):
    lo, hi = min(values), max(values)
    return f"{lo:g}" if lo == hi else f"{lo:.2f}–{hi:.2f}"


def report_multi(d2, d3):
    s = d2.s
    gem = d2.r("Fixed Gemini")
    three, four = d2.r("Fixed three-model vote"), d2.r("Four-model weighted vote")
    casc = d2.r(CASCADE)
    ls = {g: d2.r(STOP, g) for g in DIRECTION_GOALS}
    cond = s["conditional"]
    ind = d3.s["independence"]
    ratios = [x["all_wrong_observed"] / x["all_wrong_independent"] for x in ind]
    corr = s["error_correlation"]
    pairs = (("Haiku", "Luna", "Gemini"), ("Haiku", "Gemini", "Luna"), ("Luna", "Gemini", "Haiku"))
    endings = ("Gemini fallback", "Sonnet tie-break")
    cascades = [(f"{a} + {b}, then {c}; {e}", f"{a} + {b} first, then {c}; {e}") for a, b, c in pairs
                for e in endings]
    tie = d2.r(cascades[1][0])
    gemini_first = [d2.r(m)["cost"] for m, _ in cascades if "Gemini first" in m or "+ Gemini" in m]
    hurt = ", ".join(f"{x['subject'].replace('_', ' ')} ({x['gained'] - x['lost']:+d})" for x in s["by_subject"][:3])
    thresholds = {g: [x["threshold"] for x in d2.row(STOP, g)["settings"]] for g in DIRECTION_GOALS}
    chosen = d2.row(CASCADE)["settings"]
    endings_chosen = sorted({x["ending"] for x in chosen})
    weights_chosen = sorted({x["tie_break_weights"] for x in chosen})
    v_acc = [x["validation"]["accuracy"] for x in chosen]
    v_cost = [x["validation"]["cost"] for x in chosen]
    a90 = ls[0.9]
    extra = a90["escalation"] - casc["escalation"]
    trusted_wrongly = (a90["false_escalation"] * a90["escalation"]
                       - casc["false_escalation"] * casc["escalation"]) / extra
    haiku_rec, luna_rec = d2.r("Fixed Haiku")["recorded_cost"], d2.r("Fixed Luna")["recorded_cost"]
    escalated_charge = (casc["recorded_cost"] - haiku_rec - luna_rec) / casc["query_rates"]["Gemini"]
    gem_rec = gem["recorded_cost"]
    vote_gap = max(abs(v["recorded_cost"] / v["cost"] - 1) for v in (three, four))
    vote_gap = math.ceil(100 * vote_gap) / 100

    agreement_rows = [[x["models"], pct(x["agreement"], 1), count(x["agreements"]), pct(x["accuracy_when_agree"], 1)]
                      for x in s["agreement"]]
    cascade_rows = []
    for method, label in cascades:
        a = d2.r(method)
        cascade_rows.append([label, pct(a["accuracy"]), ci_pp(a), usd(a["cost"]), f"{a['calls']:.2f}",
                             pct(a["query_rates"]["Gemini"], 1), pct(a["query_rates"]["Sonnet"], 1),
                             pct(a["escalation"], 1), pct(a["false_escalation"], 0)])
    comparison = [
        gemini_row(d2), result_row(d2, SUBJECT, name="Best model per subject (training folds)"),
        result_row(d2, "Fixed three-model vote", name="Three-model vote (Haiku, Luna, Gemini)"),
        result_row(d2, "Four-model weighted vote", name="Four-model weighted plurality"),
        result_row(d2, CASCADE, name="Agreement cascade (Haiku + Luna first)"),
        *(result_row(d2, STOP, g, f"Learned-stop cascade, goal {tl(g)} (extension)") for g in DIRECTION_GOALS),
        *(result_row(d2, f"Fixed {m}", name=f"Fixed {m}") for m in ("Sonnet", "Haiku", "Luna")), oracle_row(d2),
    ]
    irows = [[x["models"], pct(x["majority_right_independent"]), pct(x["majority_right_observed"]),
              pct(x["all_wrong_independent"]), pct(x["all_wrong_observed"])] for x in ind]
    lrows = [[tl(g), span(thresholds[g]), val_met(d2.row(STOP, g)),
              pct(ls[g]["accuracy"]), ci_pp(ls[g]), usd(ls[g]["cost"]), usd(ls[g]["recorded_cost"]),
              pct(ls[g]["escalation"], 1), pct(ls[g]["false_escalation"], 0)] for g in DIRECTION_GOALS]

    # Cost-accuracy map: single models, votes, cascades and the learned-stop path (multiple-choice).
    vote_color, cascade_color, stop_color = FAMILY_COLORS[1], FAMILY_COLORS[0], FAMILY_COLORS[2]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    offsets = {"Haiku": (6, -3), "Luna": (6, -6), "Gemini": (6, 2), "Sonnet": (6, -3)}
    for m in MODELS:
        r = d2.r(f"Fixed {m}")
        ax.scatter(r["cost"], 100 * r["accuracy"], s=32, color=INK, zorder=3)
        ax.annotate(m, (r["cost"], 100 * r["accuracy"]), xytext=offsets[m], textcoords="offset points", fontsize=7)
    for method, label, off in (("Fixed three-model vote", "Three-model vote", (5, 5)),
                               ("Four-model weighted vote", "Four-model weighted plurality", (-6, -11))):
        r = d2.r(method)
        ax.scatter(r["cost"], 100 * r["accuracy"], s=40, color=vote_color, edgecolor="white", linewidth=1, zorder=4)
        ax.annotate(label, (r["cost"], 100 * r["accuracy"]), xytext=off, textcoords="offset points", fontsize=7,
                    ha="right" if off[0] < 0 else "left")
    xs = [d2.r(m)["cost"] for m, _ in cascades]
    ys = [100 * d2.r(m)["accuracy"] for m, _ in cascades]
    ax.scatter(xs, ys, s=30, color=cascade_color, edgecolor="white", linewidth=1, zorder=4)
    ax.annotate("Agreement cascade", (casc["cost"], 100 * casc["accuracy"]), xytext=(6, -10),
                textcoords="offset points", fontsize=7)
    path = [(casc["cost"], casc["accuracy"])] + [(ls[g]["cost"], ls[g]["accuracy"]) for g in DIRECTION_GOALS]
    ax.plot([p[0] for p in path], [100 * p[1] for p in path], color=stop_color, linewidth=1.4, marker="o",
            markersize=4.5, zorder=4)
    ax.annotate("Learned stop, goal 90%", (a90["cost"], 100 * a90["accuracy"]), xytext=(-6, 6),
                textcoords="offset points", fontsize=7, ha="right")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=6) for c in
               (vote_color, cascade_color, stop_color, INK)]
    ax.legend(handles, ["Fixed votes", "Cascades (3 starting pairs × 2 endings)", "Learned stop (goals 85 → 90%)",
                        "Single models"], loc="lower right")
    ax.set_xlabel("USD per 1,000 questions")
    ax.set_ylabel("Accuracy, multiple-choice (%)")
    ax.set_ylim(80.5, 91)
    fig.tight_layout()
    chart = save(fig, "multi_map")

    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "On the 10,861 held-out multiple-choice questions, asking more than one model never beats fixed Gemini "
            f"({pct(gem['accuracy'])}, {usd(gem['cost'])} per 1,000 questions). The planned **Haiku + Luna cascade** "
            f"gives **{pct(casc['accuracy'])} for {usd(casc['cost'])}** ({ci_pp(casc)} pp, "
            f"{1 - casc['cost'] / gem['cost']:.0%} cheaper): it escalates {pct(casc['escalation'], 1)} of questions to "
            f"Gemini, far below the {pct(s['break_even_escalation'], 1)} break-even, and returns exactly the "
            f"three-model vote's answers at {casc['cost'] / three['cost']:.0%} of its cost. The four-model weighted "
            f"plurality reaches {pct(four['accuracy'])} for {usd(four['cost'])}. Errors are strongly correlated: "
            f"three models are all wrong {min(ratios):.0f}–{max(ratios):.0f} times more often than independence "
            f"predicts, so agreement is often confidently wrong. A learned stopping rule (extension) aimed at 90% "
            f"reaches {pct(a90['accuracy'])} for {usd(a90['cost'])}, statistically tied with Gemini "
            f"({ci_pp(a90)} pp), but with recorded charges its saving shrinks to "
            f"{1 - a90['recorded_cost'] / gem_rec:.0%}.")},
        {"t": "kpis", "items": [
            {"value": pct(casc["accuracy"]), "label": f"Haiku + Luna cascade ({usd(casc['cost'])})"},
            {"value": pct(casc["escalation"], 1), "label": f"Escalated to Gemini (break-even "
             f"{pct(s['break_even_escalation'], 1)})"},
            {"value": pct(four["accuracy"]), "label": f"Four-model weighted plurality ({usd(four['cost'])})"},
            {"value": pct(cond["accuracy_when_agree"], 1), "label": f"Accuracy when Haiku and Luna agree "
             f"({pct(cond['agreement_rate'], 0)} of questions)"},
        ]},
        {"t": "h1", "text": "How the policies work"},
        {"t": "p", "text": (
            "The policies may ask several models about the same question and return one of their answers. They see "
            "only the saved answers of the models they ask, and they pay only for those models.")},
        {"t": "bullets", "items": [
            "**Agreement cascade (the plan's initial cascade).** 1) Ask Haiku and Luna. 2) If they give the same valid "
            "answer, return it. 3) If they disagree or either answer is invalid, ask Gemini. 4) If Gemini agrees with "
            "one of them, return that two-to-one majority. 5) If all three differ, either return Gemini's answer "
            "(Gemini fallback) or ask Sonnet and return the weighted plurality (Sonnet tie-break).",
            "**Alternative starting pairs.** The same rule starting from Haiku + Gemini or Luna + Gemini.",
            "**Three-model vote.** Ask Haiku, Luna and Gemini on every question; plurality answer, ties to the "
            "model with the highest training-fold accuracy.",
            "**Four-model weighted plurality.** Ask all four; each vote weighted by its model's training-fold "
            "accuracy; the same predefined tie-break order.",
            "**Learned-stop cascade (extension, not in the plan).** As the agreement cascade, but a Haiku–Luna "
            "agreement stops the cascade only when a classifier trusts it; otherwise Gemini is asked and decides.",
        ]},
        *offline_setup(d2, "For the cascade, validation selects the ending and the tie-break weights; for the "
                           "learned stop, the threshold for each goal. The votes need no tuning."),
        {"t": "h1", "text": "Agreement between models"},
        {"t": "table", "header": ["Models", "All give the same answer", "Questions", "Accuracy when they agree"],
         "rows": agreement_rows, "widths": [2.6, 1.4, 1.0, 1.5], "size": 15, "highlight": [2],
         "note": "Every pair and every three-model subset, on the 10,861 multiple-choice questions; an empty "
                 "(invalid) answer never counts as agreement."},
        {"t": "p", "text": (
            f"Haiku and Luna agree on {pct(cond['agreement_rate'], 1)} of questions and are then right "
            f"{pct(cond['accuracy_when_agree'], 1)} of the time, while Gemini is right on "
            f"{pct(cond['gemini_when_agree'], 1)} of the same questions. When they disagree Gemini is right on "
            f"{pct(cond['gemini_when_disagree'], 1)}. Stopping on agreement therefore loses {count(cond['lost'])} "
            f"questions (pair wrong, Gemini right) and gains {count(cond['gained'])} (pair right, Gemini wrong); the "
            f"largest net losses are in {hurt}.")},
        {"t": "h1", "text": "Cascade results"},
        {"t": "p", "text": (
            f"**Validation.** In every fold, validation chose the {' / '.join(endings_chosen)} ending with "
            f"{' / '.join(weights_chosen)} tie-break weights. The chosen cascade scored {pct(min(v_acc), 1)}–"
            f"{pct(max(v_acc), 1)} on the five validation folds at {usd(min(v_cost))}–{usd(max(v_cost))} per 1,000 "
            "questions.")},
        {"t": "table", "header": ["Starting pair, then; ending", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k",
                                  "Calls", "Gemini asked", "Sonnet asked", "Escalated", "Escalated, pair had it"],
         "rows": cascade_rows, "widths": [2.35, 0.65, 1.35, 0.55, 0.45, 0.6, 0.6, 0.65, 0.75], "size": 15,
         "highlight": [0],
         "note": "Test folds, multiple-choice questions. Escalated: a third model was asked. Last column: escalated "
                 "questions on which one of the first two models was already right; after a disagreement the "
                 "cascade cannot know which one, so only escalated agreements could have been avoided."},
        {"t": "p", "text": (
            f"**Starting pair.** All three starting pairs return identical answers (a two-of-three majority does not "
            f"depend on the order of asking), so the cheap pair first is strictly best: pairs that include Gemini "
            f"cost {usd(min(gemini_first))}–{usd(max(gemini_first))}. **Ending.** The Sonnet tie-break asks Sonnet on "
            f"{pct(tie['query_rates']['Sonnet'], 1)} of questions and lowers accuracy to {pct(tie['accuracy'])}, so "
            "validation rejects it.")},
        {"t": "p", "text": (
            f"**Break-even.** The Haiku + Luna pair costs {usd(s['pair_cost'])} per 1,000 questions "
            f"(${s['pair_cost'] / 1000:.6f} per question; the plan estimated $0.000802 on the 3,000-question sample). "
            f"The cascade stays cheaper than fixed Gemini while fewer than {pct(s['break_even_escalation'], 1)} of "
            f"questions are escalated (plan: about 72.5%); it escalates {pct(casc['escalation'], 1)}.")},
        {"t": "h1", "text": "Comparison with votes and baselines"},
        result_table(comparison, highlight=(4,)),
        image(chart, "Figure 1. Accuracy against cost on multiple-choice questions. Raising the learned-stop goal "
                     "moves the cascade toward fixed Gemini; no multi-model policy rises above Gemini.", 2.95),
        {"t": "h2", "text": "Which models are asked, and whom the policies rescue"},
        selection_table(d2, [("Three-model vote", "Fixed three-model vote", None),
                             ("Four-model weighted plurality", "Four-model weighted vote", None),
                             ("Agreement cascade", CASCADE, None),
                             ("Agreement cascade, Sonnet tie-break", cascades[1][0], None),
                             *((f"Learned stop, goal {tl(g)}", STOP, g) for g in DIRECTION_GOALS)]),
        {"t": "h1", "text": "Why asking more models does not help"},
        {"t": "p", "text": (
            "A vote helps only when models make different mistakes. These models do not: their 0/1 errors correlate "
            f"at {min(corr.values()):.2f}–{max(corr.values()):.2f}, and on questions where Gemini is the only model "
            "that is right, the weaker models outvote it.")},
        {"t": "table", "header": ["Three models", "Majority right if independent", "Majority right (observed)",
                                  "All wrong if independent", "All wrong (observed)"], "rows": irows,
         "widths": [1.9, 1.2, 1.2, 1.2, 1.2], "size": 15,
         "note": "Multiple-choice questions. 'If independent' assumes each model errs independently at its own rate."},
        {"t": "h1", "text": "Learned-stop cascade (extension)"},
        {"t": "p", "text": (
            "A logistic regression (C = 0.5), trained on training-fold questions where Haiku and Luna agree, predicts "
            "whether their shared answer is correct from the subject, seven question counts and the two responses' "
            "output tokens, reasoning tokens and latency. The cascade stops on an agreement only when this "
            "prediction reaches a threshold chosen on the validation fold.")},
        {"t": "table", "header": ["Goal", "Threshold", "Val. met", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k",
                                  "Recorded USD / 1k", "Escalated", "Escalated, pair had it"],
         "rows": lrows, "widths": [0.5, 0.8, 0.55, 0.7, 1.4, 0.6, 0.75, 0.7, 0.8], "size": 15,
         "note": "Threshold: range of the five validation choices. At 85% validation picks threshold 0, the plain "
                 "cascade."},
        {"t": "p", "text": (
            f"Aimed at 90% the rule sends {pct(a90['escalation'], 0)} of questions to Gemini instead of "
            f"{pct(casc['escalation'], 0)}; the extra {pct(extra, 0)} are agreements it did not trust, and "
            f"{pct(trusted_wrongly, 0)} of those were in fact right. Its interval includes zero, but the 90% goal was "
            f"met on validation in only {val_met(d2.row(STOP, 0.9))} folds.")},
        {"t": "h1", "text": "Open-ended questions"},
        open_table(d2, [("Three-model vote", "Fixed three-model vote", None),
                        ("Four-model weighted plurality", "Four-model weighted vote", None),
                        ("Agreement cascade", CASCADE, None), ("Learned stop, goal 90%", STOP, 0.9),
                        ("Fixed Sonnet", "Fixed Sonnet", None)], ""),
        {"t": "h1", "text": "Sensitivity to the cost convention"},
        {"t": "p", "text": (
            f"With prompt-specific recorded charges the cascade costs {usd(casc['recorded_cost'])} instead of "
            f"{usd(casc['cost'])}: the questions it escalates are expensive ones, on which Gemini's recorded charge "
            f"averages {usd(escalated_charge)} per 1,000 against its mean of {usd(gem['cost'])}. It stays "
            f"{1 - casc['recorded_cost'] / gem_rec:.0%} cheaper than Gemini's recorded {usd(gem_rec)}. For the learned "
            f"stop at 90%, which escalates more, the recorded cost is {usd(a90['recorded_cost'])}, only "
            f"{1 - a90['recorded_cost'] / gem_rec:.0%} below Gemini. The votes ask the same models on every question, so "
            f"their recorded and fixed costs agree within {vote_gap:.0%}.")},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Nothing beats Gemini.** The most accurate multi-model policy in the plan, the four-model weighted "
            f"plurality ({pct(four['accuracy'])}, {ci_pp(four)} pp), costs {four['cost'] / gem['cost']:.1f}× as much.",
            f"**The cascade is the cheap way to the vote's answers.** Identical answers to the three-model vote for "
            f"{casc['cost'] / three['cost']:.0%} of its cost and {1 - casc['cost'] / gem['cost']:.0%} less than "
            f"Gemini, for {100 * -casc['delta_accuracy']:.2f} points less accuracy. It makes {casc['calls']:.2f} calls "
            f"per question, escalates {pct(casc['escalation'], 1)} to Gemini and never asks Sonnet.",
            f"**Agreement is not proof.** Two cheap models that agree are right {pct(cond['accuracy_when_agree'], 1)} "
            f"of the time, below Gemini alone on the same questions ({pct(cond['gemini_when_agree'], 1)}), because "
            "their errors are correlated.",
            f"**Learned stopping (extension) closes the gap but not the cost question.** Aimed at 90% its gap to "
            f"Gemini is {ci_pp(a90)} pp, an interval that includes zero, at {1 - a90['cost'] / gem['cost']:.0%} lower "
            f"fixed-price cost but only {1 - a90['recorded_cost'] / gem_rec:.0%} lower with recorded charges.",
        ]},
        {"t": "h1", "text": "Limitations"},
        {"t": "bullets", "items": limitation_bullets(d2, (
            "Open-ended answers agree only when their normalised strings match.",
            "The learned stop uses response metadata (tokens, latency) of the two queried models, available only "
            "after those calls. All policies here are deterministic, so each has one result.",
        ))},
        reproduce("python -m bandit.direction_trials 2 --output-dir bandit/output/final/directions (and 3 for the "
                  "independence table)"),
    ]
    return spec("10-12_Voting_and_Cascades.docx", "Voting and cascades (Direction 2)",
                OFFLINE_SUB, blocks, header="Reports 10–12 · Voting and cascades (Direction 2)")


# ------------------------------------------------------------------ report 13

def camvo_setting(row):
    deltas = sorted({x["delta"] for x in row["settings"]})
    minimums = sorted({x["minimum"] for x in row["settings"] if "minimum" in x})
    text = f"δ {deltas[0]:g}" if len(deltas) == 1 else f"δ {deltas[0]:g}–{deltas[-1]:g}"
    return text + (f"; m {' or '.join(map(str, minimums))}" if minimums else "")


def readable(front):
    names = [p["short"].replace(", ", " (") + ")" if ", " in p["short"] else p["short"] for p in front]
    return ", ".join(names[:-1]) + " and " + names[-1]


def pareto(points):
    front, best = [], -1.0
    for p in sorted(points, key=lambda p: (p["cost"], -p["accuracy"])):
        if p["accuracy"] > best + 1e-12:
            front.append(p)
            best = p["accuracy"]
    return front


def all_methods(d1, d2, d3):
    """(family, label, data, method, goal, uses labels) for the consolidated comparison."""
    items = [("Single model", f"Fixed {m}", d1, f"Fixed {m}", None, "–") for m in MODELS]
    # Families: Single model, Contextual router, Votes and cascades, CaMVo.
    items.append(("Single model", "Best model per subject", d1, SUBJECT, None, "Training"))
    items += [("Contextual router", f"Logistic regression router, goal {tl(g)}", d1, LR, g, "Training")
              for g in DIRECTION_GOALS]
    items += [("Contextual router", f"Gradient boosting router, goal {tl(g)}", d1, GB, g, "Training")
              for g in DIRECTION_GOALS]
    items += [("Votes and cascades", "Three-model vote", d2, "Fixed three-model vote", None, "Training"),
              ("Votes and cascades", "Four-model weighted plurality", d2, "Four-model weighted vote", None, "Training"),
              ("Votes and cascades", "Agreement cascade (Haiku + Luna)", d2, CASCADE, None, "Training"),
              ("Votes and cascades", "Learned stop, goal 90% (ext.)", d2, STOP, 0.9, "Training")]
    labels = {CAMVO[0]: "CaMVo unmodified", CAMVO[1]: "CaMVo label-calibrated",
              CAMVO[2]: "CaMVo + contextual reliability (ext.)", CAMVO[3]: "CaMVo + correlation-aware (ext.)"}
    uses = {CAMVO[0]: "None", CAMVO[1]: "Training", CAMVO[2]: "Training", CAMVO[3]: "Training"}
    items += [("CaMVo", f"{labels[name]}, goal {tl(g)}", d3, name, g, uses[name]) for name in CAMVO
              for g in DIRECTION_GOALS]
    return items


def pareto_chart(points, front, gem_acc, oracle):
    styles = {"Single model": (INK, "o"), "Contextual router": (HIGHLIGHT, "o"),
              "Votes and cascades": (SECOND, "o"), "CaMVo": (FAMILY_COLORS[2], "o")}
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0))
    for family, (color, marker) in styles.items():
        fam = [p for p in points if p["family"] == family]
        ax.scatter([p["cost"] for p in fam], [100 * p["accuracy"] for p in fam], s=26, color=color, marker=marker,
                   edgecolor="white", linewidth=0.7, zorder=4, label=family)
    xs, ys = [], []
    for p in front:
        xs += [p["cost"]]
        ys += [100 * p["accuracy"]]
    ax.step(xs, ys, where="post", color=MUTED, linewidth=0.9, linestyle="--", zorder=2,
            label="Pareto frontier")
    for p in front:
        ax.annotate(p["short"], (p["cost"], 100 * p["accuracy"]), xytext=p["offset"], textcoords="offset points",
                    fontsize=6.5, color=INK, ha="left" if p["offset"][0] >= 0 else "right")
    ax.axhline(100 * gem_acc, color=MUTED, linewidth=0.6, linestyle=":")
    ax.text(9.3, 100 * gem_acc + 0.15, "fixed Gemini", fontsize=6.5, color=MUTED, ha="right")
    ax.text(9.3, 90.85, f"oracle {pct(oracle)} (off the chart)", fontsize=6.5, color=MUTED, ha="right")
    ax.set_xlim(0, 9.4)
    ax.set_ylim(81, 91.3)
    ax.set_xlabel("USD per 1,000 questions")
    ax.set_ylabel("Accuracy, multiple-choice (%)")
    ax.legend(loc="lower right", ncol=1)
    fig.tight_layout()
    return save(fig, "13_pareto")


FAMILY_SHORT = {"Single model": "Single", "Contextual router": "Router", "Votes and cascades": "Votes, cascades",
                "CaMVo": "CaMVo"}


def report_camvo(d1, d2, d3):
    s = d3.s
    gem = d3.r("Fixed Gemini")
    ao, lc, cr, cc = CAMVO
    rel = s["reliability"]
    ratios = [x["all_wrong_observed"] / x["all_wrong_independent"] for x in s["independence"]]
    majority = [(x["majority_right_independent"], x["majority_right_observed"]) for x in s["independence"]]
    over = {n: rel[n]["mean_confidence"] - rel[n]["accuracy"] for n in (ao, lc)}
    high = max(d3.r(n, g)["passes"][str(g)] for n in (ao, lc) for g in (0.9, 0.92))
    sd_max = max(d3.r(n, g)["accuracy_sd"] for n in (ao, lc) for g in GOALS4)

    def unmet(a, g):
        passes = a["passes"][str(g)]
        return f"{passes}/{a['orders']}" + (" (not met)" if passes == 0 else "")

    labels = {ao: "Unmodified", lc: "Label-calibrated"}
    main_rows = [["Fixed Gemini (reference)", "–", "–", pct(gem["accuracy"]), "0", usd(gem["cost"]), "1.00", "–"]]
    for name in (ao, lc):
        for g in GOALS4:
            row, a = d3.row(name, g), d3.r(name, g)
            main_rows.append([f"{labels[name]}, goal {tl(g)}", camvo_setting(row), val_met(row),
                              f"{pct(a['accuracy'])} ± {100 * a['accuracy_sd']:.2f}", ci_pp(a), usd(a["cost"]),
                              f"{a['calls']:.2f}", unmet(a, g)])
    main_rows.append(["Question-level oracle (unattainable)", "–", "–", pct(s["oracle"][MC]), "–", "–", "–", "–"])
    ext_rows = [gemini_row(d3)] + [result_row(d3, name, g, f"{name.replace('CaMVo + ', '+ ')}, goal {tl(g)}")
                                   for name in (cr, cc) for g in GOALS4]

    order = s["sensitivity"]["order"]
    changed = {n: (sum(x["changed_answers"] for x in order if x["variant"] == n),
                   sum(x["decisions"] for x in order if x["variant"] == n)) for n in (ao, lc)}
    cost_runs = s["sensitivity"]["cost"]
    acc_shift = [100 * (x["perturbed"]["accuracy"] - x["base"]["accuracy"]) for x in cost_runs]
    cost_shift = [x["perturbed"]["cost"] / x["base"]["cost"] - 1 for x in cost_runs]
    factors = [f for x in cost_runs for f in x["factors"]]
    lo_rec, hi_rec = recorded_range(d3, [(n, g) for n in (ao, lc) for g in GOALS4])

    # Calibration of the online versions at the 88% goal.
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    for name, color in ((ao, OTHER), (lc, HIGHLIGHT)):
        bins = [b for b in rel[name]["bins"] if b["share"] >= 0.01]
        ax.plot([100 * b["confidence"] for b in bins], [100 * b["accuracy"] for b in bins], color=color,
                linewidth=1.5, marker="o", markersize=4, label=labels[name])
    ax.plot([70, 100], [70, 100], color=LINE, linewidth=1)
    ax.set_xlim(70, 100)
    ax.set_ylim(70, 100)
    ax.set_xlabel("Confidence CaMVo assigns to its chosen vote (%)")
    ax.set_ylabel("Observed accuracy (%)")
    ax.legend(loc="upper left")
    ax.text(97, 95, "perfect calibration", ha="right", fontsize=6.5, color=MUTED)
    fig.tight_layout()
    calibration = save(fig, "13_calibration")

    # Consolidated comparison (plan deliverable 6).
    items = all_methods(d1, d2, d3)
    points = []
    for family, label, d, method, goal, uses in items:
        a = d.r(method, goal)
        points.append({"family": family, "label": label, "cost": a["cost"], "accuracy": a["accuracy"], "a": a,
                       "calls": a["calls"], "uses": uses})
    front = pareto(points)
    on_front = {p["label"] for p in front}
    online_on_front = any(p["label"].startswith(("CaMVo unmodified", "CaMVo label-calibrated")) for p in front)
    offsets = {"Fixed Haiku": (3, 6), "Fixed Gemini": (3, 6), "Agreement cascade (Haiku + Luna)": (-5, -10),
               "Logistic regression router, goal 85%": (-5, -10), "Gradient boosting router, goal 85%": (-5, 5),
               "Gradient boosting router, goal 88%": (5, -10), "Learned stop, goal 90% (ext.)": (-5, 3)}
    for p in front:
        p["short"] = (p["label"].replace("Fixed ", "").replace("Logistic regression", "LR").replace(
            "Gradient boosting", "GB").replace(" (ext.)", "").replace(" (Haiku + Luna)", "").replace(
            "contextual reliability", "ctx. reliability").replace(", goal ", ", "))
        p["offset"] = offsets.get(p["label"], (-5, 5))
    pareto_png = pareto_chart(points, front, gem["accuracy"], s["oracle"][MC])
    consolidated = []
    for p in points:
        a = p["a"]
        consolidated.append([FAMILY_SHORT[p["family"]], p["label"], pct(a["accuracy"]), ci_pp(a), usd(a["cost"]),
                             f"{a['calls']:.2f}", p["uses"], "yes" if p["label"] in on_front else ""])
    consolidated.append(["Reference", "Question-level oracle (unattainable)", pct(s["oracle"][MC]), "–", "–", "–",
                         "All", ""])
    highlight = [i for i, p in enumerate(points) if p["label"] in on_front]

    gem_errors = round((1 - gem["accuracy"]) * s["multiple_choice"])
    missed = gem_errors - gem["rescue_pool"]
    a88, l88, l85, l90 = d3.r(ao, 0.88), d3.r(lc, 0.88), d3.r(lc, 0.85), d3.r(lc, 0.9)
    a85, a90 = d3.r(ao, 0.85), d3.r(ao, 0.9)
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            "CaMVo is the main method of the plan. We reproduced it without modification (it learns only from "
            "agreement with its own voted answer) and compared a label-calibrated version that warm-starts the same "
            "statistics from training-fold labels. On the 10,861 held-out multiple-choice questions, averaged over 30 "
            f"fixed orders: unmodified CaMVo reaches the 85% goal in only {a85['passes']['0.85']} of 30 orders "
            f"({pct(a85['accuracy'])}) and the 88% goal in {a88['passes']['0.88']} of 30 ({pct(a88['accuracy'])}, "
            f"{usd(a88['cost'])} per 1,000). Label calibration makes 85% and 88% reliable (30/30 orders; "
            f"**{pct(l88['accuracy'])} for {usd(l88['cost'])}** at 88%). **The 90% and 92% goals are not achieved** "
            f"by either version: the best is {pct(l90['accuracy'])} for {usd(l90['cost'])}, asking Gemini on every "
            f"question. No setting beats fixed Gemini ({pct(gem['accuracy'])}, {usd(gem['cost'])}); every paired "
            "interval is below zero. The reason is CaMVo's independence assumption: these models err together, so "
            f"the unmodified version is {100 * over[ao]:.1f} points overconfident.")},
        {"t": "kpis", "items": [
            {"value": pct(l88["accuracy"]), "label": f"Label-calibrated, goal 88% ({usd(l88['cost'])}, 30/30 orders)"},
            {"value": pct(a88["accuracy"]), "label": f"Unmodified (agreement-only), goal 88% ({usd(a88['cost'])}, "
             f"{a88['passes']['0.88']}/30 orders)"},
            {"value": f"{high}/30", "label": "Orders reaching 90% or 92%, either version"},
            {"value": f"{100 * over[ao]:+.1f} pp", "label": "Unmodified: mean confidence minus accuracy"},
        ]},
        {"t": "h1", "text": "How CaMVo works"},
        {"t": "p", "text": (
            "CaMVo is Algorithm 1 of Elumar, Tekin and Yağan (2025) with the Beta-CDF approximation of their Appendix "
            "D. Each LLM is a voter, its extracted answer is a vote, and its mean recorded charge is its query cost. "
            "For each question CaMVo asks the cheapest subset of models whose weighted majority it believes is right "
            "with probability at least δ, then returns that majority.")},
        {"t": "bullets", "items": [
            "**Context.** Each question is a 32-dimension TF-IDF/SVD vector of its text, fitted on the training folds.",
            "**Reliability.** For each model a LinUCB estimate q̂ₘ(x) of how often it agrees with the final answer, "
            "taken pessimistically (minus 0.25 × the confidence width), mapped to a probability of being right by a "
            "two-component Beta mixture.",
            "**Subset confidence.** For each subset S, the probability that the weighted majority of S is right, "
            "assuming independent errors, via the regularised incomplete Beta function.",
            "**Choice and update.** Ask the cheapest subset whose confidence is at least δ (with at least m models); "
            "if none qualifies, ask all four. Return the weighted plurality, then update each asked model's "
            "reliability from whether it agreed with that answer. The reference answer is never used.",
        ]},
        {"t": "formula", "text": "choose the cheapest S with  P(weighted majority of S is correct | x) ≥ δ"},
        {"t": "h2", "text": "Parameters and how they are estimated"},
        {"t": "table", "header": ["Quantity", "Value", "How it is set", "Uses labels?"], "rows": [
            ["Confidence target δ", ", ".join(f"{x:g}" for x in s["deltas"]),
             "Validation fold, 3 orders, per goal", "Only to score validation"],
            ["Minimum votes m", " or ".join(map(str, s["minimums"])), "Validation fold, with δ",
             "Only to score validation"],
            ["Prompt context x", "32-dim TF-IDF/SVD", "Fitted on training-fold prompts", "No"],
            ["LinUCB prior and exploration", "Identity ridge; 0.25", "Fixed by the paper's algorithm", "No"],
            ["Beta mixture", "Moments per model and outcome", "Updated online from agreement", "No"],
            ["Query costs", "Mean recorded charge per model", "Fixed before replay", "No"],
            ["Tie-break order", "Cheapest model first", "Fixed", "No"],
            ["Warm start (label-calibrated only)", "Ridge fit of correctness on x; Beta moments", "Training folds",
             "Yes, training folds only"],
        ], "widths": [1.9, 1.9, 1.9, 1.3], "size": 15, "align": ["left", "left", "left", "left"]},
        *offline_setup(d3, "CaMVo learns online, so each test fold is replayed as a stream in the same 30 fixed "
                           "random orders for every version (seeds 72–101). δ and m are tuned on 3 other orders of "
                           "the validation fold, locked, and run once per test order. Accuracy is the mean over the "
                           "30 orders ± their SD; the paired interval compares the order-averaged result with Gemini "
                           "on the same questions."),
        {"t": "h1", "text": "Results at the four accuracy goals"},
        {"t": "table", "header": ["Version, goal", "Locked setting", "Val. met", "Accuracy (mean ± SD)",
                                  "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls", "Orders ≥ goal"],
         "rows": main_rows, "widths": [1.55, 1.2, 0.5, 1.0, 1.35, 0.55, 0.45, 1.0], "size": 15,
         "highlight": [6], "align": ["left", "left", "center", "right", "right", "right", "right", "right"],
         "note": "Multiple-choice questions, 30 orders. Unmodified = agreement-only. Orders ≥ goal: test orders whose accuracy reached the goal; "
                 "'not met' marks goals never achieved. At 92% no setting reached the goal on any validation fold, "
                 "so the most accurate validated setting was locked; it is the 90% setting, and the results repeat."},
        {"t": "h2", "text": "Which models CaMVo asks"},
        selection_table(d3, [(f"{labels[n]}, goal {tl(g)}", n, g) for n in (ao, lc) for g in DIRECTION_GOALS],
                        "Averaged over the 30 orders."),
        {"t": "p", "text": (
            f"Unmodified CaMVo buys accuracy by asking more models: {a85['calls']:.2f} calls per question at the 85% "
            f"goal, {a88['calls']:.2f} at 88% and {a90['calls']:.2f} at 90%, where it asks nearly every model. The "
            f"label-calibrated version instead learns to rely on Gemini ({pct(l88['query_rates']['Gemini'], 0)} of "
            f"questions at 88%, {pct(l90['query_rates']['Gemini'], 0)} at 90%) and adds a cheap model only where it "
            "expects a disagreement to matter.")},
        {"t": "h1", "text": "Why CaMVo overpays: correlated errors"},
        image(calibration, "Figure 1. Reliability of CaMVo's confidence at the 88% goal (multiple-choice; bins with "
              "at least 1% of decisions). Points below the diagonal: more confident than accurate.", 2.7),
        {"t": "p", "text": (
            f"CaMVo's confidence assumes the models err independently. They do not: three models are all wrong "
            f"together {min(ratios):.0f}–{max(ratios):.0f} times more often than independence predicts, and a "
            f"three-model majority is right {pct(min(o for _, o in majority), 0)}–{pct(max(o for _, o in majority), 0)} "
            f"of the time instead of the predicted {pct(min(i for i, _ in majority), 0)}–"
            f"{pct(max(i for i, _ in majority), 0)}. Learning only from agreement cannot detect this, because a wrong "
            f"majority looks the same as a right one. Mean confidence therefore exceeds accuracy by "
            f"{100 * over[ao]:.1f} points for the unmodified version; training labels shrink the gap to "
            f"{100 * over[lc]:.1f} points.")},
        {"t": "h1", "text": "Sensitivity"},
        {"t": "bullets", "items": [
            f"**Question order.** Over the 30 fixed orders the SD of accuracy is at most {100 * sd_max:.2f} points, "
            "so the online learning is stable.",
            f"**Model ordering.** Relabelling the four models (2 random permutations per fold, 5 orders each, at the "
            f"88% goal) changed {changed[ao][0]} of {count(changed[ao][1])} answers for the unmodified version and "
            f"{changed[lc][0]} for the label-calibrated one: tie-breaking by model index does not matter.",
            f"**Cost estimates.** Scaling each model's price used for decisions by a random factor between "
            f"{min(factors):.2f} and {max(factors):.2f} (6 draws per fold, both versions, 88% goal) moved fold "
            f"accuracy by {min(acc_shift):+.2f} to {max(acc_shift):+.2f} points and cost by "
            f"{100 * np.mean(np.abs(cost_shift)):.1f}% on average (at most {100 * max(cost_shift):+.0f}%).",
            f"**Recorded charges.** With prompt-specific charges the costs change by {100 * lo_rec:+.1f}% to "
            f"{100 * hi_rec:+.1f}%; no conclusion changes.",
            "**Correlated errors.** The extension below that models the correlation directly is the test of this "
            "sensitivity.",
        ]},
        {"t": "h1", "text": "Extensions (plan step 5)"},
        {"t": "p", "text": (
            "**Contextual reliability** keeps CaMVo's independence formula but replaces the online LinUCB estimate with "
            "each model's calibrated probability of being correct from the Direction 1 logistic predictor. "
            "**Correlation-aware confidence** drops the independence formula: for every subset, a logistic model "
            "trained on the training folds predicts directly whether that subset's weighted plurality is right, so "
            "correlated errors are learned from data. Both choose the cheapest subset whose confidence reaches a "
            "validation-selected δ, use training labels, and are static (one deterministic run).")},
        result_table(ext_rows, note=CI_NOTE + " At 92% no setting met the goal on validation."),
        {"t": "p", "text": (
            f"Contextual reliability is the cheapest way to the lower goals: {pct(d3.r(cr, 0.85)['accuracy'])} for "
            f"{usd(d3.r(cr, 0.85)['cost'])} at 85% and {pct(d3.r(cr, 0.88)['accuracy'])} for "
            f"{usd(d3.r(cr, 0.88)['cost'])} at 88%, below label-calibrated CaMVo's {usd(l85['cost'])} and "
            f"{usd(l88['cost'])}. Correlation-aware confidence is the most accurate CaMVo variant at 90% "
            f"({pct(d3.r(cc, 0.9)['accuracy'])}, {ci_pp(d3.r(cc, 0.9))} pp) but pays {usd(d3.r(cc, 0.9)['cost'])}, "
            "mostly for Sonnet. Neither beats fixed Gemini.")},
        {"t": "h1", "text": "Open-ended questions"},
        open_table(d3, [(f"{labels[n]}, goal {tl(g)}", n, g) for n in (ao, lc) for g in (0.88, 0.9)] +
                   [(f"{n.replace('CaMVo + ', '+ ')}, goal 88%", n, 0.88) for n in (cr, cc)],
                   "Settings locked on multiple-choice validation."),
        {"t": "pagebreak"},
        {"t": "h1", "text": "All methods compared"},
        {"t": "p", "text": (
            "The plan's final comparison: every baseline and method on the same 10,861 held-out multiple-choice "
            "questions, the same answers, the same cost convention and the same folds. A policy is on the Pareto "
            "frontier when no other policy is at least as accurate for less money.")},
        {"t": "table", "header": ["Family", "Policy", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls",
                                  "Labels used", "Pareto"],
         "rows": consolidated, "widths": [0.95, 2.75, 0.65, 1.35, 0.55, 0.45, 0.65, 0.5], "size": 14,
         "highlight": highlight,
         "align": ["left", "left", "right", "right", "right", "right", "left", "center"],
         "note": CI_NOTE + " CaMVo rows are means over 30 orders. Labels used: 'Training' = fitted on training-fold "
                 "labels; 'None' = no labels at any time. Bold rows are on the Pareto frontier."},
        image(pareto_png, "Figure 2. Accuracy against cost for all methods (multiple-choice). Dashed: Pareto "
              "frontier; labelled points are on it. Dotted: fixed Gemini.", 2.95),

        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**The reproduction behaves as designed but overpays.** Unmodified CaMVo meets 85% in "
            f"{a85['passes']['0.85']}/30 orders and 88% in {a88['passes']['0.88']}/30, and it spends "
            f"{usd(a88['cost'])} at 88%, {a88['cost'] / gem['cost']:.1f}× fixed Gemini.",
            f"**Labels fix the confidence, not the ceiling.** Label calibration meets 85% and 88% in 30/30 orders "
            f"at {usd(l85['cost'])} and {usd(l88['cost'])}. 90% and 92% stay out of reach for every CaMVo version: "
            "beating Gemini would require overruling it on its mistakes, and on most of those the other models are "
            f"wrong too (no model is right on {count(missed)} of Gemini's {count(gem_errors)} errors).",
            f"**Correlated errors are the bottleneck.** The independence assumption overstates majority accuracy by "
            f"about {100 * (np.mean([i for i, _ in majority]) - np.mean([o for _, o in majority])):.0f} points; "
            "learning the correlation (extension) gives the most accurate CaMVo variant but at a higher cost.",
            f"**Across all methods,** the Pareto frontier is {readable(front)}. Nothing is more "
            "accurate than fixed Gemini, so each method's value is a cheaper point below it; "
            f"{'neither online CaMVo version is' if not online_on_front else 'an online CaMVo version is'} on the "
            "frontier.",
        ]},
        {"t": "h1", "text": "Limitations and next steps"},
        {"t": "bullets", "items": limitation_bullets(d3, (
            f"Each test fold is a separate stream of {count(s['fold_sizes'][0])} questions (about "
            f"{count(s['multiple_choice'] / len(s['fold_sizes']))} multiple-choice), shorter than one pass over all "
            "questions, so the online versions learn less than on one long stream.",
            "**Next steps:** an online correlation-aware CaMVo (learn pairwise error correlation from agreement "
            "patterns); an abstain option when even the full panel is unsure; and the manual audit above.",
        ))},
        {"t": "note", "text": "Paper: https://arxiv.org/html/2505.15101v2#S3 (Elumar, Tekin and Yağan, NeurIPS 2025)."},
        reproduce("python -m bandit.direction_trials 3 --output-dir bandit/output/final/directions"),
    ]
    return spec("13_CaMVo.docx", "CaMVo: cost-aware majority voting (Direction 3)", OFFLINE_SUB, blocks,
                header="Report 13 · CaMVo (Direction 3)")


# ------------------------------------------------------------------ main

MINUS = re.compile(r"(?:^|(?<=[\s\[(/]))-(?=\d)")


def typeset(obj):
    """Write negative numbers with a true minus sign (reports 09-13)."""
    if isinstance(obj, str):
        return MINUS.sub("−", obj)
    if isinstance(obj, list):
        return [typeset(x) for x in obj]
    if isinstance(obj, dict):
        return {k: v if k in ("t", "path", "file") else typeset(v) for k, v in obj.items()}
    return obj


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
    for old in (args.root / "charts").glob("*.png"):
        old.unlink()
    specs = [report_fixed_threshold(on), report_primal_dual(on),
             *(typeset(x) for x in (report_contextual(d1), report_multi(d2, d3), report_camvo(d1, d2, d3)))]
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
