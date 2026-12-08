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
           "Gemini, with a 95% bootstrap CI over questions. Val. met: validation folds (of 5) that reached the goal. "
           "Calls: models asked per question.")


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
        f"{count(d.s['open'])} open-ended questions (normalised string match); Δ against Gemini on the same "
        f"questions. {note}").strip())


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
            "note": ("Model %: share of questions on which that model was asked. Rescued: rescue cases answered "
                     "correctly. Lost: Gemini right, policy wrong. Accuracy − Gemini's accuracy = (rescued − lost) / "
                     f"{count(d.s['multiple_choice'])}. " + note).strip()}


def recorded_range(d, items):
    shifts = [d.r(m, g)["recorded_cost"] / d.r(m, g)["cost"] - 1 for m, g in items]
    return min(shifts), max(shifts)


def limitation_bullets(d, extra=()):
    pool = d.r("Fixed Gemini")["rescue_pool"]
    return [
        f"**Manual audit not done** for the {pool} rescue cases and {count(d.s['review_flags'])} flagged answers.",
        "**Five folds** replace the plan's single 1,800/600/600 split (same 60/20/20 proportions).",
        *extra,
        "One dataset, one price list, one saved answer per model and question.",
    ]


def offline_setup(d, extra):
    s = d.s
    gem = d.r("Fixed Gemini")
    return [
        {"t": "h1", "text": "Setup"},
        {"t": "bullets", "items": [
            f"**Data.** Full MMMU at the supervisor's request (the plan had 3,000 questions): "
            f"{count(s['questions'])} questions, {count(s['multiple_choice'])} multiple-choice (main results) and "
            f"{count(s['open'])} open-ended (reported separately).",
            "**Split.** Five folds stratified by subject and format (artifacts/full_mmmu/folds.csv). Each test fold "
            "has three training folds and one validation fold (60/20/20). Validation picks every setting, the "
            f"cheapest that reaches the goal; each test fold is scored once. {extra}",
            "**Hidden answers.** A policy sees only the saved answers of the models it asks; labels are never passed "
            "to it (bandit/tests/test_hidden_labels.py). An invalid answer counts as an abstention.",
            "**Cost.** One fixed price per model (its mean recorded charge), paid only for models asked; recorded "
            "charges are a sensitivity check.",
            f"**Comparison.** Δ is the paired difference from fixed Gemini ({pct(gem['accuracy'])}, "
            f"{usd(gem['cost'])} per 1,000) with a 95% bootstrap CI. Rescue cases: the {gem['rescue_pool']} questions "
            f"Gemini misses and another model gets right (oracle {pct(s['oracle'][MC])}).",
        ]},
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
            f"The router saves money but is never more accurate than fixed Gemini ({pct(gem['accuracy'])}, "
            f"{usd(gem['cost'])} per 1,000 questions). Aimed at 88% it gives **{pct(a88['accuracy'])} for "
            f"{usd(a88['cost'])}** ({pp(a88['delta_accuracy'])}, {1 - a88['cost'] / gem['cost']:.0%} cheaper); aimed "
            f"at 90%, **{pct(a90['accuracy'])} for {usd(a90['cost'])}** ({pp(a90['delta_accuracy'])}). The reason: "
            f"pre-query features cannot predict Gemini's mistakes (rescue AUC {min(rescue_auc):.2f}–"
            f"{max(rescue_auc):.2f}).")},
        {"t": "kpis", "items": [
            {"value": pct(a88["accuracy"]), "label": f"Logistic regression, goal 88% ({usd(a88['cost'])})"},
            {"value": pct(a90["accuracy"]), "label": f"Logistic regression, goal 90% ({usd(a90['cost'])})"},
            {"value": pp(a90["delta_accuracy"]), "label": "vs fixed Gemini at goal 90% (95% CI "
             f"{100 * a90['accuracy_interval'][0]:+.2f} to {100 * a90['accuracy_interval'][1]:+.2f})"},
            {"value": pct(a88["rescue_recall"], 0), "label": f"Rescue recall at goal 88% (precision "
             f"{pct(a88['rescue_precision'], 1)})"},
        ]},
        {"t": "h1", "text": "Method"},
        {"t": "p", "text": (
            "For each model, a classifier trained on the training folds predicts P(correct) from features known "
            "before any call: subject, image count and size, prompt and option lengths, counts of equations, numbers "
            "and choices, input tokens and table mentions. OCR length cannot be recovered offline. The router asks "
            "one model:")},
        {"t": "formula", "text": "choose argmaxₘ  P(q, m) − λ · costₘ / max cost"},
        {"t": "p", "text": (
            "λ is the cheapest value that reaches the goal on validation. The primary router is logistic regression, "
            "as fixed by the plan; gradient boosting is the second baseline. The threshold rule and other feature "
            "sets are in the appendix.")},
        *offline_setup(d1, "Goals: 85%, 88%, 90%."),
        {"t": "h1", "text": "Results"},
        result_table(rows, highlight=(3, 4)),
        image(frontier_chart(d1), "Figure 1. Accuracy–cost frontier as λ varies (descriptive only, not used to "
              "choose λ). Dots: locked test results at the 85%, 88% and 90% goals. Dotted line: Gemini; dashed "
              "line: oracle.", 3.05),
        {"t": "h2", "text": "Model choice and rescues"},
        selection_table(d1, routers + [("Best model per subject", SUBJECT, None)]),
        {"t": "p", "text": (
            f"At 88%, {pct(away, 0)} of questions go to cheaper models: {a88['rescued']:.0f} rescues gained, "
            f"{a88['lost']:.0f} Gemini-correct questions lost (net {a88['rescued'] - a88['lost']:+.0f} = "
            f"{pp(a88['delta_accuracy'])}). Rescue precision is {pct(a88['rescue_precision'], 1)}, below the "
            f"{pct(min(chance), 1)}–{pct(max(chance), 1)} from sending every question to one cheaper model: the "
            "router moves easy questions, not Gemini's mistakes.")},
        {"t": "h2", "text": "Predictor quality"},
        {"t": "table", "header": ["Estimator, features", *(f"AUC {m}" for m in MODELS), "Rescue AUC"],
         "rows": qrows, "widths": [2.8, 0.8, 0.8, 0.8, 0.8, 0.9], "size": 15,
         "note": f"Out-of-fold, multiple-choice. 0.5 = chance. Rescue AUC: how well the predictions rank the {pool} "
                 "rescue cases."},
        {"t": "h2", "text": "Open-ended questions"},
        open_table(d1, [(label, m, g) for label, m, g in routers if g != 0.85] +
                   [("Best model per subject", SUBJECT, None), ("Fixed Sonnet", "Fixed Sonnet", None)],
                   "Settings locked on multiple-choice validation."),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**No gain over Gemini.** Every interval is below zero; the closest is {closest[0]} "
            f"({ci_pp(closest[1])} pp).",
            f"**Savings cost accuracy.** At 88% the router is {1 - a88['cost'] / gem['cost']:.0%} cheaper for "
            f"{100 * -a88['delta_accuracy']:.1f} points less; at 90%, {1 - a90['cost'] / gem['cost']:.0%} cheaper "
            f"for {100 * -a90['delta_accuracy']:.2f} points. The 90% goal is met on validation in only "
            f"{val_met(d1.row(LR, 0.9))} folds and by no variant on test (best {pct(max(accs[0.9]))}).",
            f"**Why.** Correctness AUC is {min(aucs):.2f}–{max(aucs):.2f}; rescue AUC is {min(rescue_auc):.2f}–"
            f"{max(rescue_auc):.2f}, at or below chance.",
            f"**Other choices change little.** Subject-only routing reaches {pct(subj['accuracy'])} by picking "
            f"Gemini {pct(subj['query_rates']['Gemini'], 0)} of the time. Gradient boosting is within "
            f"{100 * max(abs(gb[g]['accuracy'] - lr[g]['accuracy']) for g in goals):.2f} points of logistic "
            f"regression, and the 12 variants within {100 * max(max(v) - min(v) for v in accs.values()):.1f} points.",
            f"**Recorded charges** change the routers' costs by {100 * lo:+.0f}% to {100 * hi:+.0f}% (Gemini's by "
            f"{100 * gem_rec:+.0f}%); no conclusion changes.",
        ]},
        {"t": "h1", "text": "Limitations"},
        {"t": "bullets", "items": limitation_bullets(d1)},
        {"t": "h1", "text": "Appendix: all 12 router variants"},
        {"t": "table", "header": ["Estimator, features, rule", *(f"Goal {tl(g)}" for g in goals)],
         "rows": variant_rows, "widths": [3.0, 1.35, 1.35, 1.35], "size": 15,
         "note": "Each cell: accuracy · USD per 1,000 · validation folds meeting the goal. For completeness only: "
                 "no variant was chosen from this table."},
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
    thresholds = {g: [x["threshold"] for x in d2.row(STOP, g)["settings"]] for g in DIRECTION_GOALS}
    chosen = d2.row(CASCADE)["settings"]
    endings_chosen = sorted({x["ending"] for x in chosen})
    v_acc = [x["validation"]["accuracy"] for x in chosen]
    v_cost = [x["validation"]["cost"] for x in chosen]
    a90 = ls[0.9]
    haiku_rec, luna_rec = d2.r("Fixed Haiku")["recorded_cost"], d2.r("Fixed Luna")["recorded_cost"]
    escalated_charge = (casc["recorded_cost"] - haiku_rec - luna_rec) / casc["query_rates"]["Gemini"]
    gem_rec = gem["recorded_cost"]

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
        *(result_row(d2, STOP, g, f"Learned-stop cascade, goal {tl(g)} (extension)") for g in DIRECTION_GOALS[1:]),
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
    offsets = {"Haiku": (-2, 6), "Luna": (6, -6), "Gemini": (6, 2), "Sonnet": (6, -3)}
    for m in MODELS:
        r = d2.r(f"Fixed {m}")
        ax.scatter(r["cost"], 100 * r["accuracy"], s=32, color=INK, zorder=3)
        ax.annotate(m, (r["cost"], 100 * r["accuracy"]), xytext=offsets[m], textcoords="offset points", fontsize=7,
                    ha="right" if offsets[m][0] < 0 else "left")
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
            f"No multi-model policy beats fixed Gemini ({pct(gem['accuracy'])}, {usd(gem['cost'])} per 1,000 "
            f"questions). The planned **Haiku + Luna cascade** gives **{pct(casc['accuracy'])} for "
            f"{usd(casc['cost'])}** ({pp(casc['delta_accuracy'])}, {1 - casc['cost'] / gem['cost']:.0%} cheaper). It "
            f"returns the three-model vote's answers at {casc['cost'] / three['cost']:.0%} of that vote's cost. "
            f"Agreement is not proof: three models are all wrong together {min(ratios):.0f}–{max(ratios):.0f}× more "
            "often than if their errors were independent.")},
        {"t": "kpis", "items": [
            {"value": pct(casc["accuracy"]), "label": f"Haiku + Luna cascade ({usd(casc['cost'])})"},
            {"value": pct(casc["escalation"], 1), "label": f"Escalated to Gemini (break-even "
             f"{pct(s['break_even_escalation'], 1)})"},
            {"value": pct(four["accuracy"]), "label": f"Four-model weighted plurality ({usd(four['cost'])})"},
            {"value": pct(cond["accuracy_when_agree"], 1), "label": f"Accuracy when Haiku and Luna agree "
             f"({pct(cond['agreement_rate'], 0)} of questions)"},
        ]},
        {"t": "h1", "text": "Policies"},
        {"t": "bullets", "items": [
            "**Agreement cascade (plan).** Ask Haiku and Luna; if they give the same valid answer, stop. Otherwise "
            "ask Gemini and return the two-to-one majority. If all three differ, return Gemini's answer (fallback) "
            "or ask Sonnet (tie-break).",
            "**Alternative starting pairs:** Haiku + Gemini and Luna + Gemini.",
            "**Votes:** a three-model vote (Haiku, Luna, Gemini), and a four-model plurality weighted by training "
            "accuracy with a fixed tie-break.",
            "**Learned stop (extension):** stop on a Haiku–Luna agreement only if a classifier trusts it, using "
            "the two responses' tokens and latency (known after those calls).",
        ]},
        *offline_setup(d2, "Tuned here: the cascade ending and the learned-stop threshold."),
        {"t": "h1", "text": "Agreement between models"},
        {"t": "table", "header": ["Models", "All give the same answer", "Questions", "Accuracy when they agree"],
         "rows": agreement_rows, "widths": [2.6, 1.4, 1.0, 1.5], "size": 15, "highlight": [2],
         "note": "Every pair and trio, multiple-choice; an invalid answer never counts as agreement."},
        {"t": "p", "text": (
            f"Haiku and Luna agree on {pct(cond['agreement_rate'], 1)} of questions and are then right "
            f"{pct(cond['accuracy_when_agree'], 1)} of the time, but Gemini alone is right on "
            f"{pct(cond['gemini_when_agree'], 1)} of those questions. Stopping on agreement loses "
            f"{count(cond['lost'])} questions and gains {count(cond['gained'])}.")},
        {"t": "h1", "text": "Cascade"},
        {"t": "p", "text": (
            f"Validation chose the {' / '.join(endings_chosen)} ending in every fold "
            f"({pct(min(v_acc), 1)}–{pct(max(v_acc), 1)}, {usd(min(v_cost))}–{usd(max(v_cost))} on validation).")},
        {"t": "table", "header": ["Starting pair, then; ending", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k",
                                  "Calls", "Gemini asked", "Sonnet asked", "Escalated", "Escalated, pair had it"],
         "rows": cascade_rows, "widths": [2.35, 0.65, 1.35, 0.55, 0.45, 0.6, 0.6, 0.65, 0.75], "size": 15,
         "highlight": [0],
         "note": "Test folds, multiple-choice. Escalated: a third model was asked. Last column: escalated questions "
                 "on which one of the first two models was already right."},
        {"t": "bullets", "items": [
            "**Starting pair.** All three pairs return identical answers, so asking the cheap pair first is best; "
            f"pairs with Gemini cost {usd(min(gemini_first))}–{usd(max(gemini_first))}.",
            f"**Ending.** The Sonnet tie-break lowers accuracy to {pct(tie['accuracy'])}, so validation rejects it.",
            f"**Break-even.** The cascade is cheaper than Gemini while fewer than "
            f"{pct(s['break_even_escalation'], 1)} of questions escalate (plan: 72.5%); it escalates "
            f"{pct(casc['escalation'], 1)}.",
        ]},
        {"t": "h1", "text": "Comparison with votes and baselines"},
        result_table(comparison, highlight=(4,)),
        image(chart, "Figure 1. Accuracy against cost, multiple-choice. No multi-model policy rises above Gemini.",
              2.95),
        {"t": "h2", "text": "Model use and rescues"},
        selection_table(d2, [("Three-model vote", "Fixed three-model vote", None),
                             ("Four-model weighted plurality", "Four-model weighted vote", None),
                             ("Agreement cascade", CASCADE, None),
                             ("Agreement cascade, Sonnet tie-break", cascades[1][0], None),
                             *((f"Learned stop, goal {tl(g)}", STOP, g) for g in DIRECTION_GOALS[1:])]),
        {"t": "h1", "text": "Why more votes do not help"},
        {"t": "p", "text": (
            f"Votes help only if models make different mistakes. Here their errors correlate at "
            f"{min(corr.values()):.2f}–{max(corr.values()):.2f}.")},
        {"t": "table", "header": ["Three models", "Majority right if independent", "Majority right (observed)",
                                  "All wrong if independent", "All wrong (observed)"], "rows": irows,
         "widths": [1.9, 1.2, 1.2, 1.2, 1.2], "size": 15,
         "note": "Multiple-choice. 'If independent': each model errs independently at its own rate."},
        {"t": "h1", "text": "Learned stop (extension)"},
        {"t": "p", "text": (
            "A logistic regression trained on training-fold agreements predicts whether the shared answer is right; "
            "the threshold is chosen on validation.")},
        {"t": "table", "header": ["Goal", "Threshold", "Val. met", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k",
                                  "Recorded USD / 1k", "Escalated", "Escalated, pair had it"],
         "rows": lrows, "widths": [0.5, 0.8, 0.55, 0.7, 1.4, 0.6, 0.75, 0.7, 0.8], "size": 15,
         "note": "Threshold: range over the five validation folds; 0 is the plain cascade."},
        {"t": "h1", "text": "Open-ended questions"},
        open_table(d2, [("Three-model vote", "Fixed three-model vote", None),
                        ("Four-model weighted plurality", "Four-model weighted vote", None),
                        ("Agreement cascade", CASCADE, None), ("Learned stop, goal 90%", STOP, 0.9),
                        ("Fixed Sonnet", "Fixed Sonnet", None)], ""),
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Nothing beats Gemini.** The best planned policy, the four-model plurality, scores "
            f"{pct(four['accuracy'])} ({pp(four['delta_accuracy'])}) at {four['cost'] / gem['cost']:.1f}× the cost.",
            f"**The cascade is a cheap vote.** It gives the three-model vote's answers at "
            f"{casc['cost'] / three['cost']:.0%} of its cost and is {1 - casc['cost'] / gem['cost']:.0%} cheaper than "
            f"Gemini ({1 - casc['recorded_cost'] / gem_rec:.0%} with recorded charges). It makes {casc['calls']:.2f} "
            f"calls per question, escalates {pct(casc['escalation'], 1)} and never asks Sonnet.",
            f"**Agreement is not proof.** Agreeing cheap models are right {pct(cond['accuracy_when_agree'], 1)} of the "
            f"time; Gemini alone is right {pct(cond['gemini_when_agree'], 1)} on the same questions.",
            f"**Learned stop (ext.) ties Gemini at 90%** ({ci_pp(a90)} pp, validation goal met in "
            f"{val_met(d2.row(STOP, 0.9))} folds). It is {1 - a90['cost'] / gem['cost']:.0%} cheaper at fixed prices "
            f"but only {1 - a90['recorded_cost'] / gem_rec:.0%} with recorded charges: escalated questions are "
            f"expensive (Gemini {usd(escalated_charge)} on them vs {usd(gem['cost'])} on average).",
        ]},
        {"t": "h1", "text": "Limitations"},
        {"t": "bullets", "items": limitation_bullets(d2)},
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
                                   for name in (cr, cc) for g in DIRECTION_GOALS]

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
    a88, l88 = d3.r(ao, 0.88), d3.r(lc, 0.88)
    a85, a90 = d3.r(ao, 0.85), d3.r(ao, 0.9)
    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            f"Unmodified CaMVo, reproduced without labels, reaches the 88% goal in only {a88['passes']['0.88']}/30 "
            f"orders and costs {usd(a88['cost'])} per 1,000 ({a88['cost'] / gem['cost']:.1f}× fixed Gemini). Label "
            f"calibration gives **{pct(l88['accuracy'])} for {usd(l88['cost'])}** in 30/30 orders. **No version "
            f"reaches 90% or 92%**, and none beats fixed Gemini ({pct(gem['accuracy'])}). The cause: CaMVo assumes "
            "the models' errors are independent, but these models err together.")},
        {"t": "kpis", "items": [
            {"value": pct(l88["accuracy"]), "label": f"Label-calibrated, goal 88% ({usd(l88['cost'])}, 30/30 orders)"},
            {"value": pct(a88["accuracy"]), "label": f"Unmodified (agreement-only), goal 88% ({usd(a88['cost'])}, "
             f"{a88['passes']['0.88']}/30 orders)"},
            {"value": f"{high}/30", "label": "Orders reaching 90% or 92%, either version"},
            {"value": f"{100 * over[ao]:+.1f} pp", "label": "Unmodified: mean confidence minus accuracy"},
        ]},
        {"t": "h1", "text": "Method"},
        {"t": "p", "text": (
            "This is Algorithm 1 of Elumar, Tekin and Yağan (2025), Beta-CDF version. Each model is a voter, its "
            "answer is a vote and its mean charge is its cost. For each question CaMVo asks the cheapest subset of "
            "models whose weighted majority is right with probability ≥ δ, assuming independent errors, and returns "
            "that majority. Each model's reliability is learned online from agreement with the voted answer, never "
            "from the reference answer.")},
        {"t": "formula", "text": "choose the cheapest S with  P(weighted majority of S is correct | x) ≥ δ"},
        {"t": "h2", "text": "Parameters"},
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
        *offline_setup(d3, "CaMVo learns online: each test fold is replayed in 30 fixed orders (seeds 72–101); δ "
                           "and m are tuned on 3 validation orders; results are mean ± SD over the orders."),
        {"t": "h1", "text": "Results at the four goals"},
        {"t": "table", "header": ["Version, goal", "Locked setting", "Val. met", "Accuracy (mean ± SD)",
                                  "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls", "Orders ≥ goal"],
         "rows": main_rows, "widths": [1.55, 1.2, 0.5, 1.0, 1.35, 0.55, 0.45, 1.0], "size": 15,
         "highlight": [6], "align": ["left", "left", "center", "right", "right", "right", "right", "right"],
         "note": "Multiple-choice, 30 orders. Unmodified = agreement-only. Orders ≥ goal: test orders that reached "
                 "the goal. No setting reached 92% on validation, so the 90% setting was locked and its results "
                 "repeat."},
        {"t": "h2", "text": "Model use and rescues"},
        selection_table(d3, [(f"{labels[n]}, goal {tl(g)}", n, g) for n in (ao, lc) for g in DIRECTION_GOALS],
                        "Averaged over the 30 orders."),
        {"t": "p", "text": (
            f"Unmodified CaMVo buys accuracy with more calls ({a85['calls']:.2f} → {a88['calls']:.2f} → "
            f"{a90['calls']:.2f}). The calibrated version relies on Gemini, asking it on "
            f"{pct(l88['query_rates']['Gemini'], 0)} of questions at 88%.")},
        {"t": "h1", "text": "Why CaMVo overpays: correlated errors"},
        image(calibration, "Figure 1. CaMVo's confidence against observed accuracy at the 88% goal. Below the "
              "diagonal: overconfident.", 2.7),
        {"t": "p", "text": (
            f"Three models are all wrong together {min(ratios):.0f}–{max(ratios):.0f}× more often than independence "
            f"predicts. Their majority is right {pct(min(o for _, o in majority), 0)}–"
            f"{pct(max(o for _, o in majority), 0)} of the time, not the predicted "
            f"{pct(min(i for i, _ in majority), 0)}–{pct(max(i for i, _ in majority), 0)}. Agreement alone cannot "
            f"reveal this, so unmodified CaMVo is {100 * over[ao]:.1f} points overconfident; labels shrink the gap to "
            f"{100 * over[lc]:.1f}.")},
        {"t": "h1", "text": "Sensitivity"},
        {"t": "bullets", "items": [
            f"**Question order:** the SD over 30 orders is at most {100 * sd_max:.2f} points.",
            f"**Model ordering:** relabelling the models changed {changed[ao][0]} of {count(changed[ao][1])} answers "
            f"for the unmodified version and {changed[lc][0]} for the calibrated one.",
            f"**Cost estimates:** prices scaled by {min(factors):.2f}–{max(factors):.2f} move accuracy by "
            f"{min(acc_shift):+.2f} to {max(acc_shift):+.2f} points and cost by "
            f"{100 * np.mean(np.abs(cost_shift)):.1f}% on average.",
            f"**Recorded charges:** costs change by {100 * lo_rec:+.1f}% to {100 * hi_rec:+.1f}%.",
        ]},
        {"t": "h1", "text": "Extensions (plan step 5)"},
        {"t": "p", "text": (
            "**Contextual reliability** takes each model's reliability from the Direction 1 logistic predictor. "
            "**Correlation-aware confidence** trains, for every subset, a model that predicts directly whether its "
            "plurality is right. Both use training labels and run once.")},
        result_table(ext_rows, note=CI_NOTE + " At 92% no setting met the goal on validation."),
        {"t": "p", "text": (
            f"Contextual reliability is the cheapest CaMVo at 88% ({pct(d3.r(cr, 0.88)['accuracy'])}, "
            f"{usd(d3.r(cr, 0.88)['cost'])}). Correlation-aware confidence is the most accurate at 90% "
            f"({pct(d3.r(cc, 0.9)['accuracy'])}) but costs {usd(d3.r(cc, 0.9)['cost'])}.")},
        {"t": "h1", "text": "Open-ended questions"},
        open_table(d3, [(f"{labels[n]}, goal {tl(g)}", n, g) for n in (ao, lc) for g in (0.88, 0.9)] +
                   [(f"{n.replace('CaMVo + ', '+ ')}, goal 88%", n, 0.88) for n in (cr, cc)],
                   "Settings locked on multiple-choice validation."),
        {"t": "pagebreak"},
        {"t": "h1", "text": "All methods compared"},
        {"t": "p", "text": (
            "All methods are compared on the same questions, answers, prices and folds. Bold rows are on the Pareto "
            "frontier: no other policy is as accurate for less money.")},
        {"t": "table", "header": ["Family", "Policy", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls",
                                  "Labels used", "Pareto"],
         "rows": consolidated, "widths": [0.95, 2.75, 0.65, 1.35, 0.55, 0.45, 0.65, 0.5], "size": 14,
         "highlight": highlight,
         "align": ["left", "left", "right", "right", "right", "right", "left", "center"],
         "note": CI_NOTE + " CaMVo: mean over 30 orders. Labels used: 'Training' = training-fold labels; 'None' = "
                 "no labels."},
        image(pareto_png, "Figure 2. Accuracy against cost for all methods (multiple-choice). Dashed: Pareto "
              "frontier. Dotted: fixed Gemini.", 2.95),

        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**The reproduction overpays.** Unmodified CaMVo meets 85% in {a85['passes']['0.85']}/30 orders and 88% "
            f"in {a88['passes']['0.88']}/30, at {a88['cost'] / gem['cost']:.1f}× Gemini's cost at 88%.",
            f"**Labels fix the confidence, not the ceiling.** Calibration meets 85% and 88% in 30/30 orders, but no "
            f"version reaches 90%. Gemini makes {count(gem_errors)} errors; no model is right on {count(missed)} of "
            "them.",
            f"**Correlated errors are the bottleneck.** Independence overstates majority accuracy by about "
            f"{100 * (np.mean([i for i, _ in majority]) - np.mean([o for _, o in majority])):.0f} points.",
            f"**Pareto frontier:** {readable(front)}. Nothing is above Gemini; each method's value is a cheaper "
            f"point below it. "
            f"{'Neither online CaMVo version is' if not online_on_front else 'An online CaMVo version is'} on the "
            "frontier.",
        ]},
        {"t": "h1", "text": "Limitations and next steps"},
        {"t": "bullets", "items": limitation_bullets(d3, (
            f"Each test fold is a short stream (about {count(s['multiple_choice'] / len(s['fold_sizes']))} "
            "multiple-choice questions), so the online versions learn less than they would on one long stream.",
            "**Next steps:** an online correlation-aware CaMVo, an abstain option, and the manual audit.",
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
