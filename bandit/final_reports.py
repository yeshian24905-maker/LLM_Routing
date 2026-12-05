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
            "online policies of reports 01–05 and 06–08 learn from bandit feedback.",
            "The goal is enforced on the validation fold, not guaranteed on the test fold.",
        ]},
        reproduce("python -m bandit.direction_trials 1 --output-dir bandit/output/final/directions"),
    ]
    return spec("09_Contextual_Router.docx", "Contextual router (Direction 1)", OFFLINE_SUB, blocks)


def report_multi(d2, d3):
    s = d2.s
    gem = d2.r("Fixed Gemini")
    three, four = d2.r("Fixed three-model vote"), d2.r("Four-model weighted vote")
    main = "Validation-selected cascade (Haiku + Luna first)"
    casc, casc_mc = d2.r(main), d2.r(main, None, "multiple_choice")
    stop = "Learned stop (extension)"
    ls = {g: d2.r(stop, g) for g in DIRECTION_GOALS}
    ls_mc = {g: d2.r(stop, g, "multiple_choice") for g in DIRECTION_GOALS}
    cond = s["conditional"]
    ind = d3.s["independence"]
    ratios = [x["all_wrong_observed"] / x["all_wrong_independent"] for x in ind]
    corr = s["error_correlation"]
    cascades = sorted({row["method"] for row in s["rows"] if ", then " in row["method"]})
    gemini_first = [d2.r(m)["cost"] for m in cascades if not m.startswith("Haiku + Luna")]
    tie = d2.r("Haiku + Luna, then Gemini; Sonnet tie-break")
    hurt = ", ".join(f"{x['subject'].replace('_', ' ')} ({x['gained'] - x['lost']:+d})" for x in s["by_subject"][:3])
    thresholds = {g: [x["threshold"] for x in d2.rows[stop, g]["settings"]] for g in DIRECTION_GOALS}
    a90 = ls[0.9]
    # Disagreements always go to Gemini, so the extra escalations at a goal are agreements the classifier did not
    # trust; the plain cascade escalates exactly the disagreements.
    extra = ls_mc[0.9]["escalation"] - casc_mc["escalation"]
    trusted_wrongly = (ls_mc[0.9]["false_escalation"] * ls_mc[0.9]["escalation"]
                       - casc_mc["false_escalation"] * casc_mc["escalation"]) / extra

    def row(label, a, mc):
        return [label, pct(a["accuracy"]), usd(a["cost"]), f"{a['calls']:.2f}", pct(a["query_rates"]["Gemini"], 0),
                pct(mc["accuracy"])]

    rows = [
        row("Three-model vote (Haiku, Luna, Gemini)", three, d2.r("Fixed three-model vote", None, "multiple_choice")),
        row("Four-model weighted vote", four, d2.r("Four-model weighted vote", None, "multiple_choice")),
        row("Agreement cascade (Haiku + Luna first)", casc, casc_mc),
        *(row(f"Learned-stop cascade, goal {tl(g)}", ls[g], ls_mc[g]) for g in DIRECTION_GOALS),
        row("Gemini alone", gem, d2.r("Fixed Gemini", None, "multiple_choice")),
        row("Haiku alone", d2.r("Fixed Haiku"), d2.r("Fixed Haiku", None, "multiple_choice")),
    ]
    irows = [[x["models"], pct(x["majority_right_independent"]), pct(x["majority_right_observed"]),
              pct(x["all_wrong_independent"]), pct(x["all_wrong_observed"])] for x in ind]
    lrows = [[tl(g), pct(ls[g]["accuracy"]), usd(ls[g]["cost"]), pct(ls_mc[g]["escalation"], 1),
              pct(ls_mc[g]["false_escalation"], 0)] for g in DIRECTION_GOALS]

    # Cost-accuracy map: single models, votes, cascades and the learned-stop path.
    vote_color, cascade_color, stop_color = FAMILY_COLORS[1], FAMILY_COLORS[0], FAMILY_COLORS[2]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    offsets = {"Haiku": (6, -3), "Luna": (6, -6), "Gemini": (6, 2), "Sonnet": (6, -3)}
    for m in MODELS:
        r = d2.r(f"Fixed {m}")
        ax.scatter(r["cost"], 100 * r["accuracy"], s=32, color=INK, zorder=3)
        ax.annotate(m, (r["cost"], 100 * r["accuracy"]), xytext=offsets[m], textcoords="offset points", fontsize=7,
                    ha="left")
    for name, label in (("Fixed three-model vote", "Three-model vote"), ("Four-model weighted vote", "Four-model vote")):
        r = d2.r(name)
        ax.scatter(r["cost"], 100 * r["accuracy"], s=40, color=vote_color, edgecolor="white", linewidth=1, zorder=4)
        ax.annotate(label, (r["cost"], 100 * r["accuracy"]), xytext=(-6, -10) if "Four" in label else (5, 5),
                    textcoords="offset points", fontsize=7, ha="right" if "Four" in label else "left")
    xs = [d2.r(m)["cost"] for m in cascades]
    ys = [100 * d2.r(m)["accuracy"] for m in cascades]
    ax.scatter(xs, ys, s=30, color=cascade_color, edgecolor="white", linewidth=1, zorder=4)
    ax.annotate("Agreement cascade", (casc["cost"], 100 * casc["accuracy"]), xytext=(6, -10), textcoords="offset points",
                fontsize=7)
    path = [(casc["cost"], casc["accuracy"])] + [(ls[g]["cost"], ls[g]["accuracy"]) for g in DIRECTION_GOALS]
    ax.plot([p[0] for p in path], [100 * p[1] for p in path], color=stop_color, linewidth=1.4, marker="o",
            markersize=4.5, zorder=4)
    ax.annotate("Learned stop, goal 90%", (a90["cost"], 100 * a90["accuracy"]), xytext=(-6, 6),
                textcoords="offset points", fontsize=7, ha="right")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=6) for c in
               (vote_color, cascade_color, stop_color, INK)]
    ax.legend(handles, ["Fixed votes", "Cascades (6 orderings and endings)", "Learned stop (goals 85 → 90%)",
                        "Single models"], loc="lower right")
    ax.set_xlabel("USD per 1,000 questions")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(79.5, 89.8)
    fig.tight_layout()
    chart = save(fig, "multi_map")

    blocks = [
        {"t": "callout", "title": "Bottom line.", "text": (
            f"Asking more than one model never beats asking Gemini alone ({pct(gem['accuracy'])}, {usd(gem['cost'])} "
            "per 1,000 questions) on this data. The models' errors overlap too much: three models are all wrong "
            f"{min(ratios):.0f}–{max(ratios):.0f} times more often than independent errors would predict. Fixed votes "
            f"are dominated ({pct(three['accuracy'])} for {usd(three['cost'])}; {pct(four['accuracy'])} for "
            f"{usd(four['cost'])}). The **agreement cascade** returns exactly the three-model vote's answers for "
            f"**{usd(casc['cost'])}**, {1 - casc['cost'] / three['cost']:.0%} less. The **learned-stop cascade**, aimed at "
            f"90%, gets closest to Gemini: **{pct(a90['accuracy'])} for {usd(a90['cost'])}**, "
            f"{100 * (gem['accuracy'] - a90['accuracy']):.2f} points lower at {1 - a90['cost'] / gem['cost']:.0%} lower cost.")},
        {"t": "kpis", "items": [
            {"value": pct(casc["accuracy"]), "label": f"Agreement cascade ({usd(casc['cost'])})"},
            {"value": pct(a90["accuracy"]), "label": f"Learned stop, goal 90% ({usd(a90['cost'])})"},
            {"value": pct(four["accuracy"]), "label": f"Four-model weighted vote ({usd(four['cost'])})"},
            {"value": pct(gem["accuracy"]), "label": f"Gemini alone ({usd(gem['cost'])})"},
        ]},
        {"t": "h1", "text": "How the policies work"},
        {"t": "p", "text": (
            "All four policies may ask several models about the same question and return one of their answers. They "
            "read saved answers only for the models they ask and never see the reference answer.")},
        {"t": "table", "header": ["Policy", "Models asked", "Answer returned"], "rows": [
            ["Three-model vote", "Haiku, Luna and Gemini on every question",
             "Plurality answer; ties go to the model with the highest training-fold accuracy"],
            ["Four-model weighted vote", "All four on every question",
             "Plurality with each vote weighted by the model's training-fold accuracy"],
            ["Agreement cascade", "Haiku and Luna; Gemini only when they disagree",
             "The shared answer if Haiku and Luna agree; otherwise the majority of three, or Gemini's answer if all "
             "three differ"],
            ["Learned-stop cascade", "As the agreement cascade",
             "Stops on a Haiku–Luna agreement only if a classifier trusts it; otherwise asks Gemini and returns its "
             "answer"],
        ], "widths": [1.5, 2.2, 3.0], "align": ["left", "left", "left"]},
        {"t": "formula", "text": "learned stop:  stop if answer_Haiku = answer_Luna  and  P(correct | features) ≥ threshold"},
        *offline_setup(d2, "The votes need no tuning. For the agreement cascade, validation picks the ending "
                           "(Gemini fallback or Sonnet tie-break) and the vote weights; for the learned stop, the "
                           "threshold for each goal (85%, 88% and 90%)."),
        {"t": "h1", "text": "Results"},
        {"t": "table", "header": ["Policy", "Accuracy", "USD / 1k", "Models asked", "Gemini asked",
                                  "Accuracy (multiple-choice)"], "rows": rows,
         "widths": [2.6, 0.85, 0.8, 0.85, 0.85, 1.15], "highlight": [2, 5], "size": 16,
         "note": f"All 11,550 questions, each scored out of fold. Cascades that start with a pair including Gemini give "
                 f"the same answers for {usd(min(gemini_first))}–{usd(max(gemini_first))}; ending with a Sonnet "
                 f"tie-break instead of Gemini's answer gives {pct(tie['accuracy'])} for {usd(tie['cost'])}."},
        image(chart, "Figure 1. Accuracy against cost. Raising the learned-stop goal moves the cascade toward "
                     "Gemini alone; no multi-model policy rises above Gemini.", 2.95),
        {"t": "h1", "text": "Why asking more models does not help"},
        {"t": "p", "text": (
            "A vote helps only when models make different mistakes. These models do not: their 0/1 errors correlate "
            f"at {min(corr.values()):.2f}–{max(corr.values()):.2f}, and on the questions where Gemini is the only model "
            "that is right, the weaker models outvote it.")},
        {"t": "table", "header": ["Three models", "Majority right if independent", "Majority right (observed)",
                                  "All wrong if independent", "All wrong (observed)"], "rows": irows,
         "widths": [1.9, 1.2, 1.2, 1.2, 1.2],
         "note": "Multiple-choice questions. 'If independent' assumes each model errs independently at its own rate."},
        {"t": "h1", "text": "Agreement cascade"},
        {"t": "p", "text": (
            "Ask the two cheapest models first. If they agree, stop; otherwise Gemini settles it. This returns exactly "
            f"the three-model vote's answer on every question ({s['equivalence']['three_vote_differences']} "
            f"differences) while asking Gemini on only {pct(casc_mc['escalation'], 0)} of multiple-choice questions.")},
        {"t": "table", "header": ["Multiple-choice questions", "Value"], "rows": [
            ["Haiku and Luna give the same answer", pct(cond["agreement_rate"])],
            ["Accuracy of that shared answer", pct(cond["accuracy_when_agree"])],
            ["Gemini's accuracy on the same questions", pct(cond["gemini_when_agree"])],
            ["Gemini's accuracy when they disagree", pct(cond["gemini_when_disagree"])],
            ["Lost by stopping (pair wrong, Gemini right)", count(cond["lost"])],
            ["Gained by stopping (pair right, Gemini wrong)", count(cond["gained"])],
        ], "widths": [4, 1.3]},
        {"t": "p", "text": (
            f"Stopping on agreement is what makes the cascade cheap, and also what costs accuracy: {count(cond['lost'])} "
            f"questions lost against {count(cond['gained'])} gained. The largest net losses are in {hurt}. The cascade "
            f"stays cheaper than Gemini alone as long as fewer than {pct(s['break_even_escalation'], 0)} of questions "
            "are escalated.")},
        {"t": "h1", "text": "Learned-stop cascade"},
        {"t": "p", "text": (
            "A logistic regression (C = 0.5), trained on training-fold questions where Haiku and Luna agree, predicts "
            "whether their shared answer is correct from the subject, seven question counts and the two responses' "
            "output tokens, reasoning tokens and latency. The cascade stops only when this prediction reaches a "
            "threshold chosen on the validation fold for each goal.")},
        {"t": "table", "header": ["Goal", "Accuracy", "USD / 1k", "Escalated (MC)",
                                  "Escalations where Haiku or Luna was right"],
         "rows": lrows, "widths": [0.8, 1, 1, 1.2, 2.2], "highlight": [2],
         "note": "Escalated: share of multiple-choice questions on which Gemini was asked. On a disagreement, one of "
                 "the two being right does not tell the cascade which one, so only escalated agreements are avoidable."},
        {"t": "p", "text": (
            "At the 85% goal validation picks threshold 0, the plain cascade, in every fold; at 90% it picks "
            f"{min(thresholds[0.9]):.2f}–{max(thresholds[0.9]):.2f}, so most agreements are sent on to Gemini.")},
        {"t": "h1", "text": "Key findings"},
        {"t": "bullets", "items": [
            f"**Nothing beats Gemini alone.** The most accurate multi-model policy, the four-model vote "
            f"({pct(four['accuracy'])}), is {100 * (gem['accuracy'] - four['accuracy']):.2f} points below Gemini at "
            f"{four['cost'] / gem['cost']:.1f}× its cost.",
            f"**The cascade is the cheap way to the vote's answers.** Same answers as the three-model vote at "
            f"{casc['cost'] / three['cost']:.0%} of its cost, and {1 - casc['cost'] / gem['cost']:.0%} cheaper than "
            f"Gemini for {100 * (gem['accuracy'] - casc['accuracy']):.1f} points less accuracy. Put the cheap pair "
            "first: a first pair that includes Gemini costs more than twice as much for identical answers.",
            f"**Learned stopping buys accuracy back, at a price.** Aimed at 90% it reaches {pct(a90['accuracy'])} for "
            f"{usd(a90['cost'])}, the most accurate policy here that is cheaper than Gemini. It sends "
            f"{pct(ls_mc[0.9]['escalation'], 0)} of multiple-choice questions to Gemini instead of "
            f"{pct(casc_mc['escalation'], 0)}; the extra {pct(extra, 0)} are agreements the classifier did not trust, "
            f"and {pct(trusted_wrongly, 0)} of those were in fact right.",
            f"**Agreement is not proof.** When Haiku and Luna agree they are right {pct(cond['accuracy_when_agree'], 1)} "
            f"of the time, while Gemini is right on {pct(cond['gemini_when_agree'], 1)} of the same questions.",
        ]},
        {"t": "h1", "text": "Caveats"},
        {"t": "bullets", "items": [
            "Open-ended answers agree only when their normalised strings match.",
            "The learned stop uses response metadata (tokens, latency) of the two queried models, available only "
            "after those calls.",
            "Deterministic policies with one result each. Goals are enforced on the validation fold, not guaranteed "
            "on the test fold. One dataset and one price list.",
        ]},
        reproduce("python -m bandit.direction_trials 2 --output-dir bandit/output/final/directions (and 3 for the "
                  "independence table)"),
    ]
    return spec("10-12_Voting_and_Cascades.docx",
                "Querying several models: voting, agreement cascade and learned stop", OFFLINE_SUB, blocks,
                header="Reports 10–12 · Voting and cascades (Direction 2)")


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
            "more often than independence predicts (see report 10–12).",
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
    for old in (args.root / "charts").glob("*.png"):
        old.unlink()
    specs = [report_fixed_threshold(on), report_primal_dual(on), report_contextual(d1), report_multi(d2, d3),
             report_camvo(d3)]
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
