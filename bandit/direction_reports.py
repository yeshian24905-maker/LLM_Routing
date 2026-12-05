"""Focused PDF reports for the three next-step directions, rendered from direction_trials JSON."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages

from .routing_trial_reports import CONTENT, INK, LINE, MARGIN, MUTED, HEIGHT, WIDTH, Page, cost, pp_interval

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600")
GRAY = "#8c8c8c"
PAPER = "https://arxiv.org/html/2505.15101v2#S3"


def pct(value):
    return f"{100 * value:.2f}%"


def find(summary, method, goal=None):
    for row in summary["rows"]:
        if row["method"] == method and row["goal"] == goal:
            return row
    raise KeyError((method, goal))


def subtitle(summary):
    return (f"{summary['questions']:,} MMMU questions ({summary['multiple_choice']:,} multiple choice)  |  "
            f"5-fold cross-fitting  |  Saved-answer replay, 0 model API calls")


def saving(row, gemini):
    return 1 - row["multiple_choice"]["cost"] / gemini["multiple_choice"]["cost"]


def charts(page, height, specs):
    """Place one or more axes side by side at the current position; specs are (xlabel, ylabel)."""
    gap = 46
    width = (CONTENT - 40 - gap * (len(specs) - 1)) / len(specs)
    axes = []
    for index, (xlabel, ylabel) in enumerate(specs):
        left = MARGIN + 36 + index * (width + gap)
        axis = page.figure.add_axes([left / WIDTH, (page.y - height - 4) / HEIGHT, width / WIDTH, height / HEIGHT])
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(LINE)
        axis.grid(color=LINE, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=7.4, colors=MUTED, length=2)
        axis.set_xlabel(xlabel, fontsize=7.9, color=MUTED)
        axis.set_ylabel(ylabel, fontsize=7.9, color=MUTED)
        axes.append(axis)
    page.y -= height + 33
    return axes


def steps(page, items, size=8.9):
    for number, item in enumerate(items, 1):
        page.paragraph(f"{number}. {item}", size=size, gap=4)
    page.y -= 4


def bullets(page, items, size=8.9):
    for item in items:
        page.paragraph(f"\N{BULLET} {item}", size=size, gap=4)
    page.y -= 4


def result_row(label, row, extra=()):
    m = row["multiple_choice"]
    return (label, pct(m["accuracy"]), pp_interval(m), cost(m["cost"]), f"{m['calls']:.2f}", *extra)


def feasible_folds(row):
    settings = row["settings"] or []
    return f"{sum(s['validation_feasible'] for s in settings)}/{len(settings)}"


def common_setting(row, key, fmt):
    values = Counter(fmt(s[key]) for s in row["settings"])
    value, count = values.most_common(1)[0]
    return value if count == len(row["settings"]) else f"{value} ({count}/{len(row['settings'])} folds)"


def protocol(page, summary, extra=""):
    page.paragraph(
        "Each of the five subject-and-format stratified folds is the test fold once. The next fold is the "
        "inner validation fold that selects every setting, the remaining three folds train, and the locked "
        "setting is refitted on all four training folds before it touches the test fold. Every question "
        "therefore receives an out-of-fold decision. Costs use each model's fixed mean recorded charge "
        "per 1,000 questions (" + ", ".join(f"{k} {cost(v)}" for k, v in summary["prices_per_1k"].items())
        + "). Intervals are paired 95% bootstrap intervals over question IDs relative to fixed Gemini. "
        + extra, size=8.5, color=MUTED)


# ------------------------------------------------------------------ direction 1

def contextual_name(model, features, rule="penalty"):
    return f"{model} | {features} | {rule}"


def direction1_report(pdf, s):
    gemini, subject = find(s, "Fixed Gemini"), find(s, "Train-fold subject router")
    listed = "All listed features"
    configs = [(m, f, r) for f in s["feature_sets"] for m in ("Logistic regression", "Gradient boosting")
               for r in ("penalty", "threshold")]
    primary = {c: find(s, contextual_name(*c), 0.88) for c in configs}
    reaching = [c for c in configs if primary[c]["multiple_choice"]["accuracy"] >= 0.88]
    best = (min(reaching, key=lambda c: primary[c]["multiple_choice"]["cost"]) if reaching
            else max(configs, key=lambda c: primary[c]["multiple_choice"]["accuracy"]))
    top = primary[best]["multiple_choice"]
    page = Page("Direction 1: Contextual router", subtitle(s))
    page.paragraph(
        f"Choosing one model per question from pre-query features cut cost by {saving(primary[best], gemini):.0%} "
        f"at the 88% goal: {best[0].lower()} with {best[1].lower()} and the {best[2]} rule reached "
        f"{pct(top['accuracy'])} for {cost(top['cost'])} per 1,000 questions, {pp_interval(top)} pp versus "
        f"fixed Gemini. Prompt features rarely find Gemini's mistakes: rescue precision was "
        f"{top['rescue_precision']:.1%} and recall {top['rescue_recall']:.1%}.",
        size=10.6, bold=True, gap=11)
    page.section("How the method works")
    steps(page, [
        "Features use only information available before any model is called: subject and format; prompt "
        "length and each model's input-token count; number, mean and maximum length of answer options; "
        "counts of formulas and numbers; whether the text mentions a table; image count, total megapixels "
        "and largest side; and, in the last feature set, a 32-dimension TF-IDF/SVD prompt embedding fitted "
        "on training folds.",
        "Predictors: for each model the label is whether its saved answer was correct. One classifier per "
        "model, either logistic regression or a small gradient-boosted tree, is calibrated with three-fold "
        "sigmoid scaling and outputs P(correct) for every model on every question.",
        "Routing rules: the penalty rule queries argmax [P(correct) - λ × cost / highest cost]. The threshold "
        "rule queries the cheapest model with P(correct) ≥ t, and otherwise the model most likely to be "
        "correct. Exactly one model is queried and its answer is returned.",
        "Settings: for each accuracy goal, λ or t is the cheapest value whose inner-validation accuracy "
        "reaches the goal; if none does, the most accurate value is used and the goal is marked unmet.",
    ])
    protocol(page, s)
    page.section("Held-out results at the 88% goal (10,861 multiple-choice questions)")
    rows = []
    for features in s["feature_sets"]:
        for model in ("Logistic regression", "Gradient boosting"):
            row = primary[(model, features, "penalty")]
            label = f"{'Logistic' if model.startswith('Logistic') else 'Boosting'}, {features.lower()}"
            rows.append(result_row(label, row, (feasible_folds(row),)))
    for model in ("Logistic regression", "Gradient boosting"):
        row = primary[(model, listed, "threshold")]
        rows.append(result_row(f"{'Logistic' if model.startswith('Logistic') else 'Boosting'}, listed, threshold rule",
                               row, (feasible_folds(row),)))
    rows += [result_row("Fixed Gemini", gemini, ("—",)), result_row("Train-fold subject router", subject, ("—",)),
             ("Question-level oracle (reference)", pct(s["oracle"]["multiple_choice"]), "—", "—", "—", "—")]
    page.table(("Policy (penalty rule unless noted)", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k",
                "Calls", "Val. goal met"), rows, (3.0, 0.95, 1.9, 0.85, 0.55, 0.9), size=7.9,
               highlight=(configs.index(best) // 2 if best[2] == "penalty" else None,))
    page.section("Operating points by goal (logistic and boosting, all listed features, penalty rule)")
    goal_rows = []
    for goal in s["targets"]:
        cells = [f"{goal:.0%}"]
        for model in ("Logistic regression", "Gradient boosting"):
            row = find(s, contextual_name(model, listed), goal)
            m = row["multiple_choice"]
            cells += [f"{pct(m['accuracy'])} / {cost(m['cost'])}", feasible_folds(row)]
        goal_rows.append(cells)
    page.table(("Goal", "Logistic acc. / USD", "Val. met", "Boosting acc. / USD", "Val. met"), goal_rows,
               (0.6, 1.7, 0.75, 1.7, 0.75), size=8.0)

    page.finish(pdf, s, "Direction 1  |  1 of 2")

    page = Page("Direction 1: results in detail", subtitle(s))
    page.section("Accuracy–cost frontier on the test folds as λ or t varies (all listed features)")
    (axis,) = charts(page, 125, [("USD per 1,000 multiple-choice questions", "Accuracy (%)")])
    for (key, label), color in zip((
        (contextual_name("Logistic regression", listed), "Logistic, penalty rule"),
        (contextual_name("Gradient boosting", listed), "Boosting, penalty rule"),
        (contextual_name("Logistic regression", listed, "threshold"), "Logistic, threshold rule"),
    ), SERIES):
        curve = s["curves"][key]
        axis.plot([c for c, _ in curve], [100 * a for _, a in curve], color=color, linewidth=1.6, label=label)
    for name, row in (("Fixed Gemini", gemini), ("Subject router", subject)):
        m = row["multiple_choice"]
        axis.scatter(m["cost"], 100 * m["accuracy"], color=GRAY, s=30, edgecolors="white", linewidths=0.8, zorder=3)
        axis.annotate(name, (m["cost"], 100 * m["accuracy"]), xytext=(-4, -11 if name == "Subject router" else 5),
                      textcoords="offset points", fontsize=7.2, color=MUTED, ha="right")
    axis.legend(loc="lower right", frameon=False, fontsize=7.4)
    page.paragraph("Each curve keeps the Pareto-efficient points of one setting grid applied to out-of-fold "
                   "predictions; locked operating points were chosen on validation folds only. OCR text "
                   "length, also listed in the plan, was not computed because no OCR engine runs offline here.",
                   size=8.1, color=MUTED)

    page.section("Model choices and Gemini rescue cases at the 88% goal")
    choice_rows = []
    for model in ("Logistic regression", "Gradient boosting"):
        for features in s["feature_sets"]:
            m = primary[(model, features, "penalty")]["multiple_choice"]
            choice_rows.append((f"{'Logistic' if model.startswith('Logistic') else 'Boosting'}, {features.lower()}",
                                *(f"{m['query_rates'][name]:.1%}" for name in s["models"]),
                                f"{m['rescued']:.0f}/{m['rescue_pool']}",
                                f"{m['rescue_precision']:.1%} / {m['rescue_recall']:.1%}"))
    page.table(("Policy", *s["models"], "Rescued", "Precision / recall"), choice_rows,
               (2.6, 0.62, 0.65, 0.66, 0.58, 0.78, 1.25), size=7.8)
    page.paragraph(f"A rescue case is a multiple-choice question that Gemini misses but another model answers "
                   f"correctly ({s['rescue_pool']} questions). Precision is rescued questions per non-Gemini "
                   f"choice; recall is rescued questions over all rescue cases.", size=8.1, color=MUTED)

    page.section("How well do pre-query features predict correctness? (out-of-fold, multiple choice)")
    quality_rows = []
    for item in s["quality"]:
        auc = item["auc"]
        quality_rows.append((f"{'Logistic' if item['model'].startswith('Logistic') else 'Boosting'}, "
                             f"{item['features'].lower()}", *(f"{auc[name]:.3f}" for name in s["models"]),
                             f"{sum(item['brier'].values()) / len(item['brier']):.3f}", f"{item['rescue_auc']:.3f}"))
    page.table(("Predictor", *(f"AUC {name}" for name in s["models"]), "Mean Brier score", "Rescue AUC"),
               quality_rows, (2.6, 0.75, 0.78, 0.78, 0.7, 0.95, 0.85), size=7.6)
    best_rescue = max(s["quality"], key=lambda item: item["rescue_auc"])
    best_error = max(s["quality"], key=lambda item: item["gemini_error_auc"])
    bullets(page, [
        f"Adding the plan's extra features and the text embedding changed held-out accuracy at the 88% goal by "
        f"at most {max(abs(primary[(m, f, 'penalty')]['multiple_choice']['accuracy'] - primary[(m, s['feature_sets'][0], 'penalty')]['multiple_choice']['accuracy']) for m in ('Logistic regression', 'Gradient boosting') for f in s['feature_sets']) * 100:.2f} pp.",
        f"Gemini's mistakes are only partly predictable before any call (AUC up to "
        f"{best_error['gemini_error_auc']:.2f}), and which other model would fix them is not predictable: "
        f"rescue-case AUC is at most {best_rescue['rescue_auc']:.2f}, no better than chance (0.50).",
        "The router saves money mainly by sending easier questions to Haiku or Luna, not by finding questions "
        "that Gemini gets wrong.",
    ], size=8.6)
    page.finish(pdf, s, "Direction 1  |  2 of 2")


# ------------------------------------------------------------------ direction 2

def direction2_report(pdf, s):
    gemini = find(s, "Fixed Gemini")
    main = find(s, "Validation-selected cascade (Haiku + Luna first)")
    m = main["multiple_choice"]
    endings = Counter(setting["ending"] for setting in main["settings"])
    stop88, stop90 = find(s, "Learned stop (extension)", 0.88), find(s, "Learned stop (extension)", 0.90)
    cond = s["conditional"]
    page = Page("Direction 2: Sequential querying", subtitle(s))
    page.paragraph(
        f"Asking the two cheapest models first and escalating only on disagreement cost "
        f"{saving(main, gemini):.0%} less than fixed Gemini ({cost(m['cost'])} vs "
        f"{cost(gemini['multiple_choice']['cost'])} per 1,000) at {pct(m['accuracy'])} accuracy, "
        f"{pp_interval(m)} pp. Haiku and Luna agreed on {cond['agreement_rate']:.1%} of questions, "
        f"but those agreements were wrong {cond['lost']} times when Gemini was right.",
        size=10.6, bold=True, gap=11)
    page.section("How the method works")
    steps(page, [
        "Query the two cheapest models, Claude Haiku and GPT Luna. Each answer is hidden from the policy "
        "until it is queried, and invalid or blank answers count as abstentions.",
        "If both return the same valid answer, stop and return it.",
        "Otherwise query Gemini. If Gemini agrees with either earlier answer, return that two-to-one majority.",
        "If all three differ, either return Gemini's answer (Gemini fallback) or also query Claude Sonnet and "
        "return the weighted plurality of the four votes (Sonnet tie-break). The plurality weights (equal, "
        "training accuracy or training log-odds) are chosen on the inner validation fold.",
        "The validation-selected cascade picks, per fold, whichever ending is more accurate on the inner "
        "validation fold. Only the models actually queried are charged.",
    ])
    protocol(page, s)
    page.section("Cascade variants and voting baselines (10,861 multiple-choice questions)")
    names = [name for name in (row["method"] for row in s["rows"]) if ", then " in name]
    rows = [result_row("Validation-selected cascade", main,
                       (f"{m['query_rates']['Gemini']:.1%}", f"{m['query_rates']['Sonnet']:.1%}"))]
    for name in names:
        r = find(s, name)["multiple_choice"]
        rows.append(result_row(name.replace(", then ", " → ").replace(";", ","), find(s, name),
                               (f"{r['query_rates']['Gemini']:.1%}", f"{r['query_rates']['Sonnet']:.1%}")))
    for name in ("Fixed three-model vote", "Four-model weighted vote", "Fixed Gemini"):
        r = find(s, name)["multiple_choice"]
        rows.append(result_row(name, find(s, name), (f"{r['query_rates']['Gemini']:.1%}",
                                                     f"{r['query_rates']['Sonnet']:.1%}")))
    page.table(("Policy", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls", "Gemini", "Sonnet"),
               rows, (3.0, 0.88, 1.8, 0.8, 0.5, 0.68, 0.66), highlight=(0,), size=7.6)
    page.paragraph(f"Validation chose the {endings.most_common(1)[0][0]} ending in "
                   f"{endings.most_common(1)[0][1]} of 5 folds. The last two columns give how often Gemini "
                   f"and Sonnet were queried.", size=8.1, color=MUTED)
    eq = s["equivalence"]
    page.section("Why every starting pair has the same accuracy")
    page.paragraph(
        "With three models and the Gemini fallback, the cascade's answer is always the three-model majority, "
        "and Gemini's answer when all three differ: an agreeing first pair is already a majority, and after a "
        "disagreement the third vote either completes a majority or triggers the fallback. The order of the "
        "queries changes only the cost. The replay confirms this: the three starting pairs differ on "
        f"{eq['Gemini fallback']['differing_questions']} questions with the Gemini fallback and on "
        f"{eq['Sonnet tie-break']['differing_questions']} with the Sonnet tie-break, and the Haiku + Luna "
        f"cascade with Gemini fallback differs from the fixed three-model vote on "
        f"{eq['three_vote_differences']} questions.", size=8.6)
    page.finish(pdf, s, "Direction 2  |  1 of 2")

    page = Page("Direction 2: results in detail", subtitle(s))
    page.section("Agreement across every pair and trio (multiple choice)")
    page.table(("Model subset", "All valid and unanimous", "Accuracy when unanimous"), [
        (row["models"], f"{row['agreement']:.2%} ({row['agreements']:,})", pct(row["accuracy_when_agree"]))
        for row in s["agreement"]
    ], (2.6, 1.6, 1.5), size=7.8, highlight=tuple(i for i, row in enumerate(s["agreement"])
                                                if row["models"] == "Haiku + Luna"))
    page.paragraph(
        f"When Haiku and Luna agree, their answer is right {pct(cond['accuracy_when_agree'])} of the time, while "
        f"Gemini is right on {pct(cond['gemini_when_agree'])} of the same questions. On disagreements Gemini "
        f"drops to {pct(cond['gemini_when_disagree'])}. Stopping on agreement therefore gives up {cond['lost']} "
        f"Gemini successes and gains {cond['gained']}. Error correlations between models range from "
        f"{min(s['error_correlation'].values()):.2f} to {max(s['error_correlation'].values()):.2f}, so cheap "
        f"models are often wrong together.", size=8.6)
    page.section("Escalation, cost and where the cascade loses")
    page.paragraph(
        f"The first pair costs {cost(s['pair_cost'])} per 1,000 questions, so the cascade stays cheaper than "
        f"Gemini while fewer than {s['break_even_escalation']:.1%} of questions escalate (before Sonnet). The "
        f"selected cascade escalated {m['escalation']:.1%} of questions to Gemini and {m['query_rates']['Sonnet']:.1%} "
        f"to Sonnet, averaging {m['calls']:.2f} calls. In {m['false_escalation']:.1%} of escalations one of the "
        f"first two answers was already correct. It recovered {m['rescued']:.0f} of the {m['rescue_pool']} "
        f"questions that Gemini misses and lost {m['lost']:.0f} that Gemini answers correctly.", size=8.6)
    worst = s["by_subject"][:6]
    page.table(("Subject (largest net loss)", "Questions", "Gemini right, pair agreed wrong", "Pair right, Gemini wrong", "Net"),
               [(item["subject"].replace("_", " "), f"{item['questions']:,}", item["lost"], item["gained"],
                 f"{item['gained'] - item['lost']:+d}") for item in worst], (2.4, 0.8, 1.7, 1.5, 0.6), size=7.8)
    page.section("Extension beyond the plan: learned stopping")
    page.paragraph(
        "A logistic classifier, trained on training-fold questions where Haiku and Luna agree, predicts whether "
        "that agreement is correct from the pre-query features plus the two responses' output-token, "
        "reasoning-token and latency values. The cascade stops only when the prediction clears a "
        "validation-selected threshold; otherwise it queries Gemini and returns Gemini's answer.", size=8.6)
    ext = []
    for goal in s["targets"]:
        row = find(s, "Learned stop (extension)", goal)
        r = row["multiple_choice"]
        ext.append(result_row(f"Learned stop, {goal:.0%} goal", row, (f"{r['escalation']:.1%}", feasible_folds(row))))
    page.table(("Policy", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls", "Escalated", "Val. met"),
               ext, (2.2, 0.85, 1.8, 0.8, 0.5, 0.8, 0.7), size=7.8)
    bullets(page, [
        f"The plain cascade is the cheapest way to keep about {100 * m['accuracy']:.0f}% accuracy, but it cannot "
        f"reach Gemini's {pct(gemini['multiple_choice']['accuracy'])} because correlated errors make "
        "confident-but-wrong agreements common.",
        f"Learned stopping keeps the low cost at the 88% goal ({cost(stop88['multiple_choice']['cost'])}) and, at "
        f"the 90% goal, reaches {pct(stop90['multiple_choice']['accuracy'])} for "
        f"{cost(stop90['multiple_choice']['cost'])}, {saving(stop90, gemini):.0%} below Gemini.",
    ], size=8.6)
    page.finish(pdf, s, "Direction 2  |  2 of 2")


# ------------------------------------------------------------------ direction 3

VARIANTS = ("Agreement-only CaMVo", "Label-calibrated CaMVo")
EXTENSIONS = ("CaMVo + contextual reliability", "CaMVo + correlation-aware confidence")


def direction3_report(pdf, s):
    gemini = find(s, "Fixed Gemini")
    agree88, calib88 = (find(s, name, 0.88) for name in VARIANTS)
    extension_rows = [find(s, name, goal) for name in EXTENSIONS for goal in (0.85, 0.88, 0.90, 0.92)]
    affordable = [row for row in extension_rows
                  if row["multiple_choice"]["cost"] <= gemini["multiple_choice"]["cost"]] or extension_rows
    best_ext = max(affordable, key=lambda row: (row["multiple_choice"]["accuracy"], -row["multiple_choice"]["cost"]))
    page = Page("Direction 3: Cost-aware majority voting (CaMVo)", subtitle(s))
    page.paragraph(
        f"At the 88% goal, agreement-only CaMVo reached {pct(agree88['multiple_choice']['accuracy'])} for "
        f"{cost(agree88['multiple_choice']['cost'])} per 1,000 questions and label-calibrated CaMVo "
        f"{pct(calib88['multiple_choice']['accuracy'])} for {cost(calib88['multiple_choice']['cost'])}; fixed Gemini "
        f"scored {pct(gemini['multiple_choice']['accuracy'])} for {cost(gemini['multiple_choice']['cost'])}. "
        "CaMVo assumes independent model errors, but errors are correlated: agreement-only CaMVo expected "
        f"{s['reliability'][VARIANTS[0]]['mean_confidence']:.1%} accuracy from its chosen votes and achieved "
        f"{s['reliability'][VARIANTS[0]]['accuracy']:.1%}.", size=10.6, bold=True, gap=11)
    page.section("How the method works (Algorithm 1 and Appendix D of the paper, unmodified)")
    steps(page, [
        "Context: each prompt becomes a 32-dimension TF-IDF/SVD vector x fitted on training-fold prompts.",
        "Reliability: per model, a LinUCB ridge regression predicts the chance q that the model agrees with "
        "the final answer, and a lower bound θ = q − 0.25√(xᵀA⁻¹x) is formed.",
        "Correctness estimate: Beta distributions fitted to θ for agreeing and disagreeing past votes turn "
        "θ into a probability that the model is correct, shrunk toward 0.5 with log(1 + t).",
        "Subset confidence: for every subset of models, ordered from cheapest, the chance that its weighted "
        "majority is correct is approximated by P(Beta(Σw·p, Σw·(1 − p)) > 0.5) with weights "
        "w = agreement rate × q. This step assumes conditionally independent errors.",
        "Decision: query the cheapest subset with at least m models whose confidence is ≥ δ; if none "
        "qualifies, query all four. Return the weighted plurality of the queried votes.",
        "Update: the returned answer is a pseudo-label. Each queried model that agreed with it counts as a "
        "success. Ground truth is never shown to the policy.",
    ], size=8.7)
    page.section("Parameters and how they were set")
    page.table(("Quantity", "Value", "How it is set", "Uses labels?"), [
        ("Confidence target δ", ", ".join(f"{d:g}" for d in s["deltas"]), "Inner validation, 3 orders", "Only to score validation"),
        ("Minimum votes m", " or ".join(str(v) for v in s["minimums"]), "Inner validation", "Only to score validation"),
        ("Prompt context x", "32-dim TF-IDF/SVD", "Fitted on training-fold prompts", "No"),
        ("LinUCB prior, exploration", "Identity ridge; 0.25", "Fixed by the paper's algorithm", "No"),
        ("Beta mixture, smoothing", "Moments per model and outcome; log(1+t)", "Updated online from votes", "No"),
        ("Model costs", "Mean recorded charge per model", "Fixed before replay", "No"),
        ("Warm start (calibrated variant)", "Ridge fit of correctness on x", "Training folds", "Yes, training only"),
    ], (1.9, 1.95, 1.9, 1.35), size=7.6)
    page.section("How the plan's step-5 extensions work")
    page.paragraph(
        "Contextual reliability keeps CaMVo's Beta-CDF independence formula but replaces the online LinUCB "
        "estimate with each model's calibrated probability of being correct from the direction-1 logistic "
        "predictor. Correlation-aware confidence drops the independence formula: for every subset, a "
        "logistic model trained on training folds predicts directly whether that subset's weighted plurality "
        "is correct, so correlated errors are learned from data. Both pick the cheapest subset whose "
        "confidence reaches a validation-selected δ.", size=8.6)
    protocol(page, s, f"Online variants replay each test fold in {s['orders']} question orders starting from the "
             "locked state; tables report the mean.")
    page.finish(pdf, s, "Direction 3  |  1 of 3")

    page = Page("Direction 3: results", subtitle(s))
    page.section("Locked results for each accuracy goal (10,861 multiple-choice questions)")
    rows = []
    for name in VARIANTS:
        for goal in (0.85, 0.88, 0.90, 0.92):
            row = find(s, name, goal)
            r = row["multiple_choice"]
            setting = f"{common_setting(row, 'delta', lambda v: f'{v:g}')} / {common_setting(row, 'minimum', str)}"
            mark = "" if r["passes"][str(goal)] else " (unmet)"
            rows.append((name.replace(" CaMVo", ""), f"{goal:.0%}{mark}", setting, feasible_folds(row),
                         f"{pct(r['accuracy'])} ± {100 * r['accuracy_sd']:.2f}", cost(r["cost"]),
                         f"{r['calls']:.2f}", f"{r['passes'][str(goal)]}/{r['orders']}"))
    page.table(("Variant", "Goal", "δ / m", "Val. met", "Accuracy ± order SD", "USD / 1k", "Calls", "Passes"),
               rows, (1.35, 0.95, 1.45, 0.65, 1.35, 0.7, 0.5, 0.6), size=7.4)
    page.paragraph("Passes count test orders whose accuracy reached the goal. ‘Val. met’ counts folds whose "
                   "inner validation reached the goal; otherwise the most accurate setting was used.",
                   size=8.0, color=MUTED)
    page.section("Comparison with baselines and the plan's step-5 extensions")
    compare = [result_row("Fixed Gemini", gemini), result_row("Train-fold subject router", find(s, "Train-fold subject router"))]
    for name in VARIANTS + EXTENSIONS:
        for goal in (0.88, 0.90):
            compare.append(result_row(f"{name}, {goal:.0%} goal", find(s, name, goal)))
    compare.append(("Question-level oracle (reference)", pct(s["oracle"]["multiple_choice"]), "—", "—", "—"))
    page.table(("Policy", "Accuracy", "Δ vs Gemini, pp [95% CI]", "USD / 1k", "Calls"), compare,
               (3.1, 0.9, 1.9, 0.85, 0.55), size=7.6)
    (axis,) = charts(page, 140, [("USD per 1,000 multiple-choice questions", "Accuracy (%)")])
    for name, color, marker in zip(VARIANTS + EXTENSIONS, SERIES, ("o", "o", "s", "D")):
        points = [find(s, name, goal)["multiple_choice"] for goal in (0.85, 0.88, 0.90, 0.92)]
        axis.plot([p["cost"] for p in points], [100 * p["accuracy"] for p in points], color=color, marker=marker,
                  markersize=5, linewidth=0.9, markeredgecolor="white", markeredgewidth=0.6, label=name)
    g = gemini["multiple_choice"]
    axis.scatter(g["cost"], 100 * g["accuracy"], color=GRAY, s=34, zorder=4, edgecolors="white", linewidths=0.8)
    axis.annotate("Fixed Gemini", (g["cost"], 100 * g["accuracy"]), xytext=(5, 4), textcoords="offset points",
                  fontsize=7.2, color=MUTED)
    axis.legend(loc="lower right", frameon=False, fontsize=7.0)
    page.paragraph("Lines join each variant's operating points for the 85, 88, 90 and 92% goals.",
                   size=8.0, color=MUTED)
    page.finish(pdf, s, "Direction 3  |  2 of 3")

    page = Page("Direction 3: sensitivity and correlated errors", subtitle(s))
    page.section("Correlated errors break the independence assumption")
    page.table(("Models", "All three wrong: independent", "Observed", "Majority right: independent", "Observed"), [
        (row["models"], pct(row["all_wrong_independent"]), pct(row["all_wrong_observed"]),
         pct(row["majority_right_independent"]), pct(row["majority_right_observed"]))
        for row in s["independence"]], (2.3, 1.45, 0.8, 1.45, 0.8), size=7.8)
    ratios = [row["all_wrong_observed"] / row["all_wrong_independent"] for row in s["independence"]]
    page.paragraph(
        f"Pairwise error correlations range from {min(s['error_correlation'].values()):.2f} to "
        f"{max(s['error_correlation'].values()):.2f}. If errors were independent, all three models in a trio "
        "would rarely be wrong together and a majority would beat even Gemini alone. In the data, all three "
        f"are wrong together {min(ratios):.0f} to {max(ratios):.0f} times more often than independence predicts, "
        "and every trio's majority is less accurate than Gemini, so extra cheap votes carry less information "
        "than CaMVo assumes.", size=8.6)
    (axis,) = charts(page, 150, [("Confidence of the chosen subset", "Observed accuracy (%)")])
    axis.plot([0.5, 1.0], [50, 100], color=GRAY, linewidth=0.8, linestyle=(0, (3, 3)), label="Perfect calibration")
    for name, color, marker in zip(VARIANTS + EXTENSIONS, SERIES, ("o", "o", "s", "D")):
        bins = [b for b in s["reliability"][name]["bins"] if b["share"] >= 0.005]
        axis.plot([b["confidence"] for b in bins], [100 * b["accuracy"] for b in bins], color=color, marker=marker,
                  markersize=4.5, linewidth=1.3, markeredgecolor="white", markeredgewidth=0.5, label=name)
    axis.set_xlim(0.48, 1.01)
    axis.legend(loc="upper left", frameon=False, fontsize=7.0)
    calibration = [(name, s["reliability"][name]) for name in VARIANTS + EXTENSIONS]
    page.paragraph("Reliability at the 88% goal: " + "; ".join(
        f"{name} predicts {r['mean_confidence']:.1%} on average and achieves {r['accuracy']:.1%}"
        for name, r in calibration) + ". Bins with under 0.5% of decisions are omitted.", size=8.3)

    page.section("Sensitivity checks at the 88% goal")
    order = s["sensitivity"]["order"]
    changed = sum(item["changed_answers"] for item in order)
    decisions = sum(item["decisions"] for item in order)
    lines = [f"Model ordering: relabelling the four models in {len(order) // (2 * 5)} random orders changed "
             f"{changed} of {decisions:,} answers ({changed / decisions:.2%}). CaMVo orders subsets by cost, not "
             "by model label; the rare differences most likely come from floating-point rounding in subset sums."]
    for name in VARIANTS:
        draws = [item for item in s["sensitivity"]["cost"] if item["variant"] == name]
        acc = [item["perturbed"]["accuracy"] - item["base"]["accuracy"] for item in draws]
        usd = [item["perturbed"]["cost"] - item["base"]["cost"] for item in draws]
        lines.append(f"Cost estimates ({name}): multiplying each model's decision cost by a random factor "
                     f"between 0.67 and 1.5 changed fold accuracy by {100 * min(acc):+.2f} to {100 * max(acc):+.2f} "
                     f"pp and true cost by {min(usd):+.2f} to {max(usd):+.2f} USD per 1,000 "
                     f"({s['sensitivity_orders']} orders per draw).")
    bullets(page, lines, size=8.4)
    page.section("Step-5 extensions: results")
    ctx88, corr88 = (find(s, name, 0.88)["multiple_choice"] for name in EXTENSIONS)
    cal90 = find(s, VARIANTS[1], 0.90)["multiple_choice"]
    ext90 = max((find(s, name, 0.90)["multiple_choice"] for name in EXTENSIONS), key=lambda r: r["accuracy"])
    br = best_ext["multiple_choice"]
    page.paragraph(
        f"At the 88% goal, contextual reliability lowered cost from {cost(calib88['multiple_choice']['cost'])} to "
        f"{cost(ctx88['cost'])} with accuracy {pct(ctx88['accuracy'])} (calibrated CaMVo: "
        f"{pct(calib88['multiple_choice']['accuracy'])}), and correlation-aware confidence reached "
        f"{pct(corr88['accuracy'])} for {cost(corr88['cost'])}. At the 90% goal the best extension reached "
        f"{pct(ext90['accuracy'])} for {cost(ext90['cost'])}, below calibrated CaMVo's {pct(cal90['accuracy'])} for "
        f"{cost(cal90['cost'])}. The correlation-aware variant is the best calibrated (expected "
        f"{s['reliability'][EXTENSIONS[1]]['mean_confidence']:.1%}, achieved "
        f"{s['reliability'][EXTENSIONS[1]]['accuracy']:.1%}), but no variant beats fixed Gemini. The best "
        f"extension point at or below Gemini's cost is {best_ext['method']} at the {best_ext['goal']:.0%} "
        f"goal: {pct(br['accuracy'])} for {cost(br['cost'])}, {pp_interval(br)} pp.", size=8.6, bold=True)
    source = page.paragraph("Elumar, Tekin and Yagan. Cost-aware LLM-based Online Dataset Annotation. NeurIPS 2025.",
                            color="#315ea8", size=8.3)
    source.set_url(PAPER)
    page.finish(pdf, s, "Direction 3  |  3 of 3")


REPORTS = {
    "1": ("Direction1_Contextual_Router.pdf", "Direction 1: Contextual router", direction1_report),
    "2": ("Direction2_Sequential_Querying.pdf", "Direction 2: Sequential querying", direction2_report),
    "3": ("Direction3_CaMVo.pdf", "Direction 3: CaMVo", direction3_report),
}


def render(direction, summary_path, output_dir):
    name, title, report = REPORTS[direction]
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    content = BytesIO()
    with mpl.rc_context({"pdf.fonttype": 42}):
        with PdfPages(content, metadata={"Title": title,
                                         "Subject": f"{summary['source']} SHA-256 {summary['source_sha256']}"}) as pdf:
            report(pdf, summary)
    path = Path(output_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.getvalue())
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directions", nargs="+", choices=sorted(REPORTS))
    parser.add_argument("--input-dir", type=Path, default=Path("bandit/output/directions"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/full_mmmu"))
    args = parser.parse_args(argv)
    for direction in args.directions:
        print(render(direction, args.input_dir / f"direction{direction}.json", args.output_dir))


if __name__ == "__main__":
    main()
