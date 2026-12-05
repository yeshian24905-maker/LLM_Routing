"""Compact PDF reports for the three held-out routing experiments."""

from io import BytesIO
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .routing_trials import PRIMARY_TARGET, frontier


INK = "#142638"
MUTED = "#485d6f"
TEAL = "#106859"
BLUE = "#315ea8"
LINE = "#dae3e9"
TINT = "#eff6f6"
PAPER = "https://arxiv.org/html/2505.15101v2#S3"
WIDTH, HEIGHT = 595, 842
MARGIN = 43
CONTENT = WIDTH - 2 * MARGIN


class Page:
    def __init__(self, title, subtitle):
        self.figure = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=72, facecolor="white")
        self.renderer = FigureCanvasAgg(self.figure).get_renderer()
        self.y = HEIGHT - 47
        self.paragraph(title, size=22, bold=True, gap=6)
        self.paragraph(subtitle, color=MUTED, gap=15)

    def text(self, x, y, value, size, color=INK, bold=False):
        return self.figure.text(
            x / WIDTH, y / HEIGHT, value, fontsize=size, color=color, va="top",
            family="DejaVu Sans", weight="bold" if bold else "normal", linespacing=1.3, parse_math=False,
        )

    def wrapped(self, value, width, size, bold=False):
        font = FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")
        lines, current = [], ""
        for word in str(value).split():
            trial = f"{current} {word}".strip()
            if current and self.renderer.get_text_width_height_descent(trial, font, False)[0] > width:
                lines.append(current)
                current = word
            else:
                current = trial
        return lines + [current]

    def paragraph(self, value, *, size=9.45, color=INK, bold=False, gap=8):
        lines = self.wrapped(value, CONTENT, size, bold)
        item = self.text(MARGIN, self.y, "\n".join(lines), size, color, bold)
        self.y -= len(lines) * size * 1.29 + gap
        return item

    def section(self, title):
        self.paragraph(title, size=12.1, bold=True, gap=7)

    def table(self, header, rows, widths, highlight=(), size=8.45):
        widths = [CONTENT * width / sum(widths) for width in widths]
        for rank, row in enumerate((header, *rows)):
            bold = rank == 0 or rank - 1 in highlight
            wrapped = [self.wrapped(cell, width - 10, size, bold)
                       for cell, width in zip(row, widths, strict=True)]
            height = max(map(len, wrapped)) * size * 1.27 + 6.5
            if rank == 0 or rank - 1 in highlight:
                self.figure.patches.append(Rectangle(
                    (MARGIN / WIDTH, (self.y - height) / HEIGHT), CONTENT / WIDTH, height / HEIGHT,
                    transform=self.figure.transFigure, facecolor=TINT, linewidth=0, zorder=0,
                ))
            x = MARGIN
            for lines, width in zip(wrapped, widths, strict=True):
                self.text(x + 5, self.y - 3, "\n".join(lines), size, bold=bold)
                x += width
            self.y -= height
            self.figure.add_artist(Line2D(
                (MARGIN / WIDTH, (WIDTH - MARGIN) / WIDTH), (self.y / HEIGHT, self.y / HEIGHT),
                transform=self.figure.transFigure, linewidth=0.45, color=LINE,
            ))
        self.y -= 9

    def chart(self, height):
        left = MARGIN + 38
        axis = self.figure.add_axes([
            left / WIDTH, (self.y - height - 4) / HEIGHT, (CONTENT - 45) / WIDTH, height / HEIGHT,
        ])
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(LINE)
        axis.grid(axis="y", color=LINE, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8, colors=MUTED, length=2)
        axis.set_xlabel("USD per 1,000 questions", fontsize=8.4, color=MUTED)
        axis.set_ylabel("Accuracy (%)", fontsize=8.4, color=MUTED)
        self.y -= height + 35
        return axis

    def finish(self, pdf, summary, page_label):
        if self.y < 42:
            raise ValueError(f"Report page overflows at {page_label} ({self.y:.1f} pt)")
        self.text(MARGIN, 31, f"{summary['source']}  |  {summary['questions']:,} questions  |  "
                  f"Offline, {summary['network_attempts']} connection attempts  |  {page_label}", 7.8, MUTED)
        self.figure.canvas.draw()
        for item in self.figure.texts:
            bound = item.get_window_extent(self.renderer)
            if not (0 <= bound.x0 <= bound.x1 <= WIDTH and 0 <= bound.y0 <= bound.y1 <= HEIGHT):
                raise ValueError(f"Text outside report page: {item.get_text()}")
        pdf.savefig(self.figure)


def cost(value):
    return f"\N{DOLLAR SIGN}{value:.2f}"


def pp_interval(row):
    low, high = row["accuracy_interval"]
    return f"{row['delta_accuracy'] * 100:+.2f} [{low * 100:+.2f}, {high * 100:+.2f}]"


def dollar_interval(row):
    low, high = row["cost_interval"]
    return f"[{low:+.2f}, {high:+.2f}]"


def primary(variant):
    return next(row for row in variant["settings"] if row["goal"] == PRIMARY_TARGET)


def subtitle(summary):
    return (f"{summary['test_mc']:,} held-out multiple-choice questions  |  "
            f"{summary['validation_mc']:,} validation questions  |  Saved-answer replay")


def contextual_report(pdf, summary):
    variants = summary["contextual"]
    logistic = primary(variants["Logistic regression"])["test"]
    gemini = summary["baselines"]["Fixed Gemini"]
    saving = 1 - logistic["cost"] / gemini["cost"]
    page = Page("Contextual routing", subtitle(summary))
    page.paragraph(
        f"At the 88% validation goal, logistic routing reached {logistic['accuracy']:.2%} on test "
        f"for {cost(logistic['cost'])} per 1,000 questions, {saving:.0%} below fixed Gemini's cost. "
        f"The paired accuracy change was {pp_interval(logistic)} percentage points.",
        size=11, bold=True, gap=13,
    )
    page.section("Held-out comparison at the 88% operating point")
    rows = [(name, primary(variant)["test"]) for name, variant in variants.items()]
    rows += [(name, summary["baselines"][name])
             for name in ("Train-only subject router", "Fixed Gemini")]
    page.table(("Policy", "Accuracy", "USD / 1k", "Accuracy change vs Gemini, pp [95% CI]"), [
        (name, f"{row['accuracy']:.2%}", cost(row["cost"]), pp_interval(row)) for name, row in rows
    ], (2.8, 0.95, 1, 2.5), highlight=(0,))

    page.section("Validation accuracy–cost frontier")
    axis = page.chart(95)
    for (name, variant), color in zip(variants.items(), (TEAL, BLUE), strict=True):
        axis.plot([point[0] for point in variant["frontier"]],
                  [point[1] * 100 for point in variant["frontier"]],
                  color=color, marker=".", markersize=3, linewidth=1.25, label=name)
    axis.axhline(88, color=MUTED, alpha=0.45, linewidth=0.8, linestyle="--")
    axis.legend(loc="lower right", frameon=False, fontsize=7.5)

    page.section("Operating points locked on validation")
    setting_rows = []
    for left, right in zip(*(v["settings"] for v in variants.values()), strict=True):
        def setting(row):
            star = "" if row["validation_feasible"] else "*"
            return (f"{row['penalty']:.4f}{star} / {row['validation']['accuracy']:.2%} / "
                    f"{row['test']['accuracy']:.2%} / {cost(row['test']['cost'])}")
        setting_rows.append((f"{left['goal']:.0%}", setting(left), setting(right)))
    page.table(("Goal", "Logistic  λ / val. / test / USD", "Boosting  λ / val. / test / USD"),
               setting_rows, (0.65, 3, 3), highlight=(1,))
    page.paragraph("* Validation shortfall. The row uses the highest-validation-accuracy setting.",
                   size=8.2, color=MUTED)

    page.section("Model choices and rescue cases at the 88% goal")
    diagnostics = []
    gemini_index = summary["models"].index("Gemini")
    for name, row in rows[:2]:
        alternatives = summary["test_mc"] * (1 - row["query_rates"][gemini_index])
        precision = row["rescued"] / alternatives if alternatives else 0
        diagnostics.append((name, *(f"{rate:.1%}" for rate in row["query_rates"]),
                            f"{row['rescued']:.0f}/{row['rescue_pool']}",
                            f"{precision:.1%} / {row['rescue_recall']:.1%}"))
    page.table(("Policy", *summary["models"], "Rescued", "Precision / recall"), diagnostics,
               (2.0, 0.65, 0.68, 0.7, 0.6, 0.72, 1.5))
    page.paragraph(
        "One model is selected per question by predicted correctness minus λ times normalized cost. "
        "The train-only predictors use subject, format, prompt length, option count, formula and number counts, "
        "and image indicators. Three-fold sigmoid calibration uses training only. Mean test Brier scores "
        f"were {variants['Logistic regression']['brier']:.3f} and {variants['Gradient boosting']['brier']:.3f}. "
        "Rescue precision counts recovered Gemini misses per non-Gemini choice. Recall uses all "
        f"{logistic['rescue_pool']} recoverable misses.",
        size=8.65,
    )
    page.paragraph(
        f"Open-response check ({summary['test_open']} questions) found "
        f"{variants['Logistic regression']['open']['accuracy']:.2%} for logistic routing, "
        f"{variants['Gradient boosting']['open']['accuracy']:.2%} for boosting, and "
        f"{summary['open_gemini']['accuracy']:.2%} for fixed Gemini. "
        f"Logistic cost change was {logistic['cost'] - gemini['cost']:+.2f} USD per 1,000 "
        f"{dollar_interval(logistic)} using the paired bootstrap.",
        size=8.65,
    )
    page.finish(pdf, summary, "Contextual experiment")


def sequential_report(pdf, summary):
    result = summary["sequential"]
    choice = result["chosen"]
    winner = result["rows"][choice]["test"]
    gemini = summary["baselines"]["Fixed Gemini"]
    saving = 1 - winner["cost"] / gemini["cost"]
    page = Page("Sequential querying", subtitle(summary))
    page.paragraph(
        f"The validation-selected {choice} reached {winner['accuracy']:.2%} at "
        f"{cost(winner['cost'])} per 1,000 questions, {saving:.0%} below fixed Gemini's cost. "
        f"It averaged {winner['calls']:.2f} queries per prompt.",
        size=11, bold=True, gap=12,
    )
    page.section("Cascade variants and voting baselines")
    comparisons = [(name, row["validation"]["accuracy"], row["test"])
                   for name, row in result["rows"].items()]
    comparisons += [(name, None, summary["baselines"][name]) for name in
                    ("Fixed Gemini", "Fixed three-model vote", "Four-model weighted vote")]
    gemini_index, sonnet_index = (summary["models"].index(name) for name in ("Gemini", "Sonnet"))
    page.table(("Policy", "Val. acc.", "Test acc.", "USD / 1k", "Calls", "Gemini", "Sonnet"), [
        (name, f"{validation:.2%}" if validation is not None else "—",
         f"{row['accuracy']:.2%}", cost(row["cost"]), f"{row['calls']:.2f}",
         f"{row['query_rates'][gemini_index]:.1%}", f"{row['query_rates'][sonnet_index]:.1%}")
        for name, validation, row in comparisons
    ], (3.2, 0.92, 0.95, 0.96, 0.62, 0.82, 0.82),
        highlight=(list(result["rows"]).index(choice),), size=8.0)
    page.paragraph(
        f"Paired change versus Gemini with 95% bootstrap intervals was {pp_interval(winner)} pp and "
        f"{winner['cost'] - gemini['cost']:+.2f} USD per 1,000 {dollar_interval(winner)}. "
        f"The cascade recovered {winner['rescued']:.0f} Gemini misses and lost "
        f"{winner['lost']:.0f} Gemini successes. Among escalations, "
        f"{winner['false_escalation']:.1%} had a correct vote in the initial pair.",
        size=8.75,
    )
    page.section("Held-out agreement across every pair and trio")
    page.table(("Model subset", "Unanimous valid votes", "Accuracy when unanimous"), [
        (row["models"], f"{row['agreement']:.2%} ({row['agreements']:,})",
         f"{row['accuracy_when_agree']:.2%}" if row["accuracy_when_agree"] is not None else "—")
        for row in result["agreement"]
    ], (2.8, 1.35, 1.5), highlight=tuple(i for i, row in enumerate(result["agreement"])
                                      if row["models"] == "Haiku + Luna"), size=8.05)
    page.paragraph(
        "A valid matching pair stops the replay. A disagreement or abstention reveals the third vote. "
        "A two-vote majority stops the cascade. The final fallback uses Gemini or buys Sonnet and "
        "applies train-weighted plurality. Validation selected the highest accuracy within Gemini's cost. "
        "The last two columns give model query rates, including any initial queries.",
        size=8.65,
    )
    page.paragraph(
        f"Exploratory open-response replay ({summary['test_open']} questions) used exact normalized "
        f"text agreement and reached {result['open']['accuracy']:.2%} at {cost(result['open']['cost'])} "
        f"per 1,000. Fixed Gemini reached {summary['open_gemini']['accuracy']:.2%} on that subset.",
        size=8.65,
    )
    page.finish(pdf, summary, "Sequential experiment")


def camvo_report(pdf, summary):
    agreement, calibrated = summary["camvo"].values()
    first, second = primary(agreement)["test"], primary(calibrated)["test"]
    gemini = summary["baselines"]["Fixed Gemini"]
    page = Page("Cost-aware majority voting", subtitle(summary))
    page.paragraph(
        f"At the 88% goal, agreement-only CaMVo averaged {first['accuracy']:.2%} at "
        f"{cost(first['cost'])} per 1,000 questions. Training-label calibration reached "
        f"{second['accuracy']:.2%} at {cost(second['cost'])}. Fixed Gemini scored "
        f"{gemini['accuracy']:.2%} at {cost(gemini['cost'])}.",
        size=11, bold=True, gap=13,
    )
    page.section("Locked test results over 30 matched question orders")
    rows = []
    for variant_name, variant in zip(("Agreement", "Calibrated"), (agreement, calibrated), strict=True):
        for row in variant["settings"]:
            measured = row["test"]
            star = "" if row["validation_feasible"] else "*"
            rows.append((variant_name, f"{row['goal']:.0%}{star}", f"{row['delta']:.3f} / {row['minimum']}",
                         f"{row['validation']['accuracy']:.2%}",
                         f"{measured['accuracy']:.2%} ± {measured['accuracy_sd'] * 100:.2f}",
                         cost(measured["cost"]), f"{measured['calls']:.2f}",
                         f"{measured['passes'][str(row['goal'])]}/30"))
    page.table(("Mode", "Goal", "δ / min.", "Val. acc.", "Test acc. ± SD (pp)", "USD / 1k", "Calls", "Passes"),
               rows, (1.25, 0.65, 0.88, 0.86, 1.58, 0.9, 0.58, 0.65), highlight=(1, 5), size=8.0)
    page.paragraph(
        "* Validation shortfall. The row uses the highest-validation-accuracy setting. "
        "Passes count orders meeting the displayed accuracy goal.",
        size=8.7, color=MUTED,
    )
    page.section("Accuracy, cost and correlated errors")
    correlations = [row["correlation"] for row in summary["error_correlation"]]
    page.paragraph(
        f"At the 88% goal, paired accuracy changes against Gemini were {pp_interval(first)} pp for "
        f"agreement-only and {pp_interval(second)} pp for calibrated CaMVo. USD changes per 1,000 "
        f"were {first['cost'] - gemini['cost']:+.2f} {dollar_interval(first)} and "
        f"{second['cost'] - gemini['cost']:+.2f} {dollar_interval(second)}. "
        f"Observed error correlations ranged from {min(correlations):.2f} to {max(correlations):.2f}. "
        "The confidence calculation uses the paper's conditional-independence assumption.",
    )
    page.paragraph(
        f"Using recorded charges for the same queries gave known costs of {cost(first['recorded_cost'])} "
        f"and {cost(second['recorded_cost'])} per 1,000 for the two modes. Each order averaged "
        f"{first['missing_charges']:.2f} and {second['missing_charges']:.2f} missing charges, respectively.",
        size=8.9,
    )
    query_rates = [
        ", ".join(f"{model} {rate:.1%}" for model, rate in zip(summary["models"], row["query_rates"], strict=True))
        for row in (first, second)
    ]
    page.paragraph(
        f"Query rates at the 88% goal were {query_rates[0]} in agreement-only CaMVo and "
        f"{query_rates[1]} after calibration. Cost SD across orders was {cost(first['cost_sd'])} "
        f"and {cost(second['cost_sd'])} per 1,000, respectively.",
        size=8.8,
    )
    page.section("Algorithm and offline setup")
    page.paragraph(
        "The replay follows Algorithm 1 and Appendix D using LinUCB agreement estimates, a "
        "Beta-mixture lower bound, the Beta-CDF subset approximation and weighted votes. The "
        "subset gate follows Eq. (4) and applies δ to estimated voting confidence. Training-only "
        "TF–IDF/SVD prompt vectors have 32 dimensions. Costs use mean known training charges.",
    )
    page.paragraph(
        "Agreement-only states start cold. The calibrated mode initializes from training labels and "
        "both modes update from queried votes and the selected answer during validation and test. "
        "The confidence threshold and minimum vote count were chosen over three validation orders. "
        "The 30 test orders use seeds 72–101 and each starts from the locked initial state. "
        "Correctness is scored independently of the policy.",
    )
    page.paragraph(
        f"On {summary['test_open']} open responses, exact normalized agreement gave "
        f"{agreement['open']['accuracy']:.2%} and {calibrated['open']['accuracy']:.2%} for the two modes.",
        size=8.85,
    )
    source = page.paragraph("Elumar, Tekin and Yagan. Cost-aware LLM-based Online Dataset Annotation. "
                            "NeurIPS 2025, Algorithm 1 and Appendix D.", color=BLUE, size=8.9)
    source.set_url(PAPER)
    page.finish(pdf, summary, "CaMVo experiment  |  1 of 2")

    page = Page("Shared held-out comparison", subtitle(summary))
    methods = list(summary["baselines"].items()) + [
        ("Contextual logistic (88% goal)", primary(summary["contextual"]["Logistic regression"])["test"]),
        ("Contextual boosting (88% goal)", primary(summary["contextual"]["Gradient boosting"])["test"]),
        ("Validation-selected cascade", summary["sequential"]["rows"][summary["sequential"]["chosen"]]["test"]),
        ("Agreement-only CaMVo (88% goal)", first),
        ("Label-calibrated CaMVo (88% goal)", second),
    ]
    comparison = [(name, f"{row['accuracy']:.2%}", cost(row["cost"]), f"{row['calls']:.2f}",
                   pp_interval(row)) for name, row in methods]
    comparison.append(("Question-level oracle (reference)", f"{summary['oracle']:.2%}", "—", "—", "—"))
    page.section("Locked operating points and baselines")
    page.table(("Policy", "Accuracy", "USD / 1k", "Calls", "Change vs Gemini, pp [95% CI]"),
               comparison, (3.3, 0.9, 0.95, 0.65, 2.23), highlight=(2, 7), size=8.15)
    page.section("Accuracy–cost frontier of reported policies")
    axis = page.chart(123)
    points = [(row["cost"], row["accuracy"]) for _, row in methods]
    pareto = frontier(points)
    axis.plot([x for x, _ in pareto], [100 * y for _, y in pareto], color=TEAL,
              linewidth=1.3, label="Observed frontier")
    for name, row in methods:
        axis.scatter(row["cost"], 100 * row["accuracy"], color=BLUE if name == "Fixed Gemini" else TEAL,
                     s=22, edgecolors="white", linewidths=0.55, zorder=3)
    for name in ("Fixed Gemini", "Contextual logistic (88% goal)", "Validation-selected cascade"):
        row = dict(methods)[name]
        short = name.split(" (")[0].replace("Validation-selected ", "")
        offset = (-6, 7) if name.startswith("Contextual") else (4, -13 if short == "cascade" else 6)
        axis.annotate(short, (row["cost"], 100 * row["accuracy"]), xytext=offset,
                      textcoords="offset points", fontsize=7.3, color=MUTED,
                      ha="right" if name.startswith("Contextual") else "left")
    axis.legend(loc="lower right", frameon=False, fontsize=7.5)
    counts = summary["split_sizes"]
    page.paragraph(
        f"The frozen split contains {counts['train']:,} training, {counts['validation']:,} validation and "
        f"{counts['test']:,} test IDs. We stratified by subject and format, pooling sparse strata by "
        f"format. All methods draw from {summary['saved_answers']:,} saved responses scored against "
        f"{summary['source']} with the same option-aware automatic grader. "
        f"Model API calls and network connection attempts were {summary['network_attempts']}.",
        size=8.85,
    )
    page.paragraph(
        "Intervals use 2,000 paired bootstrap resamples of question IDs relative to fixed Gemini. "
        "CaMVo uses the per-question mean across matched orders and reports order SD on page 1. "
        "The oracle uses access to correctness across all four saved responses as an upper reference.",
        size=8.85,
    )
    page.paragraph(f"Automatic scoring flagged {summary['review_flags']:,} saved responses for review, "
                   "mostly in the open-response subset.", size=8.2, color=MUTED)
    page.finish(pdf, summary, "CaMVo experiment  |  2 of 2")


def render_reports(summary, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = (
        ("MMMU_Contextual_Routing.pdf", "MMMU contextual routing", contextual_report),
        ("MMMU_Sequential_Querying.pdf", "MMMU sequential querying", sequential_report),
        ("MMMU_CaMVo.pdf", "MMMU cost-aware majority voting", camvo_report),
    )
    rendered = []
    with mpl.rc_context({"pdf.fonttype": 42}):
        for name, title, render in reports:
            content = BytesIO()
            with PdfPages(content, metadata={
                "Title": title, "Subject": f"{summary['source']} SHA-256 {summary['source_sha256']}",
            }) as pdf:
                render(pdf, summary)
            rendered.append((output_dir / name, content.getvalue()))
    for path, content in rendered:
        path.write_bytes(content)
    return [path.resolve() for path, _ in rendered]
