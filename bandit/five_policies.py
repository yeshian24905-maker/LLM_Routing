"""Paired offline comparison of five online routing policies on all questions of result_all.csv.

Policies: original FT-UCB, tight FT-UCB, FT KL-UCB, domain primal-dual Thompson sampling and
subject-prior primal-dual. Each round a policy picks one model for the question, then sees only
that model's saved correctness (bandit feedback). All policies replay the same question orders.

    python -m bandit.five_policies run       # experiments -> bandit/output/five-policies/summary.json
    python -m bandit.five_policies report    # PDF -> artifacts/full_mmmu/Five_Routing_Policies.pdf
"""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from question_features.predict import cross_fit

from .compare import network_disabled
from .domain_compare import GlobalFT
from .domain_oracle import oracle_routing
from .domain_thompson import DomainPrimalDualThompson
from .full_mmmu import assign_folds
from .prior_thompson import PriorPrimalDualThompson
from .routing_trial_reports import CONTENT, HEIGHT, INK, LINE, MUTED, WIDTH, Page, cost
from .routing_trial_reports import MARGIN as PAGE_MARGIN
from .routing_trials import MODEL_NAMES, TEST_SEEDS, load_dataset

TARGETS = (0.80, 0.825, 0.85, 0.89)
SAFETY = 0.0025  # internal-target margin for the primal-dual runs
DOMAIN_KAPPA = 50
POLICIES = ("Subject-prior primal-dual", "Domain primal-dual Thompson sampling", "FT KL-UCB",
            "Tight FT-UCB", "Original FT-UCB")
PRIMAL_DUAL = POLICIES[:2]


def make_policy(name, models, costs, target, seed, priors):
    if name == "Original FT-UCB":
        return GlobalFT(models, costs, target, "ucb_original", f"ft:{seed}")
    if name == "Tight FT-UCB":
        return GlobalFT(models, costs, target, "ucb_tight", f"ft:{seed}")
    if name == "FT KL-UCB":
        return GlobalFT(models, costs, target, "kl_ucb", f"ft:{seed}")
    if name == "Domain primal-dual Thompson sampling":
        return DomainPrimalDualThompson(models, costs, target, kappa=DOMAIN_KAPPA, eta=1.0, lambda0=0.0,
                                        seed=f"ts:{seed}")
    if name == "Subject-prior primal-dual":
        return PriorPrimalDualThompson(models, costs, target, priors, kappa=math.inf, eta=1.0, lambda0=0.0,
                                       seed=f"ts:{seed}")
    raise ValueError(name)


def replay_once(policy, order, ids, subjects, correct, column, unit_cost):
    hits, spent = 0, 0.0
    picks = {model: 0 for model in column}
    for index in order:
        qid, subject = ids[index], subjects[index]
        model = policy.select(subject, qid)
        outcome = int(correct[index, column[model]])
        policy.update(subject, model, outcome, qid)
        hits += outcome
        spent += unit_cost[model]
        picks[model] += 1
    n = len(order)
    return hits / n, spent / n * 1000, {model: count / n for model, count in picks.items()}


def run(results, metadata_dir, folds_path, progress=print):
    with network_disabled() as attempts:
        data = load_dataset(results, metadata_dir)
        folds = assign_folds(data, folds_path)
        models = list(data.models)
        names = dict(MODEL_NAMES)
        column = {model: arm for arm, model in enumerate(models)}
        costs = {model: float(np.nanmean(data.charges[:, arm])) for model, arm in column.items()}
        correct = data.correct.astype(int)
        splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(folds.max() + 1)]
        predicted = cross_fit("subject", correct.astype(float), data.subjects, splits)
        priors = {qid: {model: float(predicted[i, column[model]]) for model in models}
                  for i, qid in enumerate(data.ids)}

        runs = []
        settings = [(name, target, target) for name in POLICIES for target in TARGETS]
        settings += [(name, target, target + SAFETY) for name in PRIMAL_DUAL for target in TARGETS]
        for seed in TEST_SEEDS:
            order = np.random.default_rng(seed).permutation(len(data.ids))
            for name, target, internal in settings:
                policy = make_policy(name, models, costs, internal, seed, priors)
                accuracy, spend, shares = replay_once(policy, order, data.ids, data.subjects, correct, column, costs)
                runs.append({"policy": name, "target": target, "internal_target": internal, "seed": int(seed),
                             "accuracy": accuracy, "cost": spend,
                             "shares": {names[m]: v for m, v in shares.items()}})
            progress(f"order {seed} done ({seed - TEST_SEEDS[0] + 1}/{len(TEST_SEEDS)})")

        table = {qid: {model: SimpleNamespace(correct=int(correct[i, column[model]])) for model in models}
                 for i, qid in enumerate(data.ids)}
        domains = dict(zip(data.ids, data.subjects))
        oracle = {}
        for target in TARGETS:
            for scope, per_domain in (("global", False), ("subject", True)):
                result = oracle_routing(table, domains, models, costs, target, per_domain)
                oracle[f"{scope}:{target}"] = None if result["cost_usd"] is None else result["cost_usd"] * 1000
        fixed = {names[m]: {"accuracy": float(correct[:, column[m]].mean()), "cost": costs[m] * 1000}
                 for m in models}
    aggregates = []
    for name, target, internal in settings:
        group = [r for r in runs if (r["policy"], r["target"], r["internal_target"]) == (name, target, internal)]
        acc = np.array([r["accuracy"] for r in group])
        usd = np.array([r["cost"] for r in group])
        aggregates.append({
            "policy": name, "target": target, "internal_target": internal, "orders": len(group),
            "accuracy": float(acc.mean()), "accuracy_sd": float(acc.std(ddof=1)),
            "cost": float(usd.mean()), "cost_sd": float(usd.std(ddof=1)),
            "passes": int((acc >= target).sum()),
            "shares": {m: float(np.mean([r["shares"][m] for r in group])) for m in names.values()},
        })
    return {
        "source": results.name, "source_sha256": data.source_hash, "questions": len(data.ids),
        "multiple_choice": int((data.kinds == "multiple-choice").sum()), "subjects": len(set(data.subjects)),
        "network_attempts": len(attempts), "orders": len(TEST_SEEDS), "seeds": [int(s) for s in TEST_SEEDS],
        "targets": list(TARGETS), "margin": SAFETY, "domain_kappa": DOMAIN_KAPPA,
        "prices_per_1k": {names[m]: costs[m] * 1000 for m in models}, "fixed": fixed, "oracle": oracle,
        "aggregates": aggregates,
    }


# ------------------------------------------------------------------ report

PASS_ALL, PASS_SOME, PASS_NONE = "#257de0", "#f2a600", "#c3ccd3"
REFERENCE = "#8c8c8c"
SUBJECT_PD, DOMAIN_TS = PRIMAL_DUAL
# Rows of the result tables and chart: (label, policy, with safety margin).
ROWS = (("Subject-prior PD + margin", SUBJECT_PD, True), ("Domain PD-TS + margin", DOMAIN_TS, True),
        ("Subject-prior PD", SUBJECT_PD, False), ("Domain PD-TS", DOMAIN_TS, False),
        ("FT KL-UCB", "FT KL-UCB", False), ("Tight FT-UCB", "Tight FT-UCB", False),
        ("Original FT-UCB", "Original FT-UCB", False))
SHOWN = (0.825, 0.85, 0.89)


def agg(summary, name, target, margin=False):
    internal = target + summary["margin"] if margin else target
    return next(a for a in summary["aggregates"] if a["policy"] == name and a["target"] == target
                and abs(a["internal_target"] - internal) < 1e-12)


def label(target):
    return f"{target:.1%}".replace(".0%", "%")


def span(values, fmt):
    low, high = min(values), max(values)
    return fmt(low) if fmt(low) == fmt(high) else f"{fmt(low)}–{fmt(high)}"


def cost_chart(page, s, targets, height=128):
    """Horizontal cost bars per policy, one panel per target, coloured by how often the target was met."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    names = 104
    gap = 20
    width = (CONTENT - names - gap * (len(targets) - 1)) / len(targets)
    top = page.y - 34
    handles = [Patch(color=PASS_ALL, label=f"Met target in all {s['orders']} orders"),
               Patch(color=PASS_SOME, label="In some orders"), Patch(color=PASS_NONE, label="In no order"),
               Line2D([], [], color=REFERENCE, linewidth=1, linestyle=(0, (3, 2)),
                      label="Cheapest hindsight mix, per subject"),
               Line2D([], [], color=REFERENCE, linewidth=1, linestyle=(0, (1, 1.5)), label="... global")]
    page.figure.legend(handles=handles, loc="upper left", ncol=5, frameon=False, fontsize=6.9,
                       bbox_to_anchor=(PAGE_MARGIN / WIDTH, (page.y + 2) / HEIGHT), handlelength=1.8,
                       columnspacing=1.2, handletextpad=0.5, borderaxespad=0, labelcolor=MUTED)
    for index, target in enumerate(targets):
        left = PAGE_MARGIN + names + index * (width + gap)
        axis = page.figure.add_axes([left / WIDTH, (top - height) / HEIGHT, width / WIDTH, height / HEIGHT])
        positions = np.arange(len(ROWS))[::-1]
        for position, (_, name, margin) in zip(positions, ROWS):
            a = agg(s, name, target, margin)
            color = PASS_ALL if a["passes"] == a["orders"] else PASS_SOME if a["passes"] else PASS_NONE
            axis.barh(position, a["cost"], height=0.62, color=color, edgecolor="white", linewidth=0.8)
            axis.text(a["cost"] + 0.06, position, f"{a['accuracy']:.2%} · {a['passes']}/{a['orders']}",
                      va="center", fontsize=6.4, color=INK, zorder=4,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
        for scope, style in (("subject", (0, (3, 2))), ("global", (0, (1, 1.5)))):
            if s["oracle"][f"{scope}:{target}"] is not None:
                axis.axvline(s["oracle"][f"{scope}:{target}"], color=REFERENCE, linewidth=1, linestyle=style)
        axis.set_xlim(0, 3.9)
        axis.set_ylim(-0.6, len(ROWS) - 0.4)
        axis.set_yticks(positions, [row[0] for row in ROWS] if index == 0 else [])
        axis.set_title(f"Target {label(target)}" + ("" if s["oracle"][f"subject:{target}"] is not None
                                                       else " (unreachable)"),
                       fontsize=8.2, color=INK, loc="left", pad=4, fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(LINE)
        axis.grid(axis="x", color=LINE, linewidth=0.5)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=7.2, colors=MUTED, length=2)
        axis.set_xlabel("USD per 1,000 questions", fontsize=7.4, color=MUTED)
    page.y = top - height - 30


def report(pdf, summary):
    s = summary
    fixed, oracle, orders = s["fixed"], s["oracle"], s["orders"]
    margin_pp = 100 * s["margin"]
    models = sorted(fixed, key=lambda m: fixed[m]["cost"])
    reachable = [t for t in SHOWN if oracle[f"subject:{t}"] is not None]
    a = {(row, t): agg(s, name, t, margin) for row, name, margin in ROWS for t in TARGETS}
    passing = [row for row, _, _ in ROWS if all(a[row, t]["passes"] == orders for t in reachable)]
    best = min(passing, key=lambda row: sum(a[row, t]["cost"] for t in reachable))
    ft_rows = [row for row, name, _ in ROWS if name not in PRIMAL_DUAL]
    ft_safe = [row for row in ft_rows if a[row, 0.85]["passes"] == orders]
    ft85 = min(ft_safe, key=lambda row: a[row, 0.85]["cost"])
    plain_pd = [row for row, name, margin in ROWS if name in PRIMAL_DUAL and not margin]
    shortfall = [100 * (t - a[row, t]["accuracy"]) for row in plain_pd for t in reachable]
    gemini = fixed["Gemini"]

    page = Page("Five online routing policies on MMMU",
                f"{s['questions']:,} questions, {s['subjects']} subjects, 4 models  |  {orders} question orders per "
                f"target  |  Offline, {s['network_attempts']} API calls")
    page.paragraph(
        f"{best.replace(' + margin', '')} with a {margin_pp:.2f}-pp safety margin was the cheapest policy that met "
        f"every reachable target in all {orders} orders. At 85% it cost {cost(a[best, 0.85]['cost'])} per 1,000 "
        f"questions, {1 - a[best, 0.85]['cost'] / a[ft85, 0.85]['cost']:.0%} less than {ft85} "
        f"({cost(a[ft85, 0.85]['cost'])}), the "
        + ("only" if len(ft_safe) == 1 else "cheapest") + " FT policy that always met 85%, and "
        f"{1 - a[best, 0.85]['cost'] / gemini['cost']:.0%} less than Gemini alone.",
        size=10.4, bold=True, gap=11)

    page.section("The routing task and test protocol")
    page.paragraph(
        "Questions arrive one at a time. For each one the router picks one of four models (Haiku, Luna, Gemini, "
        "Sonnet), pays that model's mean recorded charge, and then sees only whether that model was correct "
        "(bandit feedback). The goal is the lowest cost whose final accuracy over all "
        f"{s['questions']:,} questions reaches the target. Every policy replays the same {orders} random "
        f"question orders (seeds {s['seeds'][0]}–{s['seeds'][-1]}); an order passes if its final accuracy is "
        "at least the target. Correctness comes from the saved answers in result_all.csv (option-aware "
        "grading). No model is called.", size=8.8)

    page.section("How the five policies decide")
    page.table(("Policy", "Accuracy estimate per model", "Choice for each question"), [
        ("Original FT-UCB", "Running mean + √(2 ln t / n)", "Cheapest model whose estimate ≥ target; "
         "random if none"),
        ("Tight FT-UCB", "Running mean + √(0.5 ln t / n)", "Same rule, narrower bound"),
        ("FT KL-UCB", "Largest q with n · KL(mean ‖ q) ≤ ln t", "Same rule, Bernoulli-KL bound"),
        ("Domain PD-TS", f"Thompson draw per subject: θ ~ Beta(κm + s, κ(1 − m) + f), m = sampled overall "
         f"accuracy, s / f = subject successes / failures, κ = {s['domain_kappa']}",
         "Model minimizing cost / max cost − λ · θ"),
        ("Subject-prior PD", "Fixed: the model's accuracy in the question's subject on the other four folds, "
         "shrunk toward its overall accuracy (20 pseudo-questions)", "Model minimizing cost / max cost − λ · "
         "estimate"),
    ], (1.2, 2.75, 2.25), size=7.8)
    page.paragraph(
        "FT (fixed-threshold) policies try each model once, then send every question to the cheapest model whose "
        "optimistic accuracy bound still reaches the target. They use one model at a time and drop a cheap model "
        "only once the evidence shows it is below the target. Primal-dual (PD) policies keep an accuracy price "
        "λ = max(0, Σ(target − correct)) summed over the questions so far: λ grows while running accuracy is "
        "below the target and shrinks when it is above, so stronger models are bought only as needed and models "
        "are mixed question by question. Domain PD-TS learns subject accuracies online; subject-prior PD uses "
        "cross-fitted subject estimates (each question's estimate comes from the four folds that do not "
        f"contain it) and adapts only λ. The '+ margin' runs give a PD policy an internal target {margin_pp:.2f} "
        "pp above the goal.", size=8.6)

    page.section("Results by target")
    page.paragraph(f"Each cell: mean accuracy  |  USD per 1,000 questions  |  orders (of {orders}) meeting the "
                   "target. Bold: cheapest policy that met every reachable target in all orders.", size=8.0, color=MUTED, gap=6)
    rows = [[row, *(f"{a[row, t]['accuracy']:.2%} | {cost(a[row, t]['cost'])} | {a[row, t]['passes']}/{orders}"
                    for t in SHOWN)] for row, _, _ in ROWS]
    for scope, title in (("subject", "Hindsight mix, per subject"), ("global", "Hindsight mix, global")):
        rows.append([title, *(cost(oracle[f"{scope}:{t}"]) if oracle[f"{scope}:{t}"] is not None
                              else "unreachable" for t in SHOWN)])
    page.table(("Policy", *(f"Target {label(t)}" for t in SHOWN)), rows, (1.75, 1.45, 1.45, 1.45), size=7.7,
               highlight=(0,))
    low80 = [a[row, 0.80]["cost"] for row, _, _ in ROWS]
    page.paragraph(
        "Hindsight mixes are the cheapest randomized model mixes that meet the target on all saved outcomes "
        "(a linear program); they are references, not policies. At 80%, Haiku alone already suffices and "
        f"every policy met the target in all {orders} orders for {span(low80, cost)}. Single models: "
        + ", ".join(f"{m} {fixed[m]['accuracy']:.2%} at {cost(fixed[m]['cost'])}" for m in models) + ".",
        size=8.0, color=MUTED)
    page.finish(pdf, s, "Five routing policies  |  1 of 2")

    page = Page("What drives the differences", f"Same {orders} orders  |  Bars: mean cost; labels: mean "
                f"accuracy · orders meeting the target")
    page.section("Cost of each policy at the three informative targets")
    cost_chart(page, s, SHOWN)

    page.section("Models bought at the 85% target (share of questions)")
    page.table(("Policy", *models, "Accuracy ± SD", "USD ± SD"), [
        (row, *(f"{a[row, 0.85]['shares'][m]:.1%}" for m in models),
         f"{a[row, 0.85]['accuracy']:.2%} ± {100 * a[row, 0.85]['accuracy_sd']:.2f}",
         f"{cost(a[row, 0.85]['cost'])} ± {a[row, 0.85]['cost_sd']:.2f}") for row, _, _ in ROWS
    ], (1.75, 0.65, 0.65, 0.65, 0.65, 1.2, 1.0), size=7.6)

    page.section("Key findings")
    haiku = fixed["Haiku"]["accuracy"]
    stay = [a[row, 0.825]["shares"]["Haiku"] for row in ft_rows]
    top89 = max((row for row, _, _ in ROWS), key=lambda row: a[row, 0.89]["accuracy"])
    sonnet89 = max(ROWS, key=lambda r: a[r[0], 0.89]["shares"]["Sonnet"])[0]
    extra = {row: [a[row, t]["cost"] - a[row.replace(" + margin", ""), t]["cost"] for t in reachable]
             for row, _, margin in ROWS if margin}
    original, tight = a["Original FT-UCB", 0.85], a["Tight FT-UCB", 0.85]
    gaps = [a[best, t]["cost"] - oracle[f"subject:{t}"] for t in reachable]
    findings = [
        f"Mixing beats switching. PD policies combine cheap and strong models question by question, so they can "
        f"land on any reachable target. {best} cost {cost(a[best, 0.825]['cost'])} at 82.5% and "
        f"{cost(a[best, 0.85]['cost'])} at 85%: {span(gaps, cost)} above the per-subject hindsight mix "
        f"({cost(oracle['subject:0.825'])}, {cost(oracle['subject:0.85'])}) and below the best single global "
        f"mix chosen in hindsight ({cost(oracle['global:0.825'])}, {cost(oracle['global:0.85'])}), because it "
        "uses subject information.",
        f"PD needs the margin. λ is positive, and buys stronger models, only while running accuracy is below the "
        f"target, so plain PD settled {span(shortfall, lambda v: f'{v:.2f}')} pp under the goal and met it in "
        f"at most {max(a[row, t]['passes'] for row in plain_pd for t in reachable)} of {orders} orders. The "
        f"{margin_pp:.2f}-pp margin gave {orders}/{orders} at both reachable targets for "
        + " and ".join(f"+{span(v, cost)} ({row.replace(' + margin', '')})" for row, v in extra.items()) + ".",
        f"FT policies switch whole models. They leave a cheap model only once its optimistic bound drops below "
        f"the target, which takes on the order of ln t / Δ² answers (Δ = gap to the target). Haiku "
        f"({haiku:.2%}) is only {100 * (0.825 - haiku):.1f} pp below 82.5%, so all three FT policies kept "
        f"sending it {span(stay, lambda v: f'{v:.0%}')} of questions and met 82.5% in at most "
        f"{max(a[row, 0.825]['passes'] for row in ft_rows)} of {orders} orders. At 85%, Original FT-UCB kept "
        f"Haiku for {original['shares']['Haiku']:.0%} of questions ({original['accuracy']:.2%}); {ft85} "
        f"moved mostly to Gemini and overshot ({a[ft85, 0.85]['accuracy']:.2%} at {cost(a[ft85, 0.85]['cost'])}); "
        f"Tight FT-UCB landed at {tight['accuracy']:.2%} but met 85% in only {tight['passes']} of {orders} "
        "orders.",
        f"89% is unreachable. No model mix reaches it (Gemini alone: {gemini['accuracy']:.2%}). All policies "
        f"missed; {top89} came closest ({a[top89, 0.89]['accuracy']:.2%}) by moving to Gemini, while "
        f"{sonnet89} spent {a[sonnet89, 0.89]['shares']['Sonnet']:.0%} of questions on Sonnet "
        f"({fixed['Sonnet']['accuracy']:.2%}) and reached {a[sonnet89, 0.89]['accuracy']:.2%}.",
    ]
    for item in findings:
        page.paragraph(f"\N{BULLET} {item}", size=8.5, gap=4)

    page.section("Caveats")
    caveats = [
        "Subject-prior PD starts with labeled outcomes from the other four folds; Domain PD-TS and the FT "
        "policies start with no labels.",
        f"The {margin_pp:.2f}-pp margin was fixed in advance, not tuned. The spread over orders reflects question "
        "order only: one dataset, one price list.",
    ]
    for item in caveats:
        page.paragraph(f"\N{BULLET} {item}", size=8.5, gap=4)
    page.paragraph(
        f"Differences from the earlier comparison report: option-aware grading (Haiku {haiku:.2%} instead of "
        "80.98%), "
        f"and the PD margin ({margin_pp:.2f} pp) is applied at every target and reported next to the plain runs "
        "instead of being built in.", size=7.6, color=MUTED, gap=2)
    page.finish(pdf, s, "Five routing policies  |  2 of 2")


def render(summary, path):
    content = BytesIO()
    with mpl.rc_context({"pdf.fonttype": 42}):
        with PdfPages(content, metadata={"Title": "Five online routing policies on MMMU",
                                         "Subject": f"{summary['source']} SHA-256 {summary['source_sha256']}"}) as pdf:
            report(pdf, summary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.getvalue())
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("run", "report"))
    parser.add_argument("--results-csv", type=Path, default=Path("result_all.csv"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("mmmu_test_sample"))
    parser.add_argument("--folds", type=Path, default=Path("artifacts/full_mmmu/folds.csv"))
    parser.add_argument("--summary", type=Path, default=Path("bandit/output/five-policies/summary.json"))
    parser.add_argument("--pdf", type=Path, default=Path("artifacts/full_mmmu/Five_Routing_Policies.pdf"))
    args = parser.parse_args(argv)
    if args.step == "run":
        summary = run(args.results_csv, args.metadata_dir, args.folds, lambda m: print(m, flush=True))
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(args.summary)
    else:
        print(render(json.loads(args.summary.read_text(encoding="utf-8")), args.pdf))


if __name__ == "__main__":
    main()
