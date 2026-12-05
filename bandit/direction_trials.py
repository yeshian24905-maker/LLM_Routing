"""Full-MMMU experiments for the three directions of Next_Steps_Contextual_Sequential_CaMVo.docx.

Direction 1 is the contextual router, direction 2 the sequential cascade and direction 3 CaMVo.
Every experiment uses all questions of result_all.csv with the five folds of full_mmmu: each fold
is the test fold once, the next fold is the inner validation fold that selects settings, and the
other three folds train. Policies read saved answers only through SavedQuery, sockets are blocked
and no model API is called.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
from scipy.special import betaincc
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize as unit_vectors
from threadpoolctl import threadpool_limits

from .camvo import CaMVo, labeled_calibration, plurality
from .compare import network_disabled
from .data import optional_metric, read_csv
from .full_mmmu import (
    DELTAS, FOLDS, MINIMUMS, PENALTIES, Collector, assign_folds, mean_quick, quick, response_metadata,
    summarize,
)
from .routing_trials import (
    MODEL_NAMES, PRIMARY_TARGET, SPLIT_SEED, TARGETS, TEST_SEEDS, VALIDATION_SEEDS, Replay,
    agreement_by_subset, cascade, cheapest_at_target, frontier, load_dataset, replay, single_model,
)

ROUTER_TARGETS = (0.85, 0.88, 0.90)
THRESHOLDS = np.r_[0.0, np.linspace(0.5, 0.99, 50), 1.01]
STATIC_DELTAS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995)
FEATURE_SETS = ("Earlier features", "All listed features", "Listed + text embedding")
EXTRA_FEATURES = ("log input tokens (Haiku)", "log input tokens (Sonnet)", "log input tokens (Gemini)",
                  "log input tokens (Luna)", "log mean option length", "log max option length",
                  "mentions a table", "log total image megapixels", "log largest image side")
TABLE = re.compile(r"\btables?\b", re.IGNORECASE)
SENSITIVITY_ORDERS = TEST_SEEDS[:5]
ESTIMATORS = {
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(
        max_iter=80, max_leaf_nodes=8, min_samples_leaf=45,
        l2_regularization=1, early_stopping=False, random_state=SPLIT_SEED,
    ),
}


# ------------------------------------------------------------------ shared pieces

def question_records(metadata_dir, ids):
    wanted, records = set(ids), {}
    for path in sorted(metadata_dir.rglob("questions.jsonl")):
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    question = json.loads(line)
                    if question["question_id"] in wanted:
                        records[question["question_id"]] = question
    return records


def extra_features(data, records, results):
    """Pre-query features named in the plan that the earlier router did not use."""
    position = {qid: index for index, qid in enumerate(data.ids)}
    arm = {model: index for index, model in enumerate(data.models)}
    tokens = np.zeros((len(data.ids), len(data.models)))
    for _, row in read_csv(results, ("question_id", "model", "input_tokens")):
        tokens[position[row["question_id"]], arm[row["model"]]] = np.log1p(
            optional_metric(row["input_tokens"], "input_tokens") or 0.0)
    rows = []
    for qid in data.ids:
        question = records[qid]
        lengths = [len(str(option)) for option in question["options"]] or [0]
        sizes = [item.get("stored_size") or item.get("source_size") or (0, 0)
                 for item in (question.get("image_processing") or {}).values()]
        pixels = sum(width * height for width, height in sizes) / 1e6
        rows.append((np.log1p(np.mean(lengths)), np.log1p(max(lengths)), float(bool(TABLE.search(question["question"]))),
                     np.log1p(pixels), np.log1p(max((max(size) for size in sizes), default=0))))
    return np.column_stack((tokens, np.array(rows)))


def build_context(results, metadata_dir, folds_path):
    data = load_dataset(results, metadata_dir)
    folds = assign_folds(data, folds_path)
    names = tuple(MODEL_NAMES.values())
    subjects = np.array(sorted(set(data.subjects)))
    return SimpleNamespace(
        data=data, folds=folds, names=names, arm={name: i for i, name in enumerate(names)},
        prices=np.nanmean(data.charges, axis=0), mc=data.kinds == "multiple-choice", results=results,
        base=np.column_stack((data.subjects[:, None] == subjects, data.features)).astype(float),
        extra=extra_features(data, question_records(metadata_dir, data.ids), results),
        meta=response_metadata(results, data),
    )


def split(folds, k):
    inner = (k + 1) % FOLDS
    return (np.flatnonzero(folds == k), np.flatnonzero(folds == inner),
            np.flatnonzero(folds != k), np.flatnonzero((folds != k) & (folds != inner)))


def priority_from(accuracy, prices):
    return tuple(sorted(range(len(prices)), key=lambda arm: (-accuracy[arm], prices[arm], arm)))


def add_baselines(ctx, collect, test, train):
    data = ctx.data
    accuracy = data.correct[train].mean(axis=0)
    priority = priority_from(accuracy, ctx.prices)
    for arm, name in enumerate(ctx.names):
        collect.put((f"Fixed {name}", None), test, [single_model(data, test, arm)])
    best = {}
    for subject in set(data.subjects[train]):
        rows = train[data.subjects[train] == subject]
        best[subject] = max(priority, key=data.correct[rows].mean(axis=0).__getitem__)
    collect.put(("Train-fold subject router", None), test, [single_model(
        data, test, np.array([best.get(data.subjects[i], priority[0]) for i in test]))])


def evaluate(ctx, collect):
    plays = collect.finished()
    masks = {"multiple_choice": ctx.mc, "open": ~ctx.mc, "all": np.ones_like(ctx.mc)}
    rows = []
    for (method, goal), replays in plays.items():
        row = {"method": method, "goal": goal, "settings": collect.settings.get((method, goal))}
        for subset, mask in masks.items():
            row[subset] = summarize(ctx.data, replays, ctx.prices, ctx.folds, mask)
        rows.append(row)
    return plays, rows


def header(ctx, attempts):
    data = ctx.data
    return {
        "source": ctx.results.name,
        "source_sha256": data.source_hash,
        "questions": len(data.ids),
        "multiple_choice": int(ctx.mc.sum()),
        "open": int((~ctx.mc).sum()),
        "saved_answers": int(data.votes.size),
        "review_flags": data.review_flags,
        "folds": FOLDS,
        "fold_sizes": np.bincount(ctx.folds).tolist(),
        "network_attempts": len(attempts),
        "models": list(ctx.names),
        "prices_per_1k": dict(zip(ctx.names, (ctx.prices * 1000).tolist())),
        "oracle": {name: float(ctx.data.correct[mask].any(axis=1).mean())
                   for name, mask in (("multiple_choice", ctx.mc), ("open", ~ctx.mc),
                                      ("all", np.ones_like(ctx.mc)))},
    }


def text_embedding(prompts, train):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=24000, sublinear_tf=True)
    vectorizer.fit([prompts[i] for i in train])
    words = vectorizer.transform(prompts)
    return unit_vectors(TruncatedSVD(n_components=32, random_state=SPLIT_SEED).fit(words[train]).transform(words))


def correctness_probabilities(make, features, labels, source, target):
    """Sigmoid-calibrated probability that each model answers each target question correctly."""
    output = np.empty((len(target), labels.shape[1]))
    for arm in range(labels.shape[1]):
        model = CalibratedClassifierCV(make(), method="sigmoid", cv=3)
        model.fit(features[source], labels[source, arm])
        output[:, arm] = model.predict_proba(features[target])[:, 1]
    return output


# ------------------------------------------------------------------ direction 1

def penalty_choice(probability, scaled, penalty):
    return np.argmax(probability - penalty * scaled, axis=1)


def threshold_choice(probability, order, threshold):
    """Cheapest model whose predicted correctness reaches the threshold, else the most likely one."""
    passing = probability[:, order] >= threshold
    chosen = order[np.argmax(passing, axis=1)]
    none = ~passing.any(axis=1)
    chosen[none] = np.argmax(probability[none], axis=1)
    return chosen


def direction1(ctx, progress):
    data, n, k_models = ctx.data, len(ctx.data.ids), len(ctx.names)
    gemini = ctx.arm["Gemini"]
    scaled = ctx.prices / ctx.prices.max()
    order = np.argsort(ctx.prices)
    rules = {
        "penalty": (PENALTIES, lambda p, s: penalty_choice(p, scaled, s)),
        "threshold": (THRESHOLDS, lambda p, s: threshold_choice(p, order, s)),
    }
    collect = Collector(data.votes.shape)
    out_of_fold = {}
    for k in range(FOLDS):
        test, valid, train, fit = split(ctx.folds, k)
        add_baselines(ctx, collect, test, train)
        listed = np.column_stack((ctx.base, ctx.extra))
        sets = dict(zip(FEATURE_SETS, (ctx.base, listed,
                                       np.column_stack((listed, text_embedding(data.prompts, train))))))
        for feature_name, features in sets.items():
            for model_name, make in ESTIMATORS.items():
                inner = correctness_probabilities(make, features, data.correct, fit, valid)
                outer = correctness_probabilities(make, features, data.correct, train, test)
                out_of_fold.setdefault((model_name, feature_name), np.full((n, k_models), np.nan))[test] = outer
                for rule, (grid, choose) in rules.items():
                    candidates = {float(s): quick(data, ctx.prices, single_model(data, valid, choose(inner, s)),
                                                  valid, ctx.mc[valid]) for s in grid}
                    for goal in ROUTER_TARGETS:
                        setting, feasible = cheapest_at_target(candidates, goal)
                        collect.put((f"{model_name} | {feature_name} | {rule}", goal), test,
                                    [single_model(data, test, choose(outer, setting))],
                                    {"fold": k, "setting": setting, "validation_feasible": feasible,
                                     "validation": candidates[setting]})
        progress(f"direction 1: fold {k} done")

    plays, rows = evaluate(ctx, collect)
    mc_count = int(ctx.mc.sum())
    for row in rows:
        m = row["multiple_choice"]
        others = mc_count * (1 - m["query_rates"]["Gemini"])
        m["rescue_precision"] = m["rescued"] / others if others else 0.0

    mc = ctx.mc
    correct = data.correct[mc]
    rescue = ~correct[:, gemini] & correct.any(axis=1)
    quality, curves = [], {}
    for (model_name, feature_name), probability in out_of_fold.items():
        p = probability[mc]
        other = np.delete(p, gemini, axis=1).max(axis=1)
        quality.append({
            "model": model_name, "features": feature_name,
            "auc": {name: float(roc_auc_score(correct[:, a], p[:, a])) for a, name in enumerate(ctx.names)},
            "brier": {name: float(np.mean((p[:, a] - correct[:, a]) ** 2)) for a, name in enumerate(ctx.names)},
            "gemini_error_auc": float(roc_auc_score(~correct[:, gemini], 1 - p[:, gemini])),
            "rescue_auc": float(roc_auc_score(rescue, other - p[:, gemini])),
        })
        for rule, (grid, choose) in rules.items():
            points = []
            for s in grid:
                arms = choose(p, s)
                points.append((float(ctx.prices[arms].mean() * 1000), float(correct[np.arange(len(arms)), arms].mean())))
            curves[f"{model_name} | {feature_name} | {rule}"] = frontier(points)
    return {"rows": rows, "quality": quality, "curves": curves, "extra_features": list(EXTRA_FEATURES),
            "feature_sets": list(FEATURE_SETS), "rescue_pool": int(rescue.sum()), "targets": list(ROUTER_TARGETS)}


# ------------------------------------------------------------------ direction 2

PAIRS = (("Haiku", "Luna", "Gemini"), ("Haiku", "Gemini", "Luna"), ("Luna", "Gemini", "Haiku"))
ENDINGS = (("Gemini fallback", False), ("Sonnet tie-break", True))
MAIN_CASCADE = "Validation-selected cascade (Haiku + Luna first)"
STOP_NAME = "Learned stop (extension)"


def weight_schemes(accuracy):
    accuracy = np.clip(accuracy, 1e-3, 1 - 1e-3)
    return {"equal": np.ones_like(accuracy), "accuracy": accuracy, "log-odds": np.log(accuracy / (1 - accuracy))}


def cascade_name(first, second, third, ending):
    return f"{first} + {second}, then {third}; {ending}"


def direction2(ctx, progress):
    data = ctx.data
    haiku, sonnet, gemini, luna = (ctx.arm[name] for name in ("Haiku", "Sonnet", "Gemini", "Luna"))
    collect = Collector(data.votes.shape)
    agree = (data.votes[:, haiku] != "") & (data.votes[:, haiku] == data.votes[:, luna])
    stop_features = np.column_stack((ctx.base, ctx.meta[:, [haiku, luna]].reshape(len(data.ids), -1)))

    for k in range(FOLDS):
        test, valid, train, fit = split(ctx.folds, k)
        add_baselines(ctx, collect, test, train)
        inner_accuracy, outer_accuracy = data.correct[fit].mean(axis=0), data.correct[train].mean(axis=0)
        inner_priority = priority_from(inner_accuracy, ctx.prices)
        outer_priority = priority_from(outer_accuracy, ctx.prices)
        ending_scores = {}
        for first, second, third in PAIRS:
            pair, extra = (ctx.arm[first], ctx.arm[second]), ctx.arm[third]
            for ending, use_sonnet in ENDINGS:
                candidates = {
                    scheme: quick(data, ctx.prices, replay(data, valid, cascade(
                        pair, extra, gemini, sonnet, use_sonnet, weights, inner_priority)), valid, ctx.mc[valid])
                    for scheme, weights in weight_schemes(inner_accuracy).items()
                }
                best = max(candidates, key=lambda s: (candidates[s]["accuracy"], -candidates[s]["cost"]))
                route = cascade(pair, extra, gemini, sonnet, use_sonnet,
                                weight_schemes(outer_accuracy)[best], outer_priority)
                played = replay(data, test, route)
                setting = {"fold": k, "tie_break_weights": best, "validation": candidates[best],
                           "weight_candidates": candidates}
                collect.put((cascade_name(first, second, third, ending), None), test, [played], setting)
                if (first, second) == ("Haiku", "Luna"):
                    ending_scores[ending] = (candidates[best], played, best)
        chosen = max(ending_scores, key=lambda e: (ending_scores[e][0]["accuracy"], -ending_scores[e][0]["cost"]))
        collect.put((MAIN_CASCADE, None), test, [ending_scores[chosen][1]],
                    {"fold": k, "ending": chosen, "tie_break_weights": ending_scores[chosen][2],
                     "validation": ending_scores[chosen][0]})

        def three_vote(_index, ask):
            return plurality({arm: ask(arm) for arm in (haiku, luna, gemini)}, np.ones(len(ctx.names)),
                             outer_priority)

        def four_vote(_index, ask):
            return plurality({arm: ask(arm) for arm in outer_priority}, outer_accuracy, outer_priority)

        collect.put(("Fixed three-model vote", None), test, [replay(data, test, three_vote)])
        collect.put(("Four-model weighted vote", None), test, [replay(data, test, four_vote)])

        # Extension: stop on a Haiku-Luna agreement only when a training-fold classifier trusts it.
        def stop_probability(source):
            rows = source[agree[source]]
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
            model.fit(stop_features[rows], data.correct[rows, haiku])
            return model.predict_proba(stop_features)[:, 1]

        def stopper(probability, threshold, weights, priority):
            def route(index, ask):
                votes = {haiku: ask(haiku), luna: ask(luna)}
                if votes[haiku] and votes[haiku] == votes[luna] and probability[index] >= threshold:
                    return votes[haiku]
                votes[gemini] = ask(gemini)
                return votes[gemini] or plurality(votes, weights, priority)
            return route

        inner_p, outer_p = stop_probability(fit), stop_probability(train)
        grid = np.unique(np.r_[0.0, np.quantile(inner_p[valid][agree[valid]], np.linspace(0, 1, 51)), np.inf])
        candidates = {float(t): quick(data, ctx.prices, replay(data, valid, stopper(
            inner_p, t, inner_accuracy, inner_priority)), valid, ctx.mc[valid]) for t in grid}
        for goal in ROUTER_TARGETS:
            threshold, feasible = cheapest_at_target(candidates, goal)
            collect.put((STOP_NAME, goal), test,
                        [replay(data, test, stopper(outer_p, threshold, outer_accuracy, outer_priority))],
                        {"fold": k, "threshold": threshold, "validation_feasible": feasible,
                         "validation": candidates[threshold]})
        progress(f"direction 2: fold {k} done")

    plays, rows = evaluate(ctx, collect)
    mc = ctx.mc
    correct = data.correct[mc]
    for row in rows:
        method = row["method"]
        if method == MAIN_CASCADE or ", then " in method or method == STOP_NAME:
            queried = plays[(method, row["goal"])][0].queried[mc]
            if method == MAIN_CASCADE or method == STOP_NAME:
                pair = (haiku, luna)
            else:
                first, second = method.split(", then ")[0].split(" + ")
                pair = (ctx.arm[first], ctx.arm[second])
            escalated = queried.sum(axis=1) > 2
            row["multiple_choice"]["escalation"] = float(escalated.mean())
            row["multiple_choice"]["false_escalation"] = (
                float(correct[escalated][:, list(pair)].any(axis=1).mean()) if escalated.any() else 0.0)

    equivalence = {}
    for ending, _ in ENDINGS:
        answers = [plays[(cascade_name(*names, ending), None)][0].answers for names in PAIRS]
        equivalence[ending] = {
            "differing_questions": int(sum((answers[0] != other).sum() for other in answers[1:])),
        }
    three = plays[("Fixed three-model vote", None)][0].answers
    fallback = plays[(cascade_name(*PAIRS[0], "Gemini fallback"), None)][0].answers
    equivalence["three_vote_differences"] = int((three != fallback).sum())

    # Where stopping on a Haiku-Luna agreement loses Gemini's correct answers.
    agree_mc = agree[mc]
    lost = agree_mc & ~correct[:, haiku] & correct[:, gemini]
    gained = agree_mc & correct[:, haiku] & ~correct[:, gemini]
    subjects = data.subjects[mc]
    by_subject = []
    for subject in sorted(set(subjects)):
        mask = subjects == subject
        by_subject.append({"subject": subject, "questions": int(mask.sum()), "lost": int(lost[mask].sum()),
                           "gained": int(gained[mask].sum())})
    by_subject.sort(key=lambda item: (item["gained"] - item["lost"], item["subject"]))
    pair_cost = float((ctx.prices[haiku] + ctx.prices[luna]) * 1000)
    return {
        "rows": rows,
        "agreement": agreement_by_subset(data, np.flatnonzero(mc)),
        "conditional": {
            "agreement_rate": float(agree_mc.mean()),
            "accuracy_when_agree": float(correct[agree_mc, haiku].mean()),
            "gemini_when_agree": float(correct[agree_mc, gemini].mean()),
            "gemini_when_disagree": float(correct[~agree_mc, gemini].mean()),
            "lost": int(lost.sum()), "gained": int(gained.sum()),
        },
        "by_subject": by_subject,
        "equivalence": equivalence,
        "pair_cost": pair_cost,
        "break_even_escalation": float(1 - pair_cost / (ctx.prices[gemini] * 1000)),
        "error_correlation": {f"{ctx.names[a]}-{ctx.names[b]}": float(c)
                              for (a, b), c in zip(combinations(range(len(ctx.names)), 2),
                                                   np.corrcoef((~correct).T)[np.triu_indices(len(ctx.names), 1)])},
        "targets": list(ROUTER_TARGETS),
    }


# ------------------------------------------------------------------ direction 3

def run_camvo(contexts, prices, indices, seed, delta, minimum, prior, data, *,
              permutation=None, decision_prices=None):
    """One online CaMVo stream over indices; returns the replay and each decision's confidence."""
    permutation = np.arange(len(prices)) if permutation is None else np.asarray(permutation)
    costs = (prices if decision_prices is None else decision_prices)[permutation]
    if prior is not None:
        prior = tuple(array[permutation] for array in prior)
    policy = CaMVo(costs, contexts.shape[1], delta, minimum, prior)
    order = np.random.default_rng(seed).permutation(len(indices))
    confidence = {}

    def route(index, ask):
        subset, weights, q = policy.decide(contexts[index])
        confidence[index] = policy.last_confidence
        votes = {arm: ask(int(permutation[arm])) for arm in subset}
        selected = plurality(votes, weights, policy.priority)
        policy.update(contexts[index], votes, selected, q)
        return selected

    played = replay(data, indices[order], route)
    back = np.argsort(order)
    return Replay(played.answers[back], played.queried[back]), np.array([confidence[i] for i in indices])


def subset_answers(votes, subset, weights, priority):
    return np.array([plurality({arm: row[arm] for arm in subset}, weights, priority) for row in votes],
                    dtype=object)


def answer_correct(data, answers, indices):
    return np.any((answers[:, None] == data.votes[indices]) & data.correct[indices], axis=1)


def direction3(ctx, progress):
    data, n = ctx.data, len(ctx.data.ids)
    k_models = len(ctx.names)
    collect = Collector(data.votes.shape)
    confidence_store = {}
    sensitivity = {"order": [], "cost": []}
    subsets = sorted((s for size in range(1, k_models + 1) for s in combinations(range(k_models), size)),
                     key=lambda s: (ctx.prices[list(s)].sum(), len(s), s))
    costs_of = np.array([ctx.prices[list(s)].sum() for s in subsets])
    listed = np.column_stack((ctx.base, ctx.extra))
    rng = np.random.default_rng(2026)
    cost_factors = np.exp(rng.uniform(np.log(1 / 1.5), np.log(1.5), size=(6, k_models)))
    permutations = [rng.permutation(k_models) for _ in range(2)]

    for k in range(FOLDS):
        test, valid, train, fit = split(ctx.folds, k)
        add_baselines(ctx, collect, test, train)
        contexts = text_embedding(data.prompts, train)
        correct = data.correct.astype(float)
        for name, inner_prior, outer_prior in (
            ("Agreement-only CaMVo", None, None),
            ("Label-calibrated CaMVo", labeled_calibration(contexts[fit], correct[fit]),
             labeled_calibration(contexts[train], correct[train])),
        ):
            candidates = {
                (delta, minimum): mean_quick(data, ctx.prices, [
                    run_camvo(contexts, ctx.prices, valid, seed, delta, minimum, inner_prior, data)[0]
                    for seed in VALIDATION_SEEDS], valid, ctx.mc[valid])
                for delta in DELTAS for minimum in MINIMUMS
            }
            cache = {}
            for goal in TARGETS:
                config, feasible = cheapest_at_target(candidates, goal)
                if config not in cache:
                    cache[config] = [run_camvo(contexts, ctx.prices, test, seed, *config, outer_prior, data)
                                     for seed in TEST_SEEDS]
                collect.put((name, goal), test, [play for play, _ in cache[config]],
                            {"fold": k, "delta": config[0], "minimum": config[1],
                             "validation_feasible": feasible, "validation": candidates[config]})
                if goal == PRIMARY_TARGET:
                    store = confidence_store.setdefault(name, np.full((len(TEST_SEEDS), n), np.nan))
                    for row, (_, conf) in enumerate(cache[config]):
                        store[row, test] = conf
                    base_runs = cache[config][:len(SENSITIVITY_ORDERS)]
                    for permutation in permutations:
                        runs = [run_camvo(contexts, ctx.prices, test, seed, *config, outer_prior, data,
                                          permutation=permutation)[0] for seed in SENSITIVITY_ORDERS]
                        sensitivity["order"].append({
                            "variant": name, "fold": k, "permutation": [ctx.names[i] for i in permutation],
                            "changed_answers": int(sum((a.answers != b.answers).sum()
                                                       for a, (b, _) in zip(runs, base_runs))),
                            "decisions": int(len(test) * len(runs)),
                        })
                    for index, factors in enumerate(cost_factors):
                        runs = [run_camvo(contexts, ctx.prices, test, seed, *config, outer_prior, data,
                                          decision_prices=ctx.prices * factors)[0] for seed in SENSITIVITY_ORDERS]
                        sensitivity["cost"].append({
                            "variant": name, "fold": k, "draw": index, "factors": factors.tolist(),
                            "base": mean_quick(data, ctx.prices, [b for b, _ in base_runs], test, ctx.mc[test]),
                            "perturbed": mean_quick(data, ctx.prices, runs, test, ctx.mc[test]),
                        })
        progress(f"direction 3: fold {k} CaMVo done")

        # Extensions (plan step 5): static policies built from training-fold labels.
        inner_accuracy, outer_accuracy = data.correct[fit].mean(axis=0), data.correct[train].mean(axis=0)
        inner_priority = priority_from(inner_accuracy, ctx.prices)
        outer_priority = priority_from(outer_accuracy, ctx.prices)

        def independent_confidence(reliability):
            """CaMVo's Beta-CDF subset confidence with contextual per-model reliability as weights."""
            total = np.stack([reliability[:, list(s)].sum(axis=1) for s in subsets], axis=1)
            right = np.stack([(reliability[:, list(s)] ** 2).sum(axis=1) for s in subsets], axis=1)
            return betaincc(np.maximum(right, 1e-12), np.maximum(total - right, 1e-12), 0.5)

        def joint_confidence(source, target, weights, priority):
            """Contextual probability that each subset's weighted plurality is correct (no independence)."""
            output = np.empty((len(target), len(subsets)))
            for column, subset in enumerate(subsets):
                labels = answer_correct(data, subset_answers(data.votes[source], subset, weights, priority), source)
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                model.fit(listed[source], labels)
                output[:, column] = model.predict_proba(listed[target])[:, 1]
            return output

        def static_policy(confidence, indices, delta, weights, priority, fallback):
            chosen = []
            for row in confidence:
                passing = np.flatnonzero(row >= delta)
                chosen.append(int(passing[0]) if len(passing) else (len(subsets) - 1 if fallback == "full"
                                                                     else int(np.argmax(row))))
            lookup = dict(zip(indices, chosen))

            def route(index, ask):
                subset = subsets[lookup[index]]
                votes = {arm: ask(arm) for arm in subset}
                w = weights(index) if callable(weights) else weights
                return plurality(votes, w, priority)
            return route, np.array([row[c] for row, c in zip(confidence, chosen)])

        inner_rel = correctness_probabilities(ESTIMATORS["Logistic regression"], listed, data.correct, fit, valid)
        outer_rel = correctness_probabilities(ESTIMATORS["Logistic regression"], listed, data.correct, train, test)
        full_inner = np.full((n, k_models), np.nan)
        full_inner[valid] = inner_rel
        full_outer = np.full((n, k_models), np.nan)
        full_outer[test] = outer_rel
        variants = {
            "CaMVo + contextual reliability": (
                independent_confidence(inner_rel), independent_confidence(outer_rel),
                lambda i: full_inner[i], lambda i: full_outer[i], "full"),
            "CaMVo + correlation-aware confidence": (
                joint_confidence(fit, valid, inner_accuracy, inner_priority),
                joint_confidence(train, test, outer_accuracy, outer_priority),
                inner_accuracy, outer_accuracy, "best"),
        }
        for name, (inner_conf, outer_conf, inner_w, outer_w, fallback) in variants.items():
            candidates = {}
            for delta in STATIC_DELTAS:
                route, _ = static_policy(inner_conf, valid, delta, inner_w, inner_priority, fallback)
                candidates[delta] = quick(data, ctx.prices, replay(data, valid, route), valid, ctx.mc[valid])
            for goal in TARGETS:
                delta, feasible = cheapest_at_target(candidates, goal)
                route, chosen_conf = static_policy(outer_conf, test, delta, outer_w, outer_priority, fallback)
                collect.put((name, goal), test, [replay(data, test, route)],
                            {"fold": k, "delta": delta, "validation_feasible": feasible,
                             "validation": candidates[delta]})
                if goal == PRIMARY_TARGET:
                    store = confidence_store.setdefault(name, np.full((1, n), np.nan))
                    store[0, test] = chosen_conf
        progress(f"direction 3: fold {k} extensions done")

    plays, rows = evaluate(ctx, collect)
    mc = ctx.mc
    edges = np.array([0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0001])
    reliability = {}
    for name, store in confidence_store.items():
        runs = plays[(name, PRIMARY_TARGET)]
        hits = np.array([answer_correct(data, play.answers, np.arange(n)) for play in runs])
        conf, hit = store[:, mc].ravel(), hits[:, mc].ravel()
        bins = []
        for low, high in zip(edges[:-1], edges[1:]):
            mask = (conf >= low) & (conf < high)
            if mask.any():
                bins.append({"low": float(low), "high": float(min(high, 1.0)), "share": float(mask.mean()),
                             "confidence": float(conf[mask].mean()), "accuracy": float(hit[mask].mean())})
        reliability[name] = {"bins": bins, "mean_confidence": float(conf.mean()), "accuracy": float(hit.mean())}

    correct = data.correct[mc]
    accuracy = correct.mean(axis=0)
    independence = []
    for trio in combinations(range(k_models), 3):
        cols = list(trio)
        wrong = ~correct[:, cols]
        p = accuracy[cols]
        majority = (p[0] * p[1] + p[0] * p[2] + p[1] * p[2] - 2 * p[0] * p[1] * p[2])
        independence.append({
            "models": " + ".join(ctx.names[a] for a in trio),
            "all_wrong_independent": float(np.prod(1 - p)),
            "all_wrong_observed": float(wrong.all(axis=1).mean()),
            "majority_right_independent": float(majority),
            "majority_right_observed": float((correct[:, cols].sum(axis=1) >= 2).mean()),
        })
    return {
        "rows": rows,
        "reliability": reliability,
        "independence": independence,
        "sensitivity": sensitivity,
        "error_correlation": {f"{ctx.names[a]}-{ctx.names[b]}": float(c)
                              for (a, b), c in zip(combinations(range(k_models), 2),
                                                   np.corrcoef((~correct).T)[np.triu_indices(k_models, 1)])},
        "deltas": list(DELTAS), "minimums": list(MINIMUMS), "static_deltas": list(STATIC_DELTAS),
        "orders": len(TEST_SEEDS), "sensitivity_orders": len(SENSITIVITY_ORDERS),
    }


DIRECTIONS = {"1": direction1, "2": direction2, "3": direction3}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=sorted(DIRECTIONS))
    parser.add_argument("--results-csv", type=Path, default=Path("result_all.csv"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("mmmu_test_sample"))
    parser.add_argument("--folds", type=Path, default=Path("artifacts/full_mmmu/folds.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("bandit/output/directions"))
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with network_disabled() as attempts, threadpool_limits(limits=1):
        ctx = build_context(args.results_csv, args.metadata_dir, args.folds)
        result = DIRECTIONS[args.direction](ctx, lambda message: print(message, flush=True))
        summary = {**header(ctx, attempts), **result}
    path = args.output_dir / f"direction{args.direction}.json"
    path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
