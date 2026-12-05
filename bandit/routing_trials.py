"""Paired, offline MMMU experiments for contextual routing, cascades and CaMVo."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
from string import ascii_uppercase

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize as unit_vectors, StandardScaler
from threadpoolctl import threadpool_limits

from question_features.handcrafted import FEATURES, handcrafted_features, question_text

from .camvo import CaMVo, labeled_calibration, plurality
from .compare import network_disabled
from .data import REQUIRED_FIELDS, grade, normalize, optional_metric, read_csv


TARGETS = (0.85, 0.88, 0.90, 0.92)
PRIMARY_TARGET = 0.88
SPLIT_SEED = 42
VALIDATION_SEEDS = (170, 171, 172)
TEST_SEEDS = tuple(range(72, 102))
MODEL_NAMES = {
    "anthropic/claude-haiku-5.5": "Haiku",
    "anthropic/claude-sonnet-5.5": "Sonnet",
    "google/gemini-3.8-flash": "Gemini",
    "openai/gpt-5.6-luna": "Luna",
}


@dataclass(frozen=True)
class Dataset:
    ids: tuple
    subjects: np.ndarray
    kinds: np.ndarray
    prompts: tuple
    features: np.ndarray
    models: tuple
    votes: np.ndarray
    correct: np.ndarray
    charges: np.ndarray
    source_hash: str
    review_flags: int


@dataclass(frozen=True)
class Replay:
    answers: np.ndarray
    queried: np.ndarray


class SavedQuery:
    """Expose one normalized answer per requested arm, without correctness or reference data."""

    def __init__(self, votes):
        self._votes = votes
        self.seen = {}

    def ask(self, arm):
        if arm in self.seen:
            raise ValueError(f"Repeated query to arm {arm}")
        answer = self._votes[arm]
        self.seen[arm] = answer
        return answer


def load_dataset(results, metadata_dir):
    rows = {}
    metadata = {}
    for _, row in read_csv(results, REQUIRED_FIELDS):
        qid, model = row["question_id"], row["model"]
        tag = row["subject"], row["question_type"], row["correct_answer"]
        if not qid or model not in MODEL_NAMES or (qid, model) in rows:
            raise ValueError(f"Invalid or repeated result key {(qid, model)}")
        if metadata.setdefault(qid, tag) != tag:
            raise ValueError(f"Inconsistent CSV metadata for {qid}")
        rows[qid, model] = row
    ids = tuple(sorted(metadata))
    models = tuple(MODEL_NAMES)
    if len(rows) != len(ids) * len(models):
        raise ValueError("The result table must contain all four saved answers per question")

    questions = {}
    for path in sorted(metadata_dir.rglob("questions.jsonl")):
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                question = json.loads(line)
                qid = question["question_id"]
                if qid not in metadata:
                    continue
                if qid in questions:
                    raise ValueError(f"Repeated question metadata for {qid}")
                keys = ("subject", "question_type", "question", "options", "images")
                question = {key: question[key] for key in keys}
                if (question["subject"], question["question_type"]) != metadata[qid][:2]:
                    raise ValueError(f"Prompt metadata mismatch for {qid}")
                questions[qid] = question
    if set(questions) != set(ids):
        raise ValueError(f"Missing local question text or options for {len(ids) - len(questions)} CSV IDs")

    votes = np.empty((len(ids), len(models)), dtype=object)
    correct = np.zeros(votes.shape, dtype=bool)
    charges = np.full(votes.shape, np.nan)
    features, prompts, subjects, kinds = [], [], [], []
    review_flags = 0
    for index, qid in enumerate(ids):
        question = questions[qid]
        kind = question["question_type"]
        if kind not in ("multiple-choice", "open"):
            raise ValueError(f"Unsupported question type {kind!r}")
        descriptors = handcrafted_features(question)
        features.append([descriptors[name] for name in FEATURES])
        prompts.append(question_text(question))
        subjects.append(question["subject"])
        kinds.append(kind)
        choices = ascii_uppercase[:len(question["options"])]
        for arm, model in enumerate(models):
            row = rows[qid, model]
            answer, parsing, valid_score = grade(row, question["options"])
            if parsing == "request_error" or (kind == "multiple-choice" and answer not in choices):
                answer = ""
            votes[index, arm] = normalize(answer) if kind == "open" else answer
            correct[index, arm] = bool(answer and valid_score)
            cost = optional_metric(row["cost"], "cost")
            if cost is not None:
                charges[index, arm] = cost
            review_flags += kind == "open" or parsing not in ("answer_tag", "request_error", "empty_response")

    with results.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return Dataset(ids, np.array(subjects), np.array(kinds), tuple(prompts), np.array(features),
                   models, votes, correct, charges, source_hash, review_flags)


def frozen_split(data, path):
    names = ("train", "validation", "test")
    if not path.exists():
        indices = np.arange(len(data.ids))
        strata = list(zip(data.subjects, data.kinds))
        counts = Counter(strata)
        strata = np.array([
            f"{subject}/{kind}" if counts[subject, kind] >= 5 else f"small strata/{kind}"
            for subject, kind in strata
        ])
        train, holdout = train_test_split(indices, test_size=0.4, stratify=strata, random_state=SPLIT_SEED)
        validation, test = train_test_split(
            holdout, test_size=0.5, stratify=strata[holdout], random_state=SPLIT_SEED + 1,
        )
        partition = {data.ids[i]: name for name, values in zip(names, (train, validation, test)) for i in values}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("question_id", "split", "subject", "question_type"))
            for index, qid in enumerate(data.ids):
                writer.writerow((qid, partition[qid], data.subjects[index], data.kinds[index]))

    rows = {}
    for _, row in read_csv(path, ("question_id", "split", "subject", "question_type")):
        qid = row["question_id"]
        if qid in rows or row["split"] not in names:
            raise ValueError(f"Invalid assignment in {path} for {qid}")
        rows[qid] = row
    if set(rows) != set(data.ids):
        raise ValueError(f"{path} must cover exactly the questions in the current CSV")
    split = {name: [] for name in names}
    for index, qid in enumerate(data.ids):
        row = rows[qid]
        if (row["subject"], row["question_type"]) != (data.subjects[index], data.kinds[index]):
            raise ValueError(f"Saved split metadata mismatch for {qid}")
        split[row["split"]].append(index)
    return {name: np.array(indices, dtype=int) for name, indices in split.items()}


def replay(data, indices, route):
    answers = np.empty(len(indices), dtype=object)
    queried = np.zeros((len(indices), len(data.models)), dtype=bool)
    for position, index in enumerate(indices):
        query = SavedQuery(data.votes[index])
        answer = route(index, query.ask)
        if not query.seen or (answer and answer not in query.seen.values()):
            raise ValueError("The policy must return a queried answer or abstain")
        answers[position] = answer
        queried[position, list(query.seen)] = True
    return Replay(answers, queried)


def single_model(data, indices, arms):
    arms = np.broadcast_to(arms, len(indices))
    queried = np.zeros((len(indices), len(data.models)), dtype=bool)
    queried[np.arange(len(indices)), arms] = True
    return Replay(data.votes[indices, arms], queried)


def evaluator_scores(data, indices, played):
    return np.any((played.answers[:, None] == data.votes[indices]) & data.correct[indices], axis=1)


class Evaluator:
    def __init__(self, data, indices, prices, gemini, intervals=False):
        self.data, self.indices, self.prices, self.gemini = data, indices, prices, gemini
        self.base = data.correct[indices, gemini]
        self.rescue_pool = int((~self.base & np.any(data.correct[indices], axis=1)).sum())
        self.bootstrap = np.random.default_rng(94).integers(
            0, len(indices), size=(2000, len(indices)), dtype=np.int32,
        ) if intervals else None

    def summarize(self, *plays):
        scores = np.array([evaluator_scores(self.data, self.indices, play) for play in plays])
        queries = np.array([play.queried for play in plays])
        unit_costs = queries @ self.prices * 1000
        actual = np.where(queries, self.data.charges[self.indices], 0)
        acc = scores.mean(axis=1)
        observed_cost = unit_costs.mean(axis=1)
        rescued = (scores & ~self.base).sum(axis=1).mean()
        lost = (~scores & self.base).sum(axis=1).mean()
        result = {
            "accuracy": float(acc.mean()),
            "accuracy_sd": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "passes": {str(goal): int((acc >= goal).sum()) for goal in TARGETS},
            "orders": len(acc),
            "cost": float(observed_cost.mean()),
            "cost_sd": float(observed_cost.std(ddof=1)) if len(observed_cost) > 1 else 0.0,
            "recorded_cost": float(np.nansum(actual) * 1000 / scores.size),
            "missing_charges": float(np.isnan(actual).sum(axis=(1, 2)).mean()),
            "calls": float(queries.sum(axis=2).mean()),
            "query_rates": queries.mean(axis=(0, 1)).tolist(),
            "rescued": float(rescued),
            "lost": float(lost),
            "rescue_pool": self.rescue_pool,
            "rescue_recall": float(rescued / self.rescue_pool) if self.rescue_pool else 0,
            "delta_accuracy": float(acc.mean() - self.base.mean()),
        }
        if self.bootstrap is not None:
            delta_accuracy = scores.mean(axis=0) - self.base
            delta_cost = unit_costs.mean(axis=0) - self.prices[self.gemini] * 1000
            result["accuracy_interval"] = np.quantile(
                delta_accuracy[self.bootstrap].mean(axis=1), (0.025, 0.975),
            ).tolist()
            result["cost_interval"] = np.quantile(
                delta_cost[self.bootstrap].mean(axis=1), (0.025, 0.975),
            ).tolist()
        return result


def cheapest_at_target(candidates, target):
    feasible = [key for key, value in candidates.items() if value["accuracy"] >= target]
    if feasible:
        return min(feasible, key=lambda key: (candidates[key]["cost"], -candidates[key]["accuracy"], key)), True
    return min(candidates, key=lambda key: (-candidates[key]["accuracy"], candidates[key]["cost"], key)), False


def frontier(points):
    best = -1.0
    result = []
    for cost, accuracy in sorted(set(points), key=lambda point: (point[0], -point[1])):
        if accuracy > best:
            result.append((cost, accuracy))
            best = accuracy
    return result


def contextual(data, train, validation, test, opened, prices):
    subjects = sorted(set(data.subjects[train]))
    one_hot = data.subjects[:, None] == np.array(subjects)
    features = np.column_stack((one_hot, data.features))
    estimators = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=8, min_samples_leaf=45,
            l2_regularization=1, early_stopping=False, random_state=SPLIT_SEED,
        ),
    }
    scaled_costs = prices / prices.max()
    coefficients = np.r_[0, np.geomspace(0.0005, 3, 160)]
    results = {}
    for name, estimator in estimators.items():
        probability = np.empty_like(data.correct, dtype=float)
        for arm in range(len(data.models)):
            fit = CalibratedClassifierCV(estimator, method="sigmoid", cv=3)
            fit.fit(features[train], data.correct[train, arm])
            probability[:, arm] = fit.predict_proba(features)[:, 1]
        candidates = {}
        for penalty in coefficients:
            arms = np.argmax(probability[validation.indices] - penalty * scaled_costs, axis=1)
            candidates[float(penalty)] = {
                "accuracy": float(data.correct[validation.indices, arms].mean()),
                "cost": float(prices[arms].mean() * 1000),
            }
        chosen = {goal: cheapest_at_target(candidates, goal) for goal in TARGETS}
        test_results = {}
        for penalty in sorted({setting for setting, _ in chosen.values()}):
            arms = np.argmax(probability[test.indices] - penalty * scaled_costs, axis=1)
            test_results[penalty] = test.summarize(single_model(data, test.indices, arms))
        penalty = chosen[PRIMARY_TARGET][0]
        open_arms = np.argmax(probability[opened.indices] - penalty * scaled_costs, axis=1)
        results[name] = {
            "frontier": frontier((row["cost"], row["accuracy"]) for row in candidates.values()),
            "brier": float(np.mean((probability[test.indices] - data.correct[test.indices]) ** 2)),
            "settings": [
                {"goal": goal, "penalty": penalty, "validation_feasible": feasible,
                 "validation": candidates[penalty], "test": test_results[penalty]}
                for goal, (penalty, feasible) in chosen.items()
            ],
            "open": opened.summarize(single_model(data, opened.indices, open_arms)),
        }
    return results


def cascade(pair, third, gemini, sonnet, add_sonnet, weights, priority):
    def route(_index, ask):
        votes = {arm: ask(arm) for arm in pair}
        first, second = votes.values()
        if first and first == second:
            return first
        third_vote = ask(third)
        votes[third] = third_vote
        if third_vote and third_vote in (first, second):
            return third_vote
        if add_sonnet:
            votes[sonnet] = ask(sonnet)
        elif votes.get(gemini):
            return votes[gemini]
        return plurality(votes, weights, priority)
    return route


def agreement_by_subset(data, indices):
    analysis = []
    for size in (2, 3):
        for subset in combinations(range(len(data.models)), size):
            votes = data.votes[indices][:, subset]
            agrees = (votes[:, 0] != "") & np.all(votes == votes[:, :1], axis=1)
            matches = data.correct[indices, subset[0]][agrees]
            analysis.append({
                "models": " + ".join(MODEL_NAMES[data.models[arm]] for arm in subset),
                "agreement": float(agrees.mean()),
                "accuracy_when_agree": float(matches.mean()) if len(matches) else None,
                "agreements": int(agrees.sum()),
            })
    return analysis


def sequential(data, validation, test, opened, prices, weights, priority, arms):
    haiku, luna, gemini, sonnet = arms
    routes, pairs = {}, {}
    for pair, third in (((haiku, luna), gemini), ((haiku, gemini), luna), ((luna, gemini), haiku)):
        base = " + ".join(MODEL_NAMES[data.models[arm]] for arm in pair)
        for use_sonnet, ending in ((False, "Gemini fallback"), (True, "Sonnet tie-break")):
            name = f"{base}, {ending}"
            routes[name] = cascade(pair, third, gemini, sonnet, use_sonnet, weights, priority)
            pairs[name] = pair

    valid_metrics = {name: validation.summarize(replay(data, validation.indices, route))
                     for name, route in routes.items()}
    budget = prices[gemini] * 1000
    affordable = [name for name, row in valid_metrics.items() if row["cost"] <= budget]
    if affordable:
        chosen = min(affordable, key=lambda name: (-valid_metrics[name]["accuracy"], valid_metrics[name]["cost"], name))
    else:
        chosen = min(valid_metrics, key=lambda name: (valid_metrics[name]["cost"], -valid_metrics[name]["accuracy"], name))
    results = {}
    for name, route in routes.items():
        played = replay(data, test.indices, route)
        row = test.summarize(played)
        escalated = played.queried.sum(axis=1) > 2
        had_correct = np.any(data.correct[test.indices][:, pairs[name]], axis=1)
        row["escalation"] = float(escalated.mean())
        row["false_escalation"] = float(had_correct[escalated].mean()) if escalated.any() else 0
        results[name] = {"validation": valid_metrics[name], "test": row}
    return {
        "chosen": chosen,
        "validation_under_budget": bool(affordable),
        "rows": results,
        "agreement": agreement_by_subset(data, test.indices),
        "open": opened.summarize(replay(data, opened.indices, routes[chosen])),
    }


def camvo_experiment(data, train, train_mc, validation, test, opened, prices, progress):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=24000, sublinear_tf=True)
    vectorizer.fit([data.prompts[match] for match in train])
    word_vectors = vectorizer.transform(data.prompts)
    svd = TruncatedSVD(n_components=32, random_state=SPLIT_SEED)
    svd.fit(word_vectors[train])
    contexts = unit_vectors(svd.transform(word_vectors))
    warm = labeled_calibration(contexts[train_mc], data.correct[train_mc].astype(float))

    def run_one(indices, seed, delta, minimum, prior):
        order = np.random.default_rng(seed).permutation(len(indices))
        inverse_order = np.argsort(order)
        policy = CaMVo(prices, contexts.shape[1], delta, minimum, prior)

        def route(index, ask):
            context = contexts[index]
            subset, weights, confidence = policy.decide(context)
            votes = {arm: ask(arm) for arm in subset}
            selected = plurality(votes, weights, policy.priority)
            policy.update(context, votes, selected, confidence)
            return selected

        played = replay(data, indices[order], route)
        return Replay(played.answers[inverse_order], played.queried[inverse_order])

    variants = {}
    for name, prior in (("Agreement-only CaMVo", None), ("Label-calibrated CaMVo", warm)):
        candidates = {}
        for delta in (0.85, 0.88, 0.90, 0.92, 0.95, 0.975):
            for minimum in (1, 3):
                candidates[delta, minimum] = validation.summarize(*(
                    run_one(validation.indices, seed, delta, minimum, prior) for seed in VALIDATION_SEEDS
                ))
        chosen = {goal: cheapest_at_target(candidates, goal) for goal in TARGETS}
        progress(f"{name} validation complete, replaying {len(set(config for config, _ in chosen.values()))} locked settings")
        outcomes = {}
        for delta, minimum in sorted(set(config for config, _ in chosen.values())):
            outcomes[delta, minimum] = test.summarize(*(
                run_one(test.indices, seed, delta, minimum, prior) for seed in TEST_SEEDS
            ))
        delta, minimum = chosen[PRIMARY_TARGET][0]
        variants[name] = {
            "settings": [
                {"goal": goal, "delta": config[0], "minimum": config[1], "validation_feasible": feasible,
                 "validation": candidates[config], "test": outcomes[config]}
                for goal, (config, feasible) in chosen.items()
            ],
            "open": opened.summarize(*(
                run_one(opened.indices, seed, delta, minimum, prior) for seed in TEST_SEEDS
            )),
        }
    return variants


def run_trials(results, metadata_dir, split_path, progress=print):
    with network_disabled() as attempts, threadpool_limits(limits=1):
        data = load_dataset(results, metadata_dir)
        partitions = frozen_split(data, split_path)
        train = partitions["train"]
        is_mc = data.kinds == "multiple-choice"
        train_mc = train[is_mc[train]]
        prices = np.nanmean(data.charges[train], axis=0)
        if not np.isfinite(prices).all() or prices.max() <= 0:
            raise ValueError("Training data must supply usable mean charges for every model")
        haiku, luna, gemini, sonnet = (tuple(MODEL_NAMES.values()).index(name)
                                      for name in ("Haiku", "Luna", "Gemini", "Sonnet"))
        valid_mc = partitions["validation"][is_mc[partitions["validation"]]]
        test_mc = partitions["test"][is_mc[partitions["test"]]]
        test_open = partitions["test"][~is_mc[partitions["test"]]]
        validation = Evaluator(data, valid_mc, prices, gemini)
        test = Evaluator(data, test_mc, prices, gemini, intervals=True)
        opened = Evaluator(data, test_open, prices, gemini)
        weights = data.correct[train_mc].mean(axis=0)
        priority = tuple(sorted(range(len(data.models)), key=lambda arm: (-weights[arm], prices[arm], arm)))

        baselines = {f"Fixed {model}": test.summarize(single_model(data, test_mc, arm))
                     for arm, model in enumerate(MODEL_NAMES.values())}
        subject_arm = {}
        for subject in set(data.subjects[train_mc]):
            accuracy = data.correct[train_mc[data.subjects[train_mc] == subject]].mean(axis=0)
            subject_arm[subject] = max(priority, key=accuracy.__getitem__)
        topic_arms = np.array([subject_arm.get(data.subjects[index], priority[0]) for index in test_mc])
        baselines["Train-only subject router"] = test.summarize(single_model(data, test_mc, topic_arms))

        def three_vote(_index, ask):
            return plurality({arm: ask(arm) for arm in (haiku, luna, gemini)}, np.ones(4), priority)

        def four_vote(_index, ask):
            return plurality({arm: ask(arm) for arm in priority}, weights, priority)

        baselines["Fixed three-model vote"] = test.summarize(replay(data, test_mc, three_vote))
        baselines["Four-model weighted vote"] = test.summarize(replay(data, test_mc, four_vote))
        oracle = float(np.any(data.correct[test_mc], axis=1).mean())
        open_gemini = opened.summarize(single_model(data, test_open, gemini))
        progress(f"Frozen split {len(train)}/{len(partitions['validation'])}/{len(partitions['test'])}; "
                 f"held-out multiple choice {len(test_mc)}")
        context_results = contextual(data, train, validation, test, opened, prices)
        progress("Contextual experiment complete")
        sequence_results = sequential(data, validation, test, opened, prices, weights, priority,
                                      (haiku, luna, gemini, sonnet))
        progress("Sequential experiment complete")
        voting_results = camvo_experiment(data, train, train_mc, validation, test, opened, prices, progress)
        error_corr = np.corrcoef((~data.correct[test_mc]).T)
        correlation = [
            {"pair": [MODEL_NAMES[data.models[left]], MODEL_NAMES[data.models[right]]],
             "correlation": float(error_corr[left, right])}
            for left, right in combinations(range(len(data.models)), 2)
        ]
    return {
        "source": results.name,
        "source_sha256": data.source_hash,
        "questions": len(data.ids),
        "saved_answers": int(data.votes.size),
        "review_flags": data.review_flags,
        "split_file": split_path.name,
        "split_sizes": {name: int(len(indices)) for name, indices in partitions.items()},
        "test_mc": len(test_mc),
        "test_open": len(test_open),
        "validation_mc": len(valid_mc),
        "network_attempts": len(attempts),
        "models": list(MODEL_NAMES.values()),
        "prices": (prices * 1000).tolist(),
        "baselines": baselines,
        "oracle": oracle,
        "open_gemini": open_gemini,
        "error_correlation": correlation,
        "contextual": context_results,
        "sequential": sequence_results,
        "camvo": voting_results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path, default=Path("result_all.csv"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("mmmu_test_sample"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/new_analysis"))
    args = parser.parse_args(argv)
    from .routing_trial_reports import render_reports

    summary = run_trials(args.results_csv, args.metadata_dir, args.output_dir / "routing_question_splits.csv",
                         progress=lambda message: print(message, flush=True))
    for path in render_reports(summary, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
