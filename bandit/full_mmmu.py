"""Five-fold cross-fitted offline comparison of every routing policy on all of result_all.csv.

Every policy reads saved answers through SavedQuery, so it sees only the votes of the models it
queried and never a reference answer. Labels are used only to fit models on training folds and to
score the final answers. No model API is called and socket connections are blocked.
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize as unit_vectors
from threadpoolctl import threadpool_limits

from .camvo import CaMVo, labeled_calibration, plurality
from .compare import network_disabled
from .data import optional_metric, read_csv
from .routing_trials import (
    MODEL_NAMES, PRIMARY_TARGET, SPLIT_SEED, TARGETS, TEST_SEEDS, VALIDATION_SEEDS,
    Replay, agreement_by_subset, cascade, cheapest_at_target, frontier, load_dataset, replay,
    single_model,
)

FOLDS = 5
DELTAS = (0.85, 0.88, 0.90, 0.92, 0.95, 0.975)
MINIMUMS = (1, 3)
PENALTIES = np.r_[0, np.geomspace(0.0005, 3, 160)]
METADATA = ("output_tokens", "reasoning_tokens", "latency")
TARGETED = ("Contextual logistic", "Contextual boosting", "Learned stop, prompt features",
            "Learned stop, prompt + response features", "Agreement-only CaMVo", "Label-calibrated CaMVo")


def assign_folds(data, path):
    """Create (once) and read a subject-and-format stratified fold for every question ID."""
    if not path.exists():
        strata = list(zip(data.subjects, data.kinds))
        counts = Counter(strata)
        labels = [f"{s}/{k}" if counts[s, k] >= FOLDS else f"small strata/{k}" for s, k in strata]
        folds = np.empty(len(data.ids), dtype=int)
        splitter = StratifiedKFold(FOLDS, shuffle=True, random_state=SPLIT_SEED)
        for fold, (_, held) in enumerate(splitter.split(np.zeros(len(labels)), labels)):
            folds[held] = fold
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("question_id", "fold", "subject", "question_type"))
            for index, qid in enumerate(data.ids):
                writer.writerow((qid, folds[index], data.subjects[index], data.kinds[index]))

    position = {qid: index for index, qid in enumerate(data.ids)}
    folds = np.full(len(data.ids), -1)
    for _, row in read_csv(path, ("question_id", "fold", "subject", "question_type")):
        index = position.get(row["question_id"])
        if index is None or folds[index] >= 0 or row["fold"] not in map(str, range(FOLDS)):
            raise ValueError(f"Invalid fold assignment in {path} for {row['question_id']}")
        if (row["subject"], row["question_type"]) != (data.subjects[index], data.kinds[index]):
            raise ValueError(f"Saved fold metadata mismatch for {row['question_id']}")
        folds[index] = int(row["fold"])
    if (folds < 0).any():
        raise ValueError(f"{path} must cover exactly the questions in the current CSV")
    return folds


def response_metadata(path, data):
    """log(1 + value) of each saved response's token counts and latency."""
    position = {qid: index for index, qid in enumerate(data.ids)}
    arm = {model: index for index, model in enumerate(data.models)}
    meta = np.zeros((len(data.ids), len(data.models), len(METADATA)))
    for _, row in read_csv(path, ("question_id", "model", *METADATA)):
        values = [optional_metric(row[name], name) or 0.0 for name in METADATA]
        meta[position[row["question_id"]], arm[row["model"]]] = np.log1p(values)
    return meta


class Collector:
    """Gather each policy's fold results into full-length replays, one per question order."""

    def __init__(self, shape):
        self.shape, self.plays, self.settings = shape, {}, {}

    def put(self, key, indices, plays, setting=None):
        store = self.plays.setdefault(key, [
            Replay(np.full(self.shape[0], None, dtype=object), np.zeros(self.shape, dtype=bool))
            for _ in plays
        ])
        if len(store) != len(plays):
            raise ValueError(f"{key} changed its number of orders between folds")
        for slot, play in zip(store, plays):
            slot.answers[indices] = play.answers
            slot.queried[indices] = play.queried
        if setting is not None:
            self.settings.setdefault(key, []).append(setting)

    def finished(self):
        for key, plays in self.plays.items():
            if any(np.equal(play.answers, None).any() for play in plays):
                raise ValueError(f"{key} is missing answers for some questions")
        return self.plays


def scores(data, play):
    return np.any((play.answers[:, None] == data.votes) & data.correct, axis=1)


def quick(data, prices, play, indices, keep):
    """Accuracy and fixed cost per 1,000 on the kept questions of a replay over indices."""
    hit = np.any((play.answers[:, None] == data.votes[indices]) & data.correct[indices], axis=1)
    return {"accuracy": float(hit[keep].mean()), "cost": float((play.queried[keep] @ prices).mean() * 1000)}


def mean_quick(data, prices, plays, indices, keep):
    rows = [quick(data, prices, play, indices, keep) for play in plays]
    return {name: float(np.mean([row[name] for row in rows])) for name in ("accuracy", "cost")}


def run_fold(data, folds, k, meta, prices, arms, collect, progress):
    haiku, sonnet, gemini, luna = arms
    n = len(data.ids)
    inner = (k + 1) % FOLDS
    test = np.flatnonzero(folds == k)
    valid = np.flatnonzero(folds == inner)
    train = np.flatnonzero(folds != k)
    fit = np.flatnonzero((folds != k) & (folds != inner))
    mc = data.kinds == "multiple-choice"

    weights = data.correct[train].mean(axis=0)
    priority = tuple(sorted(range(len(data.models)), key=lambda arm: (-weights[arm], prices[arm], arm)))
    names = tuple(MODEL_NAMES.values())

    for arm, name in enumerate(names):
        collect.put((f"Fixed {name}", None), test, [single_model(data, test, arm)])
    subject_arm = {}
    for subject in set(data.subjects[train]):
        accuracy = data.correct[train[data.subjects[train] == subject]].mean(axis=0)
        subject_arm[subject] = max(priority, key=accuracy.__getitem__)
    collect.put(("Train-fold subject router", None), test, [single_model(
        data, test, np.array([subject_arm.get(data.subjects[i], priority[0]) for i in test]))])

    def three_vote(_index, ask):
        return plurality({arm: ask(arm) for arm in (haiku, luna, gemini)}, np.ones(len(names)), priority)

    def four_vote(_index, ask):
        return plurality({arm: ask(arm) for arm in priority}, weights, priority)

    collect.put(("Fixed three-model vote", None), test, [replay(data, test, three_vote)])
    collect.put(("Four-model weighted vote", None), test, [replay(data, test, four_vote)])
    for use_sonnet, label in ((False, "Cascade, Gemini fallback"), (True, "Cascade, Sonnet tie-break")):
        route = cascade((haiku, luna), gemini, gemini, sonnet, use_sonnet, weights, priority)
        collect.put((label, None), test, [replay(data, test, route)])

    # Contextual routers: one calibrated correctness predictor per model, settings chosen on the
    # inner validation fold, then refitted on all training folds.
    subjects = np.array(sorted(set(data.subjects)))
    prompt_features = np.column_stack((data.subjects[:, None] == subjects, data.features)).astype(float)
    scaled = prices / prices.max()
    estimators = {
        "Contextual logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "Contextual boosting": HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=8, min_samples_leaf=45,
            l2_regularization=1, early_stopping=False, random_state=SPLIT_SEED,
        ),
    }

    def probabilities(estimator, source, target):
        output = np.empty((len(target), len(names)))
        for arm in range(len(names)):
            model = CalibratedClassifierCV(estimator, method="sigmoid", cv=3)
            model.fit(prompt_features[source], data.correct[source, arm])
            output[:, arm] = model.predict_proba(prompt_features[target])[:, 1]
        return output

    for name, estimator in estimators.items():
        inner_probability = probabilities(estimator, fit, valid)
        candidates = {}
        for penalty in PENALTIES:
            chosen = np.argmax(inner_probability - penalty * scaled, axis=1)
            candidates[float(penalty)] = quick(data, prices, single_model(data, valid, chosen), valid, mc[valid])
        outer_probability = probabilities(estimator, train, test)
        for goal in TARGETS:
            penalty, feasible = cheapest_at_target(candidates, goal)
            chosen = np.argmax(outer_probability - penalty * scaled, axis=1)
            collect.put((name, goal), test, [single_model(data, test, chosen)],
                        {"fold": k, "penalty": penalty, "validation_feasible": feasible,
                         "validation": candidates[penalty]})
    progress(f"fold {k}: contextual routers done")

    # Learned stopping: ask Haiku and Luna; stop on a valid agreement only when the stop
    # classifier trusts it, otherwise ask Gemini and keep Gemini's answer.
    agree = (data.votes[:, haiku] != "") & (data.votes[:, haiku] == data.votes[:, luna])
    feature_sets = {
        "Learned stop, prompt features": prompt_features,
        "Learned stop, prompt + response features": np.column_stack(
            (prompt_features, meta[:, [haiku, luna]].reshape(n, -1))),
    }

    def stop_probability(features, source):
        rows = source[agree[source]]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
        model.fit(features[rows], data.correct[rows, haiku])
        return model.predict_proba(features)[:, 1]

    def stopper(probability, threshold):
        def route(index, ask):
            votes = {haiku: ask(haiku), luna: ask(luna)}
            if votes[haiku] and votes[haiku] == votes[luna] and probability[index] >= threshold:
                return votes[haiku]
            votes[gemini] = ask(gemini)
            return votes[gemini] or plurality(votes, weights, priority)
        return route

    for name, features in feature_sets.items():
        inner_probability = stop_probability(features, fit)
        pool = inner_probability[valid][agree[valid]]
        thresholds = np.unique(np.r_[0.0, np.quantile(pool, np.linspace(0, 1, 51)), np.inf])
        candidates = {
            float(t): quick(data, prices, replay(data, valid, stopper(inner_probability, t)), valid, mc[valid])
            for t in thresholds
        }
        outer_probability = stop_probability(features, train)
        for goal in TARGETS:
            threshold, feasible = cheapest_at_target(candidates, goal)
            collect.put((name, goal), test, [replay(data, test, stopper(outer_probability, threshold))],
                        {"fold": k, "threshold": threshold, "validation_feasible": feasible,
                         "validation": candidates[threshold]})
    progress(f"fold {k}: learned-stop cascades done")

    # CaMVo with training-fold TF-IDF/SVD prompt vectors. Each fold is replayed as its own
    # online stream; settings come from three orders of the inner validation fold.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=24000, sublinear_tf=True)
    vectorizer.fit([data.prompts[i] for i in train])
    words = vectorizer.transform(data.prompts)
    contexts = unit_vectors(TruncatedSVD(n_components=32, random_state=SPLIT_SEED)
                            .fit(words[train]).transform(words))
    correct = data.correct.astype(float)

    def run_one(indices, seed, delta, minimum, prior):
        order = np.random.default_rng(seed).permutation(len(indices))
        policy = CaMVo(prices, contexts.shape[1], delta, minimum, prior)

        def route(index, ask):
            subset, vote_weights, confidence = policy.decide(contexts[index])
            votes = {arm: ask(arm) for arm in subset}
            selected = plurality(votes, vote_weights, policy.priority)
            policy.update(contexts[index], votes, selected, confidence)
            return selected

        played = replay(data, indices[order], route)
        back = np.argsort(order)
        return Replay(played.answers[back], played.queried[back])

    for name, inner_prior, outer_prior in (
        ("Agreement-only CaMVo", None, None),
        ("Label-calibrated CaMVo", labeled_calibration(contexts[fit], correct[fit]),
         labeled_calibration(contexts[train], correct[train])),
    ):
        candidates = {
            (delta, minimum): mean_quick(data, prices, [
                run_one(valid, seed, delta, minimum, inner_prior) for seed in VALIDATION_SEEDS
            ], valid, mc[valid])
            for delta in DELTAS for minimum in MINIMUMS
        }
        cache = {}
        for goal in TARGETS:
            config, feasible = cheapest_at_target(candidates, goal)
            if config not in cache:
                cache[config] = [run_one(test, seed, *config, outer_prior) for seed in TEST_SEEDS]
            collect.put((name, goal), test, cache[config],
                        {"fold": k, "delta": config[0], "minimum": config[1],
                         "validation_feasible": feasible, "validation": candidates[config]})
    progress(f"fold {k}: CaMVo done")


def summarize(data, plays, prices, folds, mask, rng_seed=94):
    """Accuracy, cost and paired differences from fixed Gemini over the questions in mask."""
    gemini = tuple(MODEL_NAMES.values()).index("Gemini")
    idx = np.flatnonzero(mask)
    score = np.array([scores(data, play)[idx] for play in plays])
    queried = np.array([play.queried[idx] for play in plays])
    unit = queried @ prices * 1000
    recorded = np.where(queried, data.charges[idx], 0)
    base = data.correct[idx, gemini]
    accuracy = score.mean(axis=1)
    per_question = score.mean(axis=0)
    delta_accuracy = per_question - base
    delta_cost = unit.mean(axis=0) - prices[gemini] * 1000
    rng = np.random.default_rng(rng_seed)
    boot_accuracy, boot_cost = [], []
    for _ in range(10):
        sample = rng.integers(0, len(idx), size=(200, len(idx)))
        boot_accuracy.append(delta_accuracy[sample].mean(axis=1))
        boot_cost.append(delta_cost[sample].mean(axis=1))
    pool = int((~base & data.correct[idx].any(axis=1)).sum())
    rescued = float((score & ~base).sum(axis=1).mean())
    return {
        "questions": int(len(idx)),
        "orders": int(len(plays)),
        "accuracy": float(accuracy.mean()),
        "accuracy_sd": float(accuracy.std(ddof=1)) if len(plays) > 1 else 0.0,
        "passes": {str(goal): int((accuracy >= goal).sum()) for goal in TARGETS},
        "fold_accuracy": [float(per_question[folds[idx] == k].mean()) for k in range(FOLDS)],
        "cost": float(unit.mean()),
        "recorded_cost": float(np.nansum(recorded) * 1000 / score.size),
        "missing_charges": float(np.isnan(recorded).sum(axis=(1, 2)).mean()),
        "calls": float(queried.sum(axis=2).mean()),
        "query_rates": dict(zip(MODEL_NAMES.values(), queried.mean(axis=(0, 1)).tolist())),
        "rescued": rescued,
        "lost": float((~score & base).sum(axis=1).mean()),
        "rescue_pool": pool,
        "rescue_recall": rescued / pool if pool else 0.0,
        "delta_accuracy": float(delta_accuracy.mean()),
        "accuracy_interval": np.quantile(np.concatenate(boot_accuracy), (0.025, 0.975)).tolist(),
        "delta_cost": float(delta_cost.mean()),
        "cost_interval": np.quantile(np.concatenate(boot_cost), (0.025, 0.975)).tolist(),
    }


def run(results, metadata_dir, output_dir, progress=print):
    with network_disabled() as attempts, threadpool_limits(limits=1):
        data = load_dataset(results, metadata_dir)
        folds = assign_folds(data, output_dir / "folds.csv")
        meta = response_metadata(results, data)
        prices = np.nanmean(data.charges, axis=0)
        names = tuple(MODEL_NAMES.values())
        arms = tuple(names.index(name) for name in ("Haiku", "Sonnet", "Gemini", "Luna"))
        progress(f"{len(data.ids)} questions, fold sizes {np.bincount(folds).tolist()}")
        collect = Collector(data.votes.shape)
        for k in range(FOLDS):
            run_fold(data, folds, k, meta, prices, arms, collect, progress)
        plays = collect.finished()
        mc = data.kinds == "multiple-choice"
        subsets = {"multiple_choice": mc, "open": ~mc, "all": np.ones_like(mc)}
        rows = []
        for (method, goal), replays in plays.items():
            row = {"method": method, "goal": goal, "settings": collect.settings.get((method, goal))}
            for subset, mask in subsets.items():
                row[subset] = summarize(data, replays, prices, folds, mask)
            rows.append(row)
        oracle = {subset: float(data.correct[mask].any(axis=1).mean()) for subset, mask in subsets.items()}
        error_corr = np.corrcoef((~data.correct[mc]).T)
        summary = {
            "source": results.name,
            "source_sha256": data.source_hash,
            "questions": len(data.ids),
            "multiple_choice": int(mc.sum()),
            "open": int((~mc).sum()),
            "saved_answers": int(data.votes.size),
            "review_flags": data.review_flags,
            "folds": FOLDS,
            "fold_sizes": np.bincount(folds).tolist(),
            "network_attempts": len(attempts),
            "models": list(names),
            "prices_per_1k": dict(zip(names, (prices * 1000).tolist())),
            "oracle": oracle,
            "agreement": agreement_by_subset(data, np.flatnonzero(mc)),
            "error_correlation": {f"{names[a]}-{names[b]}": float(error_corr[a, b])
                                  for a in range(len(names)) for b in range(a + 1, len(names))},
            "rows": rows,
        }
    write_predictions(data, folds, plays, prices, output_dir / "predictions.csv")
    return summary


def write_predictions(data, folds, plays, prices, path):
    """Per-question answers of each policy at the primary goal (first order for CaMVo)."""
    names = tuple(MODEL_NAMES.values())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("question_id", "subject", "question_type", "fold", "method", "answer",
                         "queried", "cost_usd", "correct", "correct_rate_over_orders"))
        for (method, goal), replays in plays.items():
            if goal not in (None, PRIMARY_TARGET):
                continue
            first = replays[0]
            correct = scores(data, first)
            rate = np.mean([scores(data, play) for play in replays], axis=0)
            cost = first.queried @ prices
            for i, qid in enumerate(data.ids):
                writer.writerow((qid, data.subjects[i], data.kinds[i], folds[i], method, first.answers[i],
                                 "|".join(names[a] for a in np.flatnonzero(first.queried[i])),
                                 f"{cost[i]:.7f}", int(correct[i]), f"{rate[i]:.4f}"))


# ---------------------------------------------------------------- report

FAMILY = {
    "Contextual": ("#257de0", "Contextual router"),
    "Learned stop": ("#f47230", "Learned-stop cascade (new)"),
    "CaMVo": ("#00b894", "CaMVo"),
}
BASELINE = ("#8c8c8c", "Baselines")
# Hand-placed labels (text, x, y, alignment) for the crowded low-cost cluster of the primary points.
PLACEMENT = {
    "Learned stop, prompt + response features": ("Learned stop (both feature sets)", 0.05, 89.25, "left"),
    "Learned stop, prompt features": None,
    "Cascade, Gemini fallback": ("Cascade (Gemini)", 1.22, 87.7, "right"),
    "Cascade, Sonnet tie-break": ("Cascade (Sonnet)", 1.6, 87.2, "left"),
    "Contextual logistic": ("Contextual logistic", 2.25, 87.62, "left"),
    "Contextual boosting": ("Contextual boosting", 2.3, 88.55, "left"),
    "Fixed Gemini": ("Fixed Gemini", 3.15, 90.3, "center"),
    "Train-fold subject router": ("Subject router", 3.55, 89.45, "left"),
    "Label-calibrated CaMVo": ("Calibrated CaMVo", 3.5, 88.75, "left"),
}


def family(method):
    for key, style in FAMILY.items():
        if key in method:
            return style
    return BASELINE


def pct(value):
    return f"{100 * value:.2f}%"


def interval(values, scale=100, unit=""):
    return f"[{scale * values[0]:+.2f}, {scale * values[1]:+.2f}]{unit}"


def primary_rows(summary):
    return [row for row in summary["rows"] if row["goal"] in (None, PRIMARY_TARGET)]


def plot(summary, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.5, 6), dpi=200)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    points = []
    for row in summary["rows"]:
        metrics = row["multiple_choice"]
        color, label = family(row["method"])
        primary = row["goal"] in (None, PRIMARY_TARGET)
        ax.scatter(metrics["cost"], 100 * metrics["accuracy"], s=70 if primary else 34,
                   color=color, edgecolor="white", linewidth=1.4, zorder=3,
                   alpha=1 if primary else 0.55, label=label)
        points.append((metrics["cost"], metrics["accuracy"]))
        if primary:
            point = (metrics["cost"], 100 * metrics["accuracy"])
            if row["method"] not in PLACEMENT:
                ax.annotate(row["method"], point, xytext=(6, 4), textcoords="offset points",
                            fontsize=7.5, color="#191919")
            elif PLACEMENT[row["method"]] is not None:
                text, x, y, align = PLACEMENT[row["method"]]
                ax.annotate(text, point, xytext=(x, y), ha=align, va="center", fontsize=7.5,
                            color="#191919", arrowprops=dict(arrowstyle="-", color="#9a9a9a",
                                                              linewidth=0.6, shrinkA=2, shrinkB=4))
    edge = frontier(points)
    ax.plot([c for c, _ in edge], [100 * a for _, a in edge], color="#191919", linewidth=1,
            linestyle=(0, (3, 3)), zorder=2, label="Pareto frontier")
    from matplotlib.lines import Line2D
    used = {family(row["method"]) for row in summary["rows"]}
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=color,
                      markeredgecolor="white", label=label)
               for color, label in (BASELINE, *FAMILY.values()) if (color, label) in used]
    handles.append(Line2D([], [], color="#191919", linewidth=1, linestyle=(0, (3, 3)), label="Pareto frontier"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    ax.set_xlabel("USD per 1,000 multiple-choice questions (fixed mean recorded charge per model)",
                  fontsize=9, color="#666666")
    ax.set_ylabel("Accuracy on 10,861 multiple-choice questions (%)", fontsize=9, color="#666666")
    ax.set_title("Full MMMU, 5-fold cross-fitted: large dots = 88% goal or fixed policy; "
                 "small = 85/90/92% goals", fontsize=9.5, color="#191919", loc="left")
    ax.set_xlim(-0.2, 9.4)
    ax.set_ylim(81.4, 90.6)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors="#666666", labelsize=8)
    fig.tight_layout()
    fig.savefig(path)


def render_report(summary, output_dir):
    rows = summary["rows"]
    prices = summary["prices_per_1k"]
    lines = [
        "# 全量 MMMU 离线路由比对（5 折交叉拟合）",
        "",
        f"- 数据：`{summary['source']}`，{summary['questions']:,} 道题（选择题 {summary['multiple_choice']:,}，"
        f"开放题 {summary['open']:,}），{summary['saved_answers']:,} 条已保存回答。SHA-256 `{summary['source_sha256'][:16]}…`",
        f"- 模型 API 调用 0 次，网络连接尝试 {summary['network_attempts']} 次。",
        f"- 5 折按学科×题型分层，折大小 {summary['fold_sizes']}。每折做一次测试折；需要标签的方法只在另外 4 折上训练，"
        "并在其中下一折（内层验证折）上选超参数，再用全部 4 折重训。每道题的结果都来自没见过它标签的模型。",
        "- 成本：各模型在全表上已知费用的均值（USD/千题）：" + "，".join(f"{k} ${v:.3f}" for k, v in prices.items()) + "。",
        "- 主指标是选择题准确率；开放题按归一化文本比较，仅供参考。区间为相对固定 Gemini 的配对 bootstrap 95% 区间（按题重采样 2000 次）。",
        f"- CaMVo 每折作为独立在线流回放 {len(TEST_SEEDS)} 个题目顺序，表中为平均值。",
        "",
        f"## 主表（目标 {PRIMARY_TARGET:.0%} 或无需目标的方法）",
        "",
        "| 方法 | 选择题准确率 | Δ准确率 vs Gemini (pp) [95% CI] | USD/千题 | Δ成本 [95% CI] | 调用/题 | 救回/丢失 | 开放题 | 全部题 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(primary_rows(summary), key=lambda r: r["multiple_choice"]["cost"]):
        m, o, a = row["multiple_choice"], row["open"], row["all"]
        lines.append(
            f"| {row['method']} | {pct(m['accuracy'])} | {100 * m['delta_accuracy']:+.2f} {interval(m['accuracy_interval'])} "
            f"| ${m['cost']:.2f} | {m['delta_cost']:+.2f} {interval(m['cost_interval'], 1)} | {m['calls']:.2f} "
            f"| {m['rescued']:.0f}/{m['lost']:.0f} | {pct(o['accuracy'])} | {pct(a['accuracy'])} |")
    oracle = summary["oracle"]
    lines += [
        f"| Question-level oracle（仅作参照） | {pct(oracle['multiple_choice'])} | – | – | – | – | – "
        f"| {pct(oracle['open'])} | {pct(oracle['all'])} |",
        "",
        "救回 = Gemini 答错而该方法答对的选择题数；丢失 = Gemini 答对而该方法答错。",
        "",
        "![成本-准确率](frontier.png)",
        "",
        "## 各目标下的操作点（选择题）",
        "",
        "| 方法 | 目标 | 准确率 ± 顺序SD | USD/千题 | 调用/题 | 达标次数 | 内层验证达标的折数 | 各折准确率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for method in TARGETED:
        for row in (r for r in rows if r["method"] == method):
            m = row["multiple_choice"]
            feasible = sum(s["validation_feasible"] for s in row["settings"])
            folds = " / ".join(f"{100 * v:.1f}" for v in m["fold_accuracy"])
            lines.append(
                f"| {method} | {row['goal']:.0%} | {pct(m['accuracy'])} ± {100 * m['accuracy_sd']:.2f} "
                f"| ${m['cost']:.2f} | {m['calls']:.2f} | {m['passes'][str(row['goal'])]}/{m['orders']} "
                f"| {feasible}/{FOLDS} | {folds} |")
    lines += [
        "",
        "达标次数 = 准确率达到该目标的题目顺序数（确定性方法只有 1 个顺序）。内层验证未达标时，该折使用验证准确率最高的设置。",
        "",
        "## 各方法的模型查询率（选择题，主目标）",
        "",
        "| 方法 | " + " | ".join(summary["models"]) + " | 实际记录费用 USD/千题 |",
        "|---|" + "---|" * (len(summary["models"]) + 1),
    ]
    for row in sorted(primary_rows(summary), key=lambda r: r["multiple_choice"]["cost"]):
        m = row["multiple_choice"]
        lines.append(f"| {row['method']} | " + " | ".join(pct(m["query_rates"][name]) for name in summary["models"])
                     + f" | ${m['recorded_cost']:.2f} |")
    lines += [
        "",
        "## 选择题上的一致性与误差相关",
        "",
        "| 模型组合 | 全部有效且一致 | 一致时准确率 |",
        "|---|---|---|",
    ]
    for item in summary["agreement"]:
        lines.append(f"| {item['models']} | {pct(item['agreement'])} ({item['agreements']:,}) "
                     f"| {pct(item['accuracy_when_agree'])} |")
    lines += ["", "误差相关系数：" + "，".join(f"{k} {v:.2f}" for k, v in summary["error_correlation"].items()) + "。",
              "", f"自动评分标记待复核的回答：{summary['review_flags']:,} 条（大多为开放题）。", ""]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def write_comparison(summary, path):
    fields = ("method", "goal", "subset", "questions", "orders", "accuracy", "accuracy_sd", "delta_accuracy",
              "accuracy_ci_low", "accuracy_ci_high", "cost", "delta_cost", "cost_ci_low", "cost_ci_high",
              "recorded_cost", "calls", "rescued", "lost")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row in summary["rows"]:
            for subset in ("multiple_choice", "open", "all"):
                m = row[subset]
                writer.writerow((row["method"], "" if row["goal"] is None else row["goal"], subset, m["questions"],
                                 m["orders"], m["accuracy"], m["accuracy_sd"], m["delta_accuracy"],
                                 *m["accuracy_interval"], m["cost"], m["delta_cost"], *m["cost_interval"],
                                 m["recorded_cost"], m["calls"], m["rescued"], m["lost"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-csv", type=Path, default=Path("result_all.csv"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("mmmu_test_sample"))
    parser.add_argument("--output-dir", type=Path, default=Path("bandit/output/full-mmmu"))
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = run(args.results_csv, args.metadata_dir, args.output_dir,
                  progress=lambda message: print(message, flush=True))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_comparison(summary, args.output_dir / "comparison.csv")
    plot(summary, args.output_dir / "frontier.png")
    render_report(summary, args.output_dir)
    for name in ("report.md", "frontier.png", "comparison.csv", "predictions.csv", "summary.json", "folds.csv"):
        print(args.output_dir / name)


if __name__ == "__main__":
    main()
