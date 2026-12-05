"""Paired offline replay of every online single-model routing policy on all questions of result_all.csv.

Each round a policy picks one model for the question, pays that model's mean recorded charge and then
sees only that model's saved correctness (bandit feedback). All policies replay the same 30 question
orders at the same four accuracy targets. Grading is the option-aware grading of routing_trials, so
the numbers match the Direction 1-3 experiments. No model API is called and sockets are blocked.

Policies: Original FT-UCB, Tight FT-UCB, FT KL-UCB (c = 0 and c = 3), FT LCB, per-subject KL-UCB,
domain primal-dual UCB and Thompson sampling (several kappa), and prior-centred primal-dual Thompson
sampling with cross-fitted subject and handcrafted-feature priors. The primal-dual policies are also
run with a small safety margin on their internal target.

    python -m bandit.online_all     # -> bandit/output/final/online/summary.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import socket
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

from question_features.predict import cross_fit

from .compare import network_disabled
from .domain_compare import GlobalFT, PerDomainFT
from .domain_dual import DomainPrimalDualUCB
from .domain_oracle import oracle_routing
from .domain_thompson import DomainPrimalDualThompson
from .full_mmmu import assign_folds
from .prior_thompson import PriorPrimalDualThompson
from .routing_trials import MODEL_NAMES, TEST_SEEDS, load_dataset

TARGETS = (0.80, 0.825, 0.85, 0.89)
MARGIN = 0.0025
STEP = 250
KAPPAS = (5, 20, 50, math.inf)
PRIOR_KAPPAS = (20, math.inf)


def tag(kappa):
    return "inf" if math.isinf(kappa) else f"{kappa:g}"


def policy_specs():
    """id -> (family, label, builder name, keyword arguments, internal-target margin)."""
    specs = {
        "ft_ucb": ("ft", "Original FT-UCB", "global_ft", {"kind": "ucb_original"}, 0.0),
        "ft_tight": ("ft", "Tight FT-UCB", "global_ft", {"kind": "ucb_tight"}, 0.0),
        "ft_kl": ("ft", "FT KL-UCB (c = 0)", "global_ft", {"kind": "kl_ucb"}, 0.0),
        "ft_kl_c3": ("ft", "FT KL-UCB (c = 3)", "global_ft", {"kind": "kl_ucb_c3"}, 0.0),
        "ft_lcb": ("ft", "FT LCB", "global_ft", {"kind": "lcb"}, 0.0),
        "kl_per_subject": ("ft", "Per-subject KL-UCB", "per_subject_ft", {"kind": "kl_ucb"}, 0.0),
    }
    for kappa in KAPPAS:
        specs[f"pd_ucb_k{tag(kappa)}"] = ("pd", f"Domain PD-UCB (kappa = {tag(kappa)})", "pd_ucb",
                                          {"kappa": kappa}, 0.0)
        specs[f"pd_ts_k{tag(kappa)}"] = ("pd", f"Domain PD-TS (kappa = {tag(kappa)})", "pd_ts",
                                         {"kappa": kappa}, 0.0)
    for predictor in ("subject", "handcrafted"):
        for kappa in PRIOR_KAPPAS:
            specs[f"prior_{predictor}_k{tag(kappa)}"] = (
                "pd", f"Prior PD-TS, {predictor} prior (kappa = {tag(kappa)})", "prior_ts",
                {"predictor": predictor, "kappa": kappa}, 0.0)
    for base in ("pd_ucb_k50", "pd_ts_k50", "prior_subject_kinf", "prior_handcrafted_kinf"):
        family, label, builder, kwargs, _ = specs[base]
        specs[f"{base}_margin"] = (family, f"{label} + margin", builder, kwargs, MARGIN)
    return specs


SPECS = policy_specs()
STATE = SimpleNamespace()


def _deny(*args, **kwargs):
    raise RuntimeError("Network connections are disabled for offline comparisons")


def _init_worker(state):
    socket.create_connection = socket.socket.connect = socket.socket.connect_ex = _deny
    STATE.__dict__.update(state)


def build(policy_id, target, seed):
    _, _, builder, kwargs, margin = SPECS[policy_id]
    models, costs, internal = STATE.models, STATE.costs, target + margin
    if builder == "global_ft":
        return GlobalFT(models, costs, internal, kwargs["kind"], f"ft:{seed}")
    if builder == "per_subject_ft":
        return PerDomainFT(models, costs, internal, kwargs["kind"], f"ft:{seed}")
    if builder == "pd_ucb":
        return DomainPrimalDualUCB(models, costs, internal, kappa=kwargs["kappa"], beta=0.5, eta=1.0)
    if builder == "pd_ts":
        return DomainPrimalDualThompson(models, costs, internal, kappa=kwargs["kappa"], eta=1.0, seed=f"ts:{seed}")
    if builder == "prior_ts":
        return PriorPrimalDualThompson(models, costs, internal, STATE.priors[kwargs["predictor"]],
                                       kappa=kwargs["kappa"], eta=1.0, seed=f"ts:{seed}")
    raise ValueError(builder)


def fallback(policy, domain):
    inner = getattr(policy, "policy", None)
    if inner is None and hasattr(policy, "policies"):
        inner = policy.policies.get(domain)
    return inner is not None and inner.last_decision["phase"] == "uniform_fallback"


def replay_task(task):
    """One full pass over one question order; returns totals and per-window curves."""
    policy_id, target, seed = task
    policy = build(policy_id, target, seed)
    ids, subjects, correct, models = STATE.ids, STATE.subjects, STATE.correct, STATE.models
    price = np.array([STATE.costs[m] for m in models])
    column = {m: j for j, m in enumerate(models)}
    mu = STATE.mu
    best = STATE.reference[target]
    order = np.random.default_rng(seed).permutation(len(ids))
    n = len(order)
    marks = list(range(STEP, n, STEP)) + [n]
    curves = {key: [] for key in ("accuracy", "cost", "cost_regret", "quality_regret", "lambda")}
    window = np.zeros(len(models))
    window_shares = []
    picks = np.zeros(len(models))
    hits = spent = cost_regret = quality_regret = 0.0
    fallbacks = 0
    mark = 0
    for step, index in enumerate(order, start=1):
        subject, qid = subjects[index], ids[index]
        model = policy.select(subject, qid)
        arm = column[model]
        outcome = int(correct[index, arm])
        decision = getattr(policy, "last_decision", None)
        fallbacks += fallback(policy, subject)
        policy.update(subject, model, outcome, qid)
        hits += outcome
        spent += price[arm]
        picks[arm] += 1
        window[arm] += 1
        if best is not None:
            cost_regret += max(0.0, price[arm] - price[best])
        quality_regret += max(0.0, target - mu[arm])
        if step == marks[mark]:
            curves["accuracy"].append(hits / step)
            curves["cost"].append(spent / step * 1000)
            curves["cost_regret"].append(cost_regret * 1000)
            curves["quality_regret"].append(quality_regret)
            curves["lambda"].append(decision.get("accuracy_price", float("nan")) if decision else float("nan"))
            window_shares.append((window / window.sum()).tolist())
            window[:] = 0
            mark += 1
    return {
        "policy": policy_id, "target": target, "seed": int(seed),
        "accuracy": hits / n, "cost": spent / n * 1000, "shares": (picks / n).tolist(),
        "fallbacks": fallbacks, "curves": curves, "window_shares": window_shares,
    }


def predictor_quality(name, predicted, correct, names):
    return {
        "predictor": name,
        "brier": {names[j]: float(np.mean((predicted[:, j] - correct[:, j]) ** 2)) for j in range(len(names))},
        "auc": {names[j]: float(roc_auc_score(correct[:, j], predicted[:, j])) for j in range(len(names))},
    }


def run(results, metadata_dir, folds_path, workers, progress=print):
    with network_disabled() as attempts:
        data = load_dataset(results, metadata_dir)
        folds = assign_folds(data, folds_path)
        models = list(data.models)
        names = [MODEL_NAMES[m] for m in models]
        costs = {m: float(np.nanmean(data.charges[:, j])) for j, m in enumerate(models)}
        correct = data.correct.astype(int)
        mu = correct.mean(axis=0)
        price = np.array([costs[m] for m in models])
        reference = {}
        for target in TARGETS:
            feasible = [j for j in range(len(models)) if mu[j] >= target]
            reference[target] = min(feasible, key=lambda j: (price[j], j)) if feasible else None

        splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(folds.max() + 1)]
        subjects = sorted(set(data.subjects))
        design = np.column_stack((data.subjects[:, None] == np.array(subjects), data.features)).astype(float)
        predicted = {
            "pooled": cross_fit("pooled", correct.astype(float), data.subjects, splits),
            "subject": cross_fit("subject", correct.astype(float), data.subjects, splits),
            "handcrafted": cross_fit("handcrafted", correct.astype(float), data.subjects, splits, design),
        }
        progress("priors fitted")
        quality = [predictor_quality(name, p, correct, names) for name, p in predicted.items()]
        priors = {name: {qid: {m: float(predicted[name][i, j]) for j, m in enumerate(models)}
                         for i, qid in enumerate(data.ids)} for name in ("subject", "handcrafted")}

        state = {"ids": data.ids, "subjects": data.subjects, "correct": correct, "models": models,
                 "costs": costs, "mu": mu, "reference": reference, "priors": priors}
        tasks = [(policy_id, target, int(seed)) for policy_id in SPECS for target in TARGETS for seed in TEST_SEEDS]
        runs = []
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(state,)) as pool:
            for done, result in enumerate(pool.map(replay_task, tasks, chunksize=4), start=1):
                runs.append(result)
                if done % 120 == 0 or done == len(tasks):
                    progress(f"{done}/{len(tasks)} replays")

        table = {qid: {m: SimpleNamespace(correct=int(correct[i, j])) for j, m in enumerate(models)}
                 for i, qid in enumerate(data.ids)}
        domains = dict(zip(data.ids, data.subjects))
        oracle = {}
        for target in TARGETS:
            for scope, per_domain in (("global", False), ("subject", True)):
                result = oracle_routing(table, domains, models, costs, target, per_domain)
                oracle[f"{scope}:{target}"] = {
                    "cost": None if result["cost_usd"] is None else result["cost_usd"] * 1000,
                    "accuracy": result["accuracy"]}
        subject_rows = []
        for subject in subjects:
            mask = data.subjects == subject
            subject_rows.append({"subject": subject, "questions": int(mask.sum()),
                                 "accuracy": dict(zip(names, correct[mask].mean(axis=0).tolist()))})

    aggregates = []
    checkpoints = list(range(STEP, len(data.ids), STEP)) + [len(data.ids)]
    for policy_id, (family, label, _, kwargs, margin) in SPECS.items():
        for target in TARGETS:
            group = [r for r in runs if r["policy"] == policy_id and r["target"] == target]
            acc = np.array([r["accuracy"] for r in group])
            usd = np.array([r["cost"] for r in group])
            curves = {key: np.nanmean([r["curves"][key] for r in group], axis=0).tolist()
                      for key in group[0]["curves"]}
            curves["accuracy_sd"] = np.std([r["curves"]["accuracy"] for r in group], axis=0, ddof=1).tolist()
            aggregates.append({
                "policy": policy_id, "family": family, "label": label, "margin": margin,
                "kappa": None if "kappa" not in kwargs else (None if math.isinf(kwargs["kappa"]) else kwargs["kappa"]),
                "target": target, "orders": len(group),
                "accuracy": float(acc.mean()), "accuracy_sd": float(acc.std(ddof=1)),
                "accuracy_min": float(acc.min()), "accuracy_max": float(acc.max()),
                "cost": float(usd.mean()), "cost_sd": float(usd.std(ddof=1)),
                "passes": int((acc >= target).sum()),
                "shares": dict(zip(names, np.mean([r["shares"] for r in group], axis=0).tolist())),
                "fallbacks": float(np.mean([r["fallbacks"] for r in group])),
                "cost_regret": float(np.mean([r["curves"]["cost_regret"][-1] for r in group])),
                "quality_regret": float(np.mean([r["curves"]["quality_regret"][-1] for r in group])),
                "curves": curves,
                "window_shares": np.mean([r["window_shares"] for r in group], axis=0).tolist(),
            })
    return {
        "source": results.name, "source_sha256": data.source_hash, "questions": len(data.ids),
        "multiple_choice": int((data.kinds == "multiple-choice").sum()), "open": int((data.kinds == "open").sum()),
        "saved_answers": int(data.votes.size), "subjects": len(subjects), "network_attempts": len(attempts),
        "orders": len(TEST_SEEDS), "seeds": [int(s) for s in TEST_SEEDS], "targets": list(TARGETS),
        "margin": MARGIN, "step": STEP, "checkpoints": checkpoints, "models": names,
        "prices_per_1k": dict(zip(names, (price * 1000).tolist())),
        "fixed": {name: {"accuracy": float(mu[j]), "cost": float(price[j] * 1000)} for j, name in enumerate(names)},
        "reference_model": {str(t): None if j is None else names[j] for t, j in reference.items()},
        "oracle": oracle, "any_correct": float(correct.any(axis=1).mean()),
        "subject_accuracy": subject_rows, "predictor_quality": quality,
        "policies": {pid: {"family": s[0], "label": s[1], "margin": s[4]} for pid, s in SPECS.items()},
        "aggregates": aggregates,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-csv", type=Path, default=Path("result_all.csv"))
    parser.add_argument("--metadata-dir", type=Path, default=Path("mmmu_test_sample"))
    parser.add_argument("--folds", type=Path, default=Path("artifacts/full_mmmu/folds.csv"))
    parser.add_argument("--output", type=Path, default=Path("bandit/output/final/online/summary.json"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    summary = run(args.results_csv, args.metadata_dir, args.folds, args.workers, lambda m: print(m, flush=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
