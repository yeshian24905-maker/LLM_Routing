"""Prepare every remaining MMMU question ID without calling any model."""

import random
import re
from collections import Counter
from pathlib import Path

from filelock import FileLock

from .common import read_json, sha256_file, utc_now, write_json, write_jsonl
from .dataset import DATASET_ID, DEFAULT_SEED, SPLITS, SUBJECTS, load_questions, normalize_row


def _completed(source_dir, exclude_dirs, splits, seed):
    paths = list(dict.fromkeys([
        source_dir, *(Path(p).resolve() for p in (
            exclude_dirs if exclude_dirs is not None else [source_dir / "additional_2000"]
        )),
    ]))
    manifests, excluded, provenance, checksums = [], {}, [], {}
    for path in paths:
        if not (path / "dataset_manifest.json").is_file():
            raise ValueError(f"Missing excluded dataset: {path}; check --exclude-dirs")
        manifest = read_json(path / "dataset_manifest.json")
        questions = load_questions(path)
        digest = sha256_file(path / "questions.jsonl")
        if (manifest.get("dataset") != DATASET_ID or not manifest.get("resolved_revision")
                or manifest.get("question_count") != len(questions)
                or manifest.get("questions_sha256") != digest):
            raise ValueError(f"Excluded dataset manifest does not match its questions: {path}")
        for question in questions:
            qid = question["question_id"]
            if qid in excluded:
                raise ValueError(f"Excluded datasets overlap at question ID: {qid}")
            excluded[qid] = question
        for entry in manifest.get("source_files", []):
            name, checksum = entry["file"], entry["sha256"]
            if name in checksums and checksums[name] != checksum:
                raise ValueError(f"Conflicting source checksums: {name}")
            checksums[name] = checksum
        manifests.append(manifest)
        provenance.append({"path": str(path), "questions_sha256": digest, "question_count": len(questions)})
    revision = manifests[0]["resolved_revision"]
    if any(m["resolved_revision"] != revision for m in manifests):
        raise ValueError("Excluded datasets must use the same pinned MMMU revision")
    subjects = sorted(manifests[0]["subjects"])
    if (not subjects or len(set(subjects)) != len(subjects) or set(subjects) - set(SUBJECTS)
            or any(q["subject"] not in subjects or q["split"] not in SPLITS for q in excluded.values())):
        raise ValueError("Excluded questions do not match the source subjects/splits")
    identity = {
        "version": 1, "dataset": DATASET_ID, "resolved_revision": revision,
        "subjects": subjects, "splits": splits, "seed": seed,
        "excluded_dataset_hashes": sorted(p["questions_sha256"] for p in provenance),
    }
    return paths, excluded, provenance, checksums, identity


def _source_names(files, subjects, splits):
    """Check every declared shard, including when using only a local snapshot."""
    selected = []
    for subject in subjects:
        for split in splits:
            pattern = re.compile(re.escape(f"{subject}/{split}") + r"-(\d{5})-of-(\d{5})\.parquet")
            shards = [(name, pattern.fullmatch(name)) for name in files]
            shards = [(name, match) for name, match in shards if match]
            if not shards:
                raise ValueError(f"Missing parquet for {subject}/{split}; download it by omitting --offline")
            totals = {int(match[2]) for _, match in shards}
            indices = {int(match[1]) for _, match in shards}
            if len(totals) != 1 or totals == {0} or indices != set(range(next(iter(totals)))):
                raise ValueError(f"Incomplete parquet shards for {subject}/{split}")
            selected.extend((name, subject, split) for name, _ in sorted(shards))
    return selected


def _validate_output(output_dir, identity, excluded):
    manifest = read_json(output_dir / "dataset_manifest.json")
    if manifest.get("preparation") != identity:
        raise ValueError("Prepared output uses different preparation settings or excluded datasets")
    if any(manifest.get(k) != identity[k] for k in ("dataset", "resolved_revision", "subjects", "splits")):
        raise ValueError("Prepared manifest does not match the requested dataset")
    questions = load_questions(output_dir)
    ids = {q["question_id"] for q in questions}
    source_ids = manifest.get("source_question_ids", [])
    in_scope = {qid for qid, q in excluded.items() if q["split"] in identity["splits"]}
    if (len(set(source_ids)) != len(source_ids) or not in_scope.issubset(source_ids)
            or ids != set(source_ids) - in_scope or ids.intersection(excluded)):
        raise ValueError("Prepared questions do not exactly cover the remaining source IDs")
    counts = dict(Counter(f"{q['subject']}/{q['split']}" for q in questions))
    if (manifest.get("question_count") != len(questions)
            or manifest.get("questions_sha256") != sha256_file(output_dir / "questions.jsonl")
            or manifest.get("question_ids") != [q["question_id"] for q in questions]
            or manifest.get("counts") != counts
            or manifest.get("source_question_count") != len(source_ids)
            or sum(manifest.get("source_counts", {}).values()) != len(source_ids)
            or any(q["subject"] not in identity["subjects"] or q["split"] not in identity["splits"]
                   for q in questions)):
        raise ValueError("Prepared question counts or metadata are inconsistent")
    validation = {
        "dataset": DATASET_ID, "resolved_revision": identity["resolved_revision"],
        "splits": identity["splits"], "source_questions": len(source_ids),
        "excluded_questions": len(excluded), "excluded_questions_in_requested_splits": len(in_scope),
        "remaining_questions": len(questions), "overlapping_question_ids": 0,
        "duplicate_question_ids": 0, "exact_remaining_id_coverage": True,
        "source_counts": manifest["source_counts"], "remaining_counts": counts,
        "remaining_by_split": dict(Counter(q["split"] for q in questions)),
        "images_verified": sum(len(q["images"]) for q in questions),
        "questions_sha256": sha256_file(output_dir / "questions.jsonl"), "model_api_calls": 0,
    }
    write_json(output_dir / "validation.json", validation)
    return validation


def prepare_remaining(source_dir, output_dir, exclude_dirs=None, splits=SPLITS,
                      seed=DEFAULT_SEED, offline=False):
    """Reuse test cache, fetch missing splits, and exclude all completed IDs.

    Different official IDs are retained even when their prompt contents match.
    An invalid new source row aborts preparation instead of silently losing coverage.
    Complete outputs are revalidated locally and never resampled on a repeat call.
    """
    import pyarrow.parquet as pq

    source_dir, output_dir = Path(source_dir).resolve(), Path(output_dir).resolve()
    if not splits or set(splits) - set(SPLITS):
        raise ValueError("Use dev, validation, or test splits")
    splits = [split for split in SPLITS if split in splits]
    paths, excluded, provenance, checksums, identity = _completed(source_dir, exclude_dirs, splits, seed)
    cache_root = source_dir / ".cache" / "hub"
    protected = [cache_root, *(p / name for p in paths for name in ("images", "runs"))]
    if (any(p == output_dir or p.is_relative_to(output_dir) for p in paths)
            or any(output_dir.is_relative_to(p) for p in protected)):
        raise ValueError("Remaining output must not overwrite an excluded dataset, images, runs, or cache")
    snapshot = cache_root / "datasets--MMMU--MMMU" / "snapshots" / identity["resolved_revision"]
    if not snapshot.resolve().is_relative_to(cache_root.resolve()):
        raise ValueError("Invalid pinned dataset cache path")
    output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_dir / "prepare.lock"), timeout=0):
        if (output_dir / "dataset_manifest.json").exists():
            result = _validate_output(output_dir, identity, excluded)
            print(f"Reused and verified {result['remaining_questions']} remaining questions; no network or model calls")
            return result
        if (output_dir / "questions.jsonl").exists() or (output_dir / "runs").exists():
            raise ValueError("Incomplete or already-used output; restore its preparation manifest before continuing")
        if offline:
            files = [p.relative_to(snapshot).as_posix() for p in snapshot.glob("*/*.parquet")]
        else:
            from huggingface_hub import HfApi, hf_hub_download
            files = HfApi().list_repo_files(DATASET_ID, repo_type="dataset", revision=identity["resolved_revision"])
        names = _source_names(files, identity["subjects"], splits)
        sources, source_ids, source_counts = [], set(), Counter()
        for name, subject, split in names:
            local = snapshot / name
            if not local.is_file():
                if offline:
                    raise ValueError(f"Missing cached parquet: {name}; omit --offline to download")
                local = Path(hf_hub_download(
                    DATASET_ID, name, repo_type="dataset", revision=identity["resolved_revision"],
                    cache_dir=str(cache_root),
                ))
                print(f"Downloaded {name}", flush=True)
            if not local.resolve().is_relative_to(cache_root.resolve()):
                raise ValueError(f"Source parquet leaves the cache directory: {name}")
            digest = sha256_file(local)
            if name in checksums and digest != checksums[name]:
                raise ValueError(f"Cached parquet checksum mismatch: {name}")
            ids = pq.read_table(local, columns=["id"]).column("id").to_pylist()
            if (any(not isinstance(qid, str) or not qid for qid in ids)
                    or len(set(ids)) != len(ids) or source_ids.intersection(ids)):
                raise ValueError(f"Invalid or duplicate source question IDs: {name}")
            source_ids.update(ids)
            source_counts[f"{subject}/{split}"] += len(ids)
            sources.append((name, subject, split, local, digest, ids))
        in_scope = {qid for qid, q in excluded.items() if q["split"] in splits}
        if not in_scope.issubset(source_ids):
            raise ValueError("Excluded question IDs are missing from the pinned source dataset")
        if not source_ids - set(excluded):
            raise ValueError("No remaining questions in the selected splits")

        selected = []
        for name, subject, split, local, _, ids in sources:
            positions = [i for i, qid in enumerate(ids) if qid not in excluded]
            if not positions:
                continue
            source = pq.read_table(local)
            for position in positions:
                row = source.slice(position, 1).to_pylist()[0]
                try:
                    selected.append(normalize_row(row, subject, split, output_dir))
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(f"Cannot prepare {row['id']} from {name}; no questions skipped: {exc}") from exc
            del source
            print(f"Prepared {len(positions)} remaining questions from {name}", flush=True)
        random.Random(f"{seed}:remaining-order").shuffle(selected)
        if {q["question_id"] for q in selected} != source_ids - set(excluded):
            raise ValueError("Prepared rows do not match the remaining source IDs")
        image_stats = Counter()
        for question in selected:
            for info in question["image_processing"].values():
                image_stats["images"] += 1
                for flag in ("reencoded", "flattened_transparency", "resized", "exif_rotated"):
                    image_stats[flag] += int(info[flag])
        write_jsonl(output_dir / "questions.jsonl", selected)
        write_json(output_dir / "dataset_manifest.json", {
            "dataset": DATASET_ID, "requested_revision": identity["resolved_revision"],
            "resolved_revision": identity["resolved_revision"], "created_at": utc_now(),
            "subjects": identity["subjects"], "splits": splits, "preparation": identity,
            "excluded_datasets": provenance, "excluded_completed_question_count": len(excluded),
            "source_question_count": len(source_ids), "source_question_ids": sorted(source_ids),
            "source_counts": dict(source_counts),
            "source_files": [{"file": name, "sha256": digest} for name, _, _, _, digest, _ in sources],
            "cache_dir": str(cache_root),
            "sampling": {"method": "all remaining official question IDs, globally shuffled", "seed": seed,
                         "sample_size": len(selected)},
            "question_count": len(selected), "question_ids": [q["question_id"] for q in selected],
            "counts": dict(Counter(f"{q['subject']}/{q['split']}" for q in selected)),
            "question_types": dict(Counter(q["question_type"] for q in selected)),
            "image_stats": dict(image_stats), "skipped_rows": [],
            "questions_sha256": sha256_file(output_dir / "questions.jsonl"),
        })
        result = _validate_output(output_dir, identity, excluded)
        print(f"Prepared {result['remaining_questions']} remaining questions; no model API calls")
        return result
