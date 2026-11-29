"""Offline checks for full-split preparation, cache reuse, and ID exclusion."""

import shutil
import sys
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from data_prep.__main__ import main
from data_prep.additional import prepare_additional
from data_prep.common import read_json, read_jsonl, sha256_file, write_json, write_jsonl
from data_prep.dataset import download_dataset, load_questions
from data_prep.remaining import prepare_remaining
from data_prep.tests.test_pipeline import TemporaryWorkspace, source_row, write_parquet


class RemainingQuestionsTests(TemporaryWorkspace):
    def setUp(self):
        super().setUp()
        self.hub = self.fake_hub(per_subject=5)
        for name, rows in self.hub.files.items():
            for row in rows:
                row["question"] += f" Problem {row['id']}."
            write_parquet(self.hub.root / name, rows)
        with patch.dict(sys.modules, {"huggingface_hub": self.hub.module()}), redirect_stdout(StringIO()):
            self.parent = download_dataset(
                self.data_dir, subjects=["Accounting", "Physics"], sample_size=3, seed=7,
            )
        self.cache = self.data_dir / ".cache/hub"
        self.snapshot = self.cache / "datasets--MMMU--MMMU/snapshots/fixed-revision"
        for name in self.hub.files:
            self.cache_file(name)
        self.additional = self.data_dir / "additional_2000"
        with redirect_stdout(StringIO()):
            prepare_additional(self.data_dir, self.additional, target_per_subject=3, seed=11)
        for subject in ("Accounting", "Physics"):
            for split, count in [("dev", 2 if subject == "Accounting" else 1), ("validation", 3)]:
                name = f"{subject}/{split}-00000-of-00001.parquet"
                rows = [source_row(f"{split}_{subject}_{i}") for i in range(count)]
                for row in rows:
                    row["question"] += f" Problem {row['id']}."
                self.hub.files[name] = rows
                write_parquet(self.hub.root / name, rows)
        self.output = self.data_dir / "remaining_all"
        self.downloaded = []
        self.module = self.hub.module()

        def download(repo_id, filename, *, repo_type, revision, cache_dir):
            self.assertEqual((repo_id, repo_type, revision), ("MMMU/MMMU", "dataset", "fixed-revision"))
            self.assertEqual(cache_dir, str(self.cache))
            self.downloaded.append(filename)
            return str(self.cache_file(filename))

        self.module.hf_hub_download = download
        for target, message in [
            ("httpx.Client.request", "No external HTTP requests in tests"),
            ("data_prep.collector.api_client", "No model client during preparation"),
        ]:
            blocker = patch(target, side_effect=AssertionError(message))
            blocker.start()
            self.addCleanup(blocker.stop)
        self.preserved = {}
        for folder in (self.data_dir, self.additional):
            result = folder / "runs/sequential/results.csv"
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text("existing model results", encoding="utf-8")
            for path in (folder / "questions.jsonl", folder / "dataset_manifest.json", result):
                self.preserved[path] = path.read_bytes()

    def cache_file(self, name):
        target = self.snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.hub.root / name, target)
        return target

    def prepare_remaining(self, output=None, **kwargs):
        with patch.dict(sys.modules, {"huggingface_hub": self.module}), redirect_stdout(StringIO()):
            return prepare_remaining(self.data_dir, output or self.output, **kwargs)

    def test_all_splits_exclude_both_old_batches_and_preserve_originals(self):
        result = self.prepare_remaining()
        old = list(read_jsonl(self.data_dir / "questions.jsonl")) + list(read_jsonl(self.additional / "questions.jsonl"))
        new = load_questions(self.output)
        self.assertEqual((result["source_questions"], result["excluded_questions"], result["remaining_questions"]), (19, 6, 13))
        self.assertEqual(Counter(q["split"] for q in new), {"dev": 3, "validation": 6, "test": 4})
        self.assertEqual(Counter(q["subject"] for q in new), {"Accounting": 7, "Physics": 6})
        self.assertTrue({q["question_id"] for q in old}.isdisjoint(q["question_id"] for q in new))
        self.assertEqual(result["model_api_calls"], 0)
        self.assertTrue(result["exact_remaining_id_coverage"])
        for path, data in self.preserved.items():
            self.assertEqual(path.read_bytes(), data)

    def test_existing_test_cache_is_reused_without_copying_or_downloading(self):
        self.prepare_remaining()
        self.assertEqual(set(self.downloaded), {name for name in self.hub.files if "/test-" not in name})
        self.assertFalse((self.output / ".cache").exists())
        manifest = read_json(self.output / "dataset_manifest.json")
        self.assertEqual(manifest["cache_dir"], str(self.cache))
        self.assertEqual(len(manifest["source_files"]), 6)

    def test_complete_output_reuse_needs_no_hub_and_does_not_change_questions(self):
        first = self.prepare_remaining()
        before = sha256_file(self.output / "questions.jsonl")
        with patch.object(self.module, "HfApi", side_effect=AssertionError("Network on reuse")):
            self.assertEqual(self.prepare_remaining(), first)
        self.assertEqual(sha256_file(self.output / "questions.jsonl"), before)

    def test_new_output_is_reproducible_from_fully_cached_splits(self):
        self.prepare_remaining()
        with patch.object(self.module, "HfApi", side_effect=AssertionError("Network in offline mode")):
            self.prepare_remaining(output=self.root / "second", offline=True)
        self.assertEqual(sha256_file(self.output / "questions.jsonl"), sha256_file(self.root / "second/questions.jsonl"))

    def test_reusing_prepared_data_does_not_modify_collection_progress(self):
        self.prepare_remaining()
        journal = self.output / "runs/sequential/attempts.jsonl"
        journal.parent.mkdir(parents=True)
        journal.write_text("saved collection progress", encoding="utf-8")
        before = sha256_file(self.output / "questions.jsonl")
        self.prepare_remaining()
        self.assertEqual(journal.read_text(), "saved collection progress")
        self.assertEqual(sha256_file(self.output / "questions.jsonl"), before)

    def test_offline_missing_split_fails_without_network(self):
        with patch.object(self.module, "HfApi", side_effect=AssertionError("Network in offline mode")):
            with self.assertRaisesRegex(ValueError, "Missing parquet"):
                self.prepare_remaining(offline=True)
        self.assertEqual(self.downloaded, [])
        self.assertFalse((self.output / "questions.jsonl").exists())

    def test_test_only_preparation_is_completely_offline(self):
        result = self.prepare_remaining(splits=["test"], offline=True)
        self.assertEqual((result["source_questions"], result["remaining_questions"]), (10, 4))
        self.assertEqual(self.downloaded, [])

    def test_known_cached_source_checksum_mismatch_is_rejected(self):
        (self.snapshot / self.parent["source_files"][0]["file"]).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.prepare_remaining(splits=["test"], offline=True)
        self.assertFalse((self.output / "questions.jsonl").exists())

    def test_missing_second_completed_batch_is_not_silently_ignored(self):
        self.additional.rename(self.data_dir / "moved_additional")
        with self.assertRaisesRegex(ValueError, "Missing excluded dataset"):
            self.prepare_remaining()
        self.assertEqual(self.downloaded, [])

    def test_mixed_dataset_revisions_are_rejected(self):
        manifest = read_json(self.additional / "dataset_manifest.json")
        manifest["resolved_revision"] = "different-revision"
        write_json(self.additional / "dataset_manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "same pinned"):
            self.prepare_remaining()
        self.assertEqual(self.downloaded, [])

    def test_output_cannot_replace_sources_or_use_original_images_runs_or_cache(self):
        for output in [self.data_dir, self.root, self.additional, self.data_dir / "images/new",
                       self.data_dir / "runs/new", self.cache / "new"]:
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "must not overwrite"):
                self.prepare_remaining(output=output)

    def test_changing_settings_cannot_overwrite_prepared_questions(self):
        self.prepare_remaining()
        before = sha256_file(self.output / "questions.jsonl")
        with self.assertRaisesRegex(ValueError, "different preparation settings"):
            self.prepare_remaining(seed=99)
        self.assertEqual(sha256_file(self.output / "questions.jsonl"), before)

    def test_image_tampering_is_detected_when_reusing_output(self):
        self.prepare_remaining()
        q = next(read_jsonl(self.output / "questions.jsonl"))
        (self.output / next(iter(q["images"].values()))).write_bytes(b"damaged")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.prepare_remaining()

    def test_invalid_new_question_aborts_instead_of_silently_losing_coverage(self):
        name = "Accounting/dev-00000-of-00001.parquet"
        self.hub.files[name][0]["answer"] = "?"
        write_parquet(self.hub.root / name, self.hub.files[name])
        with self.assertRaisesRegex(ValueError, "no questions skipped"):
            self.prepare_remaining()
        self.assertFalse((self.output / "dataset_manifest.json").exists())

    def test_distinct_official_ids_with_identical_content_are_kept(self):
        name = "Accounting/dev-00000-of-00001.parquet"
        self.hub.files[name][1]["question"] = self.hub.files[name][0]["question"]
        write_parquet(self.hub.root / name, self.hub.files[name])
        self.assertEqual(self.prepare_remaining()["remaining_questions"], 13)

    def test_duplicate_source_ids_are_rejected(self):
        name = "Accounting/dev-00000-of-00001.parquet"
        self.hub.files[name][1]["id"] = self.hub.files[name][0]["id"]
        write_parquet(self.hub.root / name, self.hub.files[name])
        with self.assertRaisesRegex(ValueError, "duplicate source question IDs"):
            self.prepare_remaining()

    def test_missing_completed_id_in_source_is_rejected(self):
        questions = list(read_jsonl(self.additional / "questions.jsonl"))
        questions[0]["question_id"] = "test_Accounting_999"
        write_jsonl(self.additional / "questions.jsonl", questions)
        manifest = read_json(self.additional / "dataset_manifest.json")
        manifest["questions_sha256"] = sha256_file(self.additional / "questions.jsonl")
        write_json(self.additional / "dataset_manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "missing from the pinned source"):
            self.prepare_remaining()

    def test_offline_missing_shard_is_rejected(self):
        original = self.snapshot / "Accounting/test-00000-of-00001.parquet"
        original.rename(original.with_name("test-00000-of-00002.parquet"))
        with self.assertRaisesRegex(ValueError, "Incomplete parquet shards"):
            self.prepare_remaining(splits=["test"], offline=True)

    def test_cli_and_model_dry_run_work_without_api_requests(self):
        for name in self.hub.files:
            self.cache_file(name)
        with patch.dict(sys.modules, {"huggingface_hub": self.module}), redirect_stdout(StringIO()):
            self.assertEqual(main([
                "prepare-remaining", "--source-dir", str(self.data_dir), "--offline",
            ]), 0)
            self.assertEqual(main([
                "run", "--data-dir", str(self.output), "--config", str(self.config_path), "--dry-run",
            ]), 0)
        self.assertEqual(self.downloaded, [])
        self.assertFalse((self.output / "runs").exists())

    def test_explicit_excluded_directories_include_the_source_only_once(self):
        result = self.prepare_remaining(exclude_dirs=[self.data_dir, self.additional])
        self.assertEqual(result["excluded_questions"], 6)

    def test_unrelated_or_partially_prepared_output_is_not_overwritten(self):
        self.output.mkdir()
        (self.output / "questions.jsonl").write_text("unrelated", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Incomplete or already-used"):
            self.prepare_remaining()
        self.assertEqual((self.output / "questions.jsonl").read_text(), "unrelated")
