# MMMU Data Preparation

This package builds saved-response routing datasets. The default sample is **1000 MMMU questions × 4 models = 4000 raw observations**; an existing 3000-question collection can also be extended to all three MMMU splits. Each model is asked each question **once**. The pipeline records the raw response next to the ground-truth answer. It does **not** parse, score, or re-ask; reviewing and grading happen afterwards, outside this package.

| File | Responsibility |
| --- | --- |
| `__main__.py` | Command-line entry point (`download`, `prepare-additional`, `prepare-remaining`, `check-models`, `pilot`, `run`, `export`) |
| `dataset.py` | Seeded, subject-balanced sampling, image handling, multimodal prompts |
| `remaining.py` | All remaining official question IDs across dev/validation/test, excluding completed datasets |
| `collector.py` | Parallel requests, retries for failed requests, billing lookups, resumable journal |
| `pilot.py` | Small paid trial on one model and a report with questions, options, images, and raw responses |
| `common.py` | Configuration, file I/O, journal recovery, exports and summaries |

## Setup

Python 3.10+ is required (developed with 3.15 via [uv](https://docs.astral.sh/uv/)). From the project root:

```bash
uv venv --python 3.15 .venv
uv pip install --python .venv -r data_prep/requirements.txt
source .venv/bin/activate
python -m unittest discover -s data_prep/tests      # offline, no network, no cost
```

The API key is read from the environment and never written to disk:

```bash
export OPENROUTER_API_KEY="..."
```

**Set a spending limit on this OpenRouter key in the OpenRouter dashboard before any paid step.** The code has no budget feature on purpose: when the key's limit is reached, OpenRouter answers HTTP 402 and the collector stops all workers.

On macOS, wrap long steps (download, full run) in `caffeinate -dims ...` so the machine does not sleep.

## Workflow

```bash
# 1. Download the sample (whole test split is ~3.3 GB because images are embedded; see "Dataset")
caffeinate -dims python -m data_prep download

# 2. Offline check of every prompt and image (no API calls)
python -m data_prep run --dry-run

# 3. Check model IDs, image support, request parameters, and live prices
python -m data_prep check-models

# 4. Pilot: cheapest model (by live price) on the first 10, then 100 questions
python -m data_prep pilot --n 10
python -m data_prep pilot --n 100
#    -> read data_prep/output/mmmu_test_sample/runs/pilot_<model>_<n>/pilot_report.md

# 5. Full collection: 1000 questions x 4 models
caffeinate -dims python -m data_prep run
```

Defaults: data in `data_prep/output/mmmu_test_sample/`, full run in its `runs/default/`. Use `python -m data_prep <command> --help` for all options, for example `run --models <id> --limit N`, `run --workers-per-model N`, `download --seed N --sample-size N|all --splits dev validation test`.

## Prepare 2000 additional questions without model requests

To extend an existing 1000-question sample to 100 questions per subject (3000 total),
prepare only the missing questions from the original pinned parquet cache:

```powershell
python -m data_prep prepare-additional --source-dir mmmu_test_sample --target-per-subject 100 --seed 20261121
python -m data_prep run --data-dir mmmu_test_sample/additional_2000 --dry-run
```

The first command excludes every original question ID and identical prompt content, then selects `100 - original_count`
new questions for each subject. For the existing sample, ten subjects receive 66 new
questions and twenty receive 67, giving exactly 2000 new questions. The dataset revision
and parquet checksums must match the original manifest; missing cache files cause an
error, with no fallback downloads. Neither command sends network or model requests.

Output is `mmmu_test_sample/additional_2000/`: `questions.jsonl`, `images/`,
`dataset_manifest.json`, and `validation.json` with ID overlap, image verification and
the original/additional/combined counts for each subject. Identical prompt content
(subject, question text, options and image hashes) is also excluded within the new batch.
The original questions and
all existing collection records stay unchanged. Repeating the preparation command with
the same settings revalidates and reuses this output; it does not add another batch.
All this data remains under the ignored `mmmu_test_sample/` directory.

Only after preparation and validation, a separate paid collection can use the existing
four-model config and a new run directory:

```powershell
python -m data_prep run --data-dir mmmu_test_sample/additional_2000 --output-dir mmmu_test_sample/additional_2000/runs/sequential --requests-per-minute 15
```

This collects 8000 new model-question outcomes. It does not merge the two batches or
replace the original run; preparation alone creates no new model responses.

## Extend the completed 3000 questions to all MMMU splits

From the repository root, prepare every remaining question using one command:

```powershell
python -m data_prep prepare-remaining --source-dir mmmu_test_sample
```

Defaults are **dev + validation + test**, with exclusions read from both
`mmmu_test_sample/questions.jsonl` and
`mmmu_test_sample/additional_2000/questions.jsonl`. The source dataset is always
excluded. `--exclude-dirs` replaces the default additional-folder list, so include
`additional_2000` along with any further completed dataset folders when using it.
Both completed datasets must have valid manifests and the same pinned revision.
A missing exclusion folder causes an error so that an old batch is not silently
collected again.

For the existing collection, the expected counts are:

| Split | Full dataset | Already collected | Remaining |
| --- | ---: | ---: | ---: |
| dev | 150 | 0 | 150 |
| validation | 900 | 0 | 900 |
| test | 10500 | 3000 | 7500 |
| Total | 11550 | 3000 | **8550** |

Preparation shares the original `mmmu_test_sample/.cache/hub` cache. Cached test
parquet files are checksum-verified and reused directly; only missing files are
downloaded from Hugging Face at the original pinned revision. There is no cache
copy, no need to prepare all 11550 images first, and **no model API call or API key
requirement**. Initial preparation uses internet access to list source files and
download missing dev/validation files. `--offline` forbids network access and,
for a new output, requires all requested splits and shards to already be cached.

Output is `mmmu_test_sample/remaining_all/`: `questions.jsonl`, only the remaining
questions' images, `dataset_manifest.json`, `validation.json`, and a preparation
lock. Validation verifies exact remaining-ID coverage, zero old-ID overlap, unique
IDs, checksums and images. Invalid source questions stop preparation rather than
being silently skipped. Exclusion is **by official question ID**: distinct official
IDs with identical contents are retained to cover the full benchmark. Area sizes
follow the full dataset rather than a fixed per-area quota.

Repeating the command revalidates and reuses a complete output locally, without
network access or changing its question list. Downloads and partially prepared
images can be reused after an interruption. A changed seed, exclusion set or split
selection is rejected for an existing prepared output. The two original batches,
their results and the existing merged CSV are not modified.

Then validate the actual request inputs offline:

```powershell
python -m data_prep run --data-dir mmmu_test_sample/remaining_all --dry-run
```

The existing collection should report `8550 questions x 4 models = 34200 pairs`.
Check that the four configured models are still available before starting paid
collection:

```powershell
python -m data_prep check-models
python -m data_prep run --data-dir mmmu_test_sample/remaining_all --output-dir mmmu_test_sample/remaining_all/runs/sequential --retry-errors
```

The final command makes paid model requests. It uses all four models in
`data_prep/config.json` unless `--models` selects a subset. Re-run the same command
with the same data and output directories to resume; keep `attempts.jsonl` and
`run_manifest.json`. Output remains the same 13-column `results.csv` format at
`mmmu_test_sample/remaining_all/runs/sequential/results.csv`. Collection does not
automatically merge with the original 12000 records. A completed new batch has
34200 records; merging once with the original collection gives 46200 records,
subject to retaining recorded refusals/errors for review.

All new raw data remains inside the ignored `mmmu_test_sample/` directory. The
preparation command does not start collection or modify model settings.

## Dataset

- **Source:** MMMU `test` split (10,500 questions, all with released answers), pinned to the resolved Hugging Face commit recorded in `dataset_manifest.json`.
- **Sampling:** 1000 questions split as evenly as possible over the 30 subjects (33 or 34 each). The seed (default `20261116`) decides both the questions and which subjects get the extra one, so the same command always gives the same sample. Unusable rows are skipped, listed in `skipped_rows`, and replaced by the next question in that subject's seeded order.
- **Order:** `questions.jsonl` is globally shuffled, so the first N questions (`--limit N`, `pilot --n N`) are a mixed-subject subset of the 1000 and the pilot's questions are part of the final sample.
- **Download size:** each subject's split is a single parquet row group, so rows cannot be fetched individually; the download reads whole files (~3.3 GB for `test`). Files are cached under the data directory and resumable.
- **Images:** original JPEG/PNG bytes are kept whenever possible. Images with real transparency are composited onto **white** (a plain RGB conversion turns transparent areas black). EXIF-rotated, CMYK and other formats are re-encoded; images over 7680 px per side or 3.75 MB are scaled down to stay within provider limits. Every change is recorded per image in `image_processing` and counted in `image_stats`.
- **Answers:** about 0.3% of `correct_answer` values are Python-list strings of accepted alternatives, e.g. `"['$Al_2S_3$', 'Al2S3']"`. They are stored unchanged; graders must treat them as "any of these".
- Ground-truth answers and explanations are never put into prompts.

## Collection rules

- **One question, one answer.** Whatever the model returns is recorded as is: empty answers, refusals, truncated output (`finish_reason=length`), answers without an `<answer>` tag. None of these are errors and none are re-asked.
- **Only requests with no model response are retried automatically**: network errors, timeouts, HTTP 408/429/5xx, and HTTP 200 bodies that only carry such an error. Up to `max_attempts` (5) tries with exponential backoff that honors `Retry-After`. Every try is logged in `transport_attempts`. A timed-out request may still have been processed and billed upstream; this cannot be detected.
- **HTTP 401/402 and generic 403** stop all workers; requests already in flight are still recorded. A 403 explicitly identifying input moderation through `metadata.reasons` and `metadata.flagged_input` is recorded as `moderation_error` and does not stop unrelated questions. Such refusals are preserved for review and excluded from `--retry-errors`.
- **Missing billing data** (`accounting_error`): only the billing endpoint is queried again (on the next `run`), never the model.
- `run --retry-errors` re-sends only pairs that ended with an `api_error` (no model response). Re-asking pairs that did get a response is a separate, later step after manual review.
- **Model settings** (`config.json`): all models share `reasoning.effort = "low"`, `max_tokens = 16384`, and a 600 s timeout. `concurrency_per_model` (8) requests run in parallel per model, 32 in total.

## Rate-Limited Accounts

Concurrency and requests per minute are different limits. Use `--requests-per-minute` to pace every POST attempt, including retries, across all selected models: providers count requests per API key, not per model. On 429 errors, retries also honor `Retry-After` or `X-RateLimit-Reset`, including headers embedded in the error metadata, and the cooldown applies to all models.

With `--requests-per-minute` and no `--workers-per-model`, the number of requests in flight follows the measured response time: requests per second x mean seconds per request (last 20 requests), plus one, at most 32. A single worker would otherwise cap the rate at 60 / response time, for example 4 per minute when a request takes 15 s. The pacer still limits how often requests start, so extra workers cannot exceed the rate. The current value is printed whenever it changes. `--workers-per-model N` sets a fixed number per model instead, for providers that also limit concurrent requests.

For an account limited to 20 requests per minute, run at 15 per minute. To repair only API failures among the first 110 questions and refresh the pilot report:

```powershell
python -m data_prep pilot --model openai/gpt-5.6-luna --n 110 --output-dir data_prep/output/mmmu_test_sample/runs/sequential --retry-errors --requests-per-minute 15
```

Keep the original data directory and output directory. Existing responses are skipped; `--retry-errors` only selects API-error rows without captured response text. An absent `finish_reason` after HTTP 429 means no completion was received. To continue through all 1000 questions, use the same command with `--n 1000`. Pacing and worker options do not change the experiment identity, so the existing journal can be resumed.

Legacy 403 moderation failures are classified when the journal is read, so resuming skips them without another model request. Their original HTTP status, provider payload, and journal lines remain available. Summaries and pilot reports list input moderation refusals separately from API errors. Ordinary permission or budget errors still stop the run. A completed run with only moderation refusals has exit code 0; unresolved API/accounting errors or unsent pairs still return 1.

## Output

`results.csv` / `results.jsonl` hold the latest observation per `(question_id, model)` with 13 fields:

| Field | Meaning |
| --- | --- |
| `question_id`, `subject`, `question_type` | From MMMU |
| `model` | Full model ID used in the request |
| `raw_response` | Model text exactly as returned (refusal text if the model refused; null if no response) |
| `correct_answer` | Ground-truth answer, unchanged |
| `finish_reason` | As reported, e.g. `stop`, `length` |
| `input_tokens`, `output_tokens` | Reported usage; output includes reasoning tokens |
| `reasoning_tokens` | Reported reasoning tokens (subset of output), null if not reported |
| `cost` | Actual billed USD (`usage.cost`, else `/generation` `total_cost`); 0 is a real value |
| `latency` | Seconds for the final HTTP attempt |
| `error` | `api_error: ...`, `moderation_error: ...`, or `accounting_error: ...`; null otherwise |

Other files in the run directory:

- `attempts.jsonl`: append-only journal holding the full API payloads (including reasoning text), request settings, retries, and billing queries.
- `summary.json`: per-model counts, `finish_reason` distribution, empty responses, tokens, cost, and latency percentiles. `all_requests` totals billing over every request, including re-sent ones.
- `run_manifest.json` and `catalogs/`: run settings and price snapshots.

The pilot's `pilot_report.md` includes the source question, labeled options, local images, ground-truth answer, and unmodified model response for each recorded pair. Open it in VS Code and press `Ctrl+Shift+V` to preview the images. Questions are joined from `questions.jsonl`; rebuilding the report uses existing records without model requests.

Re-running the same command resumes and skips recorded pairs. A file lock prevents two runs in one directory, and changing data, prompts, or `config.json` request settings requires a new `--output-dir`. `python -m data_prep export --run-dir DIR` rebuilds the exports from the journal without network access.

References: [MMMU dataset](https://huggingface.co/datasets/MMMU/MMMU), [OpenRouter usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting).
