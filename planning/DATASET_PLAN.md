# Dataset Plan

## Current dataset: `hrm_code_100m_v2` pilot

### Executed D0 result (2026-07-19)

The implemented D0 audit passed on the AutoDL GPU instance:

- 13 Parquet files, 97,580 train rows, 211 validation rows, and 185 test rows;
- zero repository-identifier overlap among train, validation, and test;
- zero normalized exact duplicate files;
- zero exact normalized file matches against 3,141 HumanEval/MBPP
  fingerprints;
- largest train language: Python at 29.94% of normalized source bytes;
- largest repository: `haojiang2020/Number-Generator` at 0.2424%;
- ready train data: 151,642,367 tokens and 113,736 samples;
- ready validation data: 717,140 tokens and 342 samples;
- ready-data metadata, token-array lengths, indices, and SHA-256 generation
  passed.

The gate passed with one explicit warning: all 97,976 rows remain
`license=unknown`, so the corpus and resulting checkpoint remain private-pilot
artifacts. The contamination result covers exact normalized file matches only;
near-duplicates and embedded benchmark fragments remain outside this audit.

### Data lineage

- Source family: `bigcode/starcoderdata`, streamed one language subset at a
  time from Hugging Face.
- Languages present: C, C++, C#, Go, Java, JavaScript, PHP, Python, Ruby, Rust,
  Shell, SQL, and TypeScript.
- Storage path used in the GPU pilot:
  `/root/autodl-tmp/hrm-code-data/03_ready/hrm_code_100m_v2`.
- Durable transfer/storage design: AutoDL CPU streaming and cleaning, Aliyun
  Drive archival, then AutoDL GPU tokenization/training.
- The exact pinned source revision and final per-language quotas are not yet
  preserved in the local repository artifacts and must be recovered or marked
  unknown in the data card.

### Cleaning actually implemented

The streaming cleaner:

- normalizes BOMs, line endings, and trailing newlines;
- rejects files smaller than 100 bytes or larger than 1,000,000 bytes;
- rejects NUL bytes and empty content;
- removes common dependency, vendor, build, generated, cache, and minified
  paths/files;
- rejects lines longer than 10,000 characters and files with extreme average
  line length;
- rejects a small explicit set of private-key, AWS-key, and GitHub-token
  patterns;
- performs global exact deduplication by SHA-256 of normalized content through a
  shared SQLite database;
- records raw and normalized hashes and writes bounded Zstandard-compressed
  Parquet shards with SHA-256 manifest entries.

This is conservative syntactic cleaning. It is not semantic quality filtering,
near-duplicate removal, compilation checking, or comprehensive secret scanning.

### Split construction

A stable SHA-256 hash of `repo_name`, not individual files, determines the
split. This prevents the same repository name from appearing in multiple
splits. The observed clean-file counts are:

| Split | Files | Share |
|---|---:|---:|
| Train | 97,580 | 99.60% |
| Validation | 211 | 0.22% |
| Test | 185 | 0.19% |
| Total | 97,976 | 100.00% |

The split is repository-aware but very small on validation and test. It does not
remove forks, near-identical repositories, or temporal contamination.

### PrefixLM conversion

- Tokenizer: the HRM-Text tokenizer.
- Input instruction: language, repository name, file path, and up to 256 tokens
  of immediately preceding code.
- Target: the following source-code tokens plus an HRM end token.
- Long files are divided into multiple sequential continuation samples.
- Stored samples are below 4,097 tokens so the autoregressive shift yields a
  maximum runtime sequence of 4,096 tokens.

Prepared train statistics:

| Statistic | Value |
|---|---:|
| Accepted train files | 97,580 |
| Prepared PrefixLM samples | 113,736 |
| Exact stored tokens | 151,642,367 |
| Maximum sample tokens | 4,096 |
| Mean sample tokens | 1,333.28 |

### License status

All 97,976 clean rows reported `license=unknown`. The default permissive-license
allowlist correctly rejected the corpus; the private pilot was produced only by
explicitly allowing `unknown`.

Consequences:

- the corpus may be used only as a private engineering/research pilot under the
  current project policy;
- the data and a checkpoint trained on it should not be presented as a clean
  distributable release;
- license recovery or corpus replacement is mandatory for a public model.

## What the dataset currently supports

It can support a private experiment in domain continuation pretraining and
in-domain next-token validation. It does not by itself train issue
understanding, repository retrieval, fault localization, patch generation,
tool use, or test-driven repair.

## Current strengths

1. The pipeline fits small disks by streaming and bounded sharding.
2. Exact normalized-content deduplication spans all selected languages.
3. Repository-level hashing is safer than a random file split.
4. The HRM tokenizer produces exact final token accounting.
5. Data provenance fields, hashes, reports, and deterministic seeds are
   supported by the code.

## Current gaps and risks

### Critical

1. **Unknown licenses:** blocks a defensible public dataset/checkpoint release.
2. **No benchmark decontamination:** overlap with HumanEval, MBPP, SWE-bench
   repositories, solutions, or related forks has not been checked.
3. **Incomplete local data card:** source revision, language quotas, repository
   counts, and full reject/dedup statistics are not consolidated.

### High priority

4. **Exact deduplication only:** renamed, reformatted, forked, or lightly edited
   copies remain.
5. **Tiny held-out splits:** 211 validation and 185 test files may cover too few
   repositories/languages for stable checkpoint selection.
6. **Weak quality signal:** files are not parsed, compiled, linked to tests, or
   scored for generated-code probability and repository quality.
7. **Unknown language balance:** the current repository does not preserve a
   verified per-language file/token distribution for the final corpus.

### Medium priority

8. **Completion-only objective:** a 256-token local prefix teaches local
   continuation more than long-range repository understanding.
9. **No explicit data mixture:** tests, documentation, source files, and diffs
   are not separately classified or weighted.
10. **No long-context distribution:** the maximum is 4K and the mean is only
    1.33K, so current data cannot train reliable 13K-context use.
11. **Limited secret detection:** three regex families are not a complete
    credential or personal-information audit.

## Improvement plan

### Stage D0: Audit the existing pilot before further training

Produce a versioned data card containing:

- source revision and collection commands, or explicit `unknown` markers;
- per-language files, repositories, bytes, exact tokens, and sample counts;
- repository-size concentration and the largest contributors;
- P50/P90/P95/P99/max sample, prefix, and target lengths;
- split-level repository and language coverage;
- rejection counts and exact-duplicate counts;
- license distribution;
- hashes for all manifests and prepared metadata.

This audit is required even if the corpus remains private.

### D0 pass/fail gate for the seven-day run

The audit is not merely documentation. The current ready dataset may be frozen
without modification only if all of the following hold:

- clean and ready manifests/metadata are internally consistent;
- train and validation repository identifiers do not overlap;
- no one repository or language catastrophically dominates the token budget;
- direct matches to downstream benchmark prompts, reference solutions, tests,
  or gold patches are absent or quarantined;
- sample-length and truncation statistics match the intended 4K experiment;
- the private-only license limitation is recorded and accepted.

Non-critical imperfections (for example, exact-only rather than near-duplicate
removal) may remain as disclosed pilot limitations. Critical failures require a
new data version before the full CPT run.

This distinction separates **audit** from **rebuild**: the audit reads and
measures the dataset; a rebuild changes filtering, splits, samples, or
tokenization and must receive a new version name.

### Stage D1: Build a licensed and leakage-aware corpus

- Use a source/view with reliable repository-level license metadata.
- Apply an explicit permissive-license allowlist approved by the team.
- Record repository URL, commit/revision, license evidence, and collection time.
- Remove or quarantine repositories and examples associated with final
  evaluation benchmarks.
- Split by canonical repository/fork family and preferably by time.
- Reserve larger, stratified validation and test sets with minimum language and
  repository coverage.

### Stage D2: Improve quality and deduplication

- Add MinHash or another near-duplicate detector at file and repository level.
- Canonicalize forks and mirrors before splitting.
- Parse source code with language-aware parsers where practical.
- detect generated, minified, vendored, notebook-output, and machine-produced
  files more robustly;
- add comprehensive secret scanning and quarantine logs;
- score repository quality using tests, build metadata, stars/activity only as
  documented signals rather than absolute truth.

### Stage D3: Define controlled training mixtures

Create explicit categories rather than one undifferentiated code stream:

- source-code continuation;
- tests paired with source code;
- docstring/documentation-to-code examples;
- issue/commit/diff examples;
- retrieval-grounded issue-to-location or issue-to-patch examples.

The exact proportions are not yet decided. Compare mixtures at the same token
budget before attributing gains to scale.

### Stage D4: Add long-context data only after measurement

Retokenize candidate SWE-bench BM25 inputs and long repositories with the HRM
tokenizer. Measure length percentiles and truncation at 4K, 8K, 12K, and 16K.
Construct an explicit length curriculum only after selecting the minimum useful
context window.

## Recommended short-sprint policy

1. Keep the existing 151.6M-token corpus as a private `pilot-v1` artifact.
2. Audit it and apply the D0 pass/fail gate before committing to the full
   continuation-pretraining run.
3. Use it to produce an internal HRM-Code-v0 and learn whether code CPT yields a
   measurable capability signal.
4. Do not publish the corpus or claim license-clean training.
5. Build `licensed-v2` in parallel if the project will continue beyond the
   summer-school deadline.
6. At equal token budget, compare at least one stronger-curation variant before
   scaling beyond the pilot.

## Deferred but mandatory compliance task

Dataset compliance is scheduled as a later project phase so it does not block
the private summer-school pilot. Before any public dataset, checkpoint, or
commercial-use claim, the project must complete provenance recovery, license
allowlisting, attribution/NOTICE preservation, upstream deletion/opt-out
handling, and a documented release review. Deferral is not a waiver of the
requirement.
