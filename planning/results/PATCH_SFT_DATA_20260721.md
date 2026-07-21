# Patch-SFT Data Build — 2026-07-21

## Initial gate result — superseded pending rebuild

The pinned SWE-bench BM25 train stream completed after a recoverable network
retry. Construction passed the automated minimum, context, split, and leakage
gates, but manual inspection then found XML `<patch>` wrappers in the supervised
responses. This version must not be trained and its hashes are retained only as
failed-build provenance.

- source rows: 18,817;
- accepted train/dev: 1,342 / 185;
- packed train/dev tokens: 4,652,937 / 638,397;
- supervised response train/dev tokens: 529,447 / 69,950;
- context/generation reserve: 4,096 / 1,024;
- train/dev instance overlap: 0;
- test split used: false;
- test patch used: false.

Hashes:

- train: `0b08513be3925433ffb52232290e37a2c09c0583be71e9df244655a16bf9c67b`;
- dev: `f745980de990a179113d573575dafdbb8398bc47a9e5bfa62092e4a480273625`;
- inspection: `57f23df34bcd04c7204cd0ca82864c782522bdd7e065d7777a20cb8d00af5444`.

## Selection profile and limitation

Most source rows were rejected: 9,793 lacked every gold-modified file in the
available BM25 context; 7,026 patches exceeded the 1,024-token target reserve;
and 471 patches failed the strict diff parser. The resulting 1,527 examples are
therefore deliberately biased toward short patches whose modified files are
retrievable within 4K. This is appropriate for the constrained patch-SFT pilot
but does not represent the full SWE-bench difficulty distribution.

The internal dev split is instance-level, not repository-level, so it is a
trainer/debugging set. Hyperparameter conclusions should be checked on the
separate frozen SWE dev20 before final selection.

## Budget consequence

The earlier round 5M main target exceeds one accepted train pass. Both low and
full main runs are frozen to 283 complete 16,384-token optimizer steps
(4,636,672 nominal packed tokens), subject to the prepared sampler reporting at
least that many steps. This avoids silently repeating a training prefix.

## Required rebuild

Targets must be normalized to begin exactly with `diff --git` and contain no
opening/closing XML or Markdown wrapper. The builder and regression tests were
updated accordingly. Replace all counts, hashes, and the exact one-pass step
budget with the rebuilt manifest before training.

## Normalized rebuild — accepted

The wrapper-free rebuild completed over all 18,817 source rows and passed:

- accepted train/dev: 1,344 / 185;
- packed train/dev tokens: 4,650,846 / 636,860;
- supervised response train/dev tokens: 521,212 / 68,413;
- train/dev instance overlap: 0;
- test split/test patch used: false / false;
- train SHA-256:
  `e55e67bfa40fb02ca99fe39abeeee3df40db311c4b4de7e6e2aa650c03af8dcb`;
- dev SHA-256:
  `67149d82abd291fced269178a4b16b35910782282ff6577266cf69df4b97b670`;
- inspection SHA-256:
  `7a379d8cb43fcd9fb41bc5b222252f9feac64bae18f40769282f84841a4da73e`.

The rejection profile is 9,829 missing-gold-context, 6,861 target overflow,
591 unextractable/empty patches, and 7 missing-hunk patches. The same short-
patch/retrievable-file selection caveat remains. The nominal matched main
budget is 283 complete steps, pending prepared-sampler confirmation.

## Prepared binary data

Preparation completed for 1,344 train samples and one epoch shuffle. The binary
dataset contains 4,651,010 stored tokens, average sample length 3,460.6, maximum
sample length 4,096, and `max_seq_len=4097`. This is a successful exact context
gate. The 164-token difference from the builder's packed-token estimate is a
tokenization/accounting edge around response newlines; the prepared binary
total is authoritative for training and still yields the same nominal 283-step
ceiling. Sampler availability remains to be checked after fixing the direct-
script import path.

## Sampler budget gate

The prepared sampler reports 1,343 micro-batches, gradient accumulation 4, and
335 available optimizer steps in the single epoch. The requested matched main
budget of 283 steps passes. Maximum post-shift sample length is 4,095. The 283-
step one-pass main contract is therefore final.

## V2 whitespace corruption — superseded again

The strict audit found 245/1,344 train and 29/185 dev targets with hunk count
mismatches. Inspection of an upstream-human Conan patch showed the extractor's
final `.strip()` had removed a legal trailing blank context line (a line whose
diff prefix is one space). This changes hunk counts and corrupts applyability.
The validator correctly exposed the corruption; it must not be relaxed.

V2 JSON and prepared binaries must not be used for pilots. The extractor now
removes only outer CR/LF characters and preserves semantic diff-prefix spaces.
A V3 rebuild through the strict validator is required; accepted V3 gold targets
must have 100% structural validity by construction. Counts, hashes, prepared
tokens, and the exact main step budget must be frozen again from V3.

## V3 strict-valid rebuild — accepted

V3 processed all 18,817 rows and passed a second independent strict audit:

- accepted train/dev: 1,333 / 184;
- strict-valid train/dev: 1,333 / 184 (100% / 100%);
- estimated packed train/dev tokens: 4,613,218 / 633,484;
- supervised response train/dev tokens: 517,384 / 68,110;
- train/dev overlap: 0;
- test split/test patch used: false / false;
- train SHA-256:
  `23acf5bc36460136dba49ad6c350d704ed31eed6626c39a5430e35f6ba951c59`;
- dev SHA-256:
  `c3cdf6b0257a4f62df611f48e148f09813615ef726334b4943cdb5096dfb40f2`;
- inspection SHA-256:
  `997c34705447f8bdf4041945195b1753187445745fb88751b7936d5ca136e109`.

Rejections include 9,334 missing-gold-context, 6,489 target overflow, 591 empty
patches, 877 hunk-count mismatch, 2 invalid hunk bodies, and 7 missing hunks.
This is an intentionally strict and highly selected pilot distribution. The
nominal main ceiling is now 281 steps, pending prepared-sampler confirmation.
