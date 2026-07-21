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
