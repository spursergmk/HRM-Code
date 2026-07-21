# Downstream Manifest Freeze — 2026-07-21

## Result

The HumanEval/SWE-bench downstream unit gate passed on the GPU instance. The
SWE-bench Lite 4K manifest builder found all 300 Lite test instances eligible
and froze a deterministic 20-instance development set plus a disjoint
50-instance one-shot final set.

## Frozen contract

- retrieval dataset revision:
  `fb9dafc7ed1897afae5b5ea14d00ec9e41cd2dac`;
- SWE-bench Lite resolved revision:
  `69611d31007e1c6731db8bd5b5c3f2d33f5bab6e`;
- maximum context: 4,096 tokens;
- generation reserve: 1,024 tokens;
- selection uses gold: false;
- rejected instances: none;
- dev SHA-256:
  `27172c8138b143efeb5c59fc4025dcf9a458668dac487ed5f6e06f5852034674`;
- final SHA-256:
  `8d43c7d9ed7b994ef80e9b5d540c398ea6a196a04b73fdd14721473380ebeed3`.

## Interpretation

This validates manifest construction, not model repair capability. The final 50
must remain unused until model, prompt, decoding, and selection decisions are
frozen. The `libgomp` warning came from an invalid `OMP_NUM_THREADS` environment
value and was non-fatal for this CPU manifest build; future commands should set
it to a positive integer.

