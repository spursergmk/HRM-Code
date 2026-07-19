# Open Questions

These questions require explicit team decisions. They must not be silently
resolved by implementation convenience.

## Scientific scope

1. Is the short project centered on fault localization, patch generation, or
   end-to-end SWE-bench resolution?
2. Which one of H1-H3 is the primary hypothesis? Are the others secondary?
3. What result is sufficient for the summer-school deliverable if end-to-end
   resolve rate is zero?

## Baseline fairness

4. Which CoT/Transformer model will be used as the practical baseline?
5. Is a parameter-matched but differently pretrained model acceptable, or is a
   smaller controlled training comparison required for architecture claims?
6. What compute quantity will be matched: training tokens, optimizer FLOPs,
   wall-clock budget, or inference budget?

## Data

7. Will the current `license=unknown` corpus be restricted to private pilots?
8. What licensed source will support a public checkpoint?
9. How will repository-level duplication and SWE-bench contamination be tested?
10. Which retrieval-grounded training source will be used, and which instances
    remain strictly held out?

## Training and context

11. What are the numerical HRM-Code-v0 capability thresholds?
12. What is the maximum GPU-hour and monetary budget?
13. What context length is justified after HRM-tokenizer length analysis?
14. Which checkpoints and token budgets should be evaluated before scaling?

## Evaluation

15. Which HumanEval/MBPP implementation and decoding settings are canonical?
16. Which SWE-bench variant and subset will be used for development and final
    reporting?
17. Which reasoning-retention suite and non-inferiority margin will test H3?
18. How many random seeds are affordable for the main comparison?
19. Should the primary H2 noise condition use fixed-token replacement (proposed)
    or additive distractors? The choice must be frozen before evaluation.

## Storage and transfer

20. What are the measured sizes of clean Parquet, ready data, the base model,
    one full optimizer checkpoint, environments, caches, and logs?
21. What sustained transfer rate is available between AutoDL and Aliyun Drive?
22. At what dataset scale should `tokens.npy` be replaced by a sharded loader
    with a bounded local cache?
23. Which concrete Aliyun Drive transfer tool/API will be used so checkpoint
    upload and checksum verification can become an exact engineering recipe?
