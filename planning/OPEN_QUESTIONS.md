# Open Questions

These questions require explicit team decisions. They must not be silently
resolved by implementation convenience.

## Scientific scope

1. Is the short project centered on fault localization, patch generation, or
   end-to-end SWE-bench resolution?
2. Which one of H1-H3 is the primary hypothesis? Are the others secondary?
3. What result is sufficient for the summer-school deliverable if end-to-end
   resolve rate is zero?
3d. After the H3 and downstream results exist, is the evidence best framed as a
    legitimate workshop/student-track short paper, a reproducibility/negative-
    result report, or only a portfolio artifact?
3e. Which team members made authorship-level contributions, what does the
    summer-school agreement permit, and may the Zhejiang University affiliation
    be used for an independent submission without implying institutional
    endorsement?

## Baseline fairness

3a. Which general 1-1.6B Transformer starting checkpoint best supports the
    same-CPT control without already being a mature code specialist?
3b. Should the controlled Transformer use a base checkpoint (cleaner CPT
    comparison) or an instruction checkpoint (usable CoT reader but vulnerable
    to instruction forgetting)?
3c. Is fairness defined by model tokens, raw bytes/examples, estimated FLOPs,
    wall-clock budget, or a declared combination?

4. Will `deepseek-ai/deepseek-coder-1.3b-instruct` pass the frozen practical
   CoT baseline smoke gate, or will the Qwen2.5-Coder-1.5B backup be required?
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

15. Which HumanEval implementation and decoding settings are canonical?
16. Which SWE-bench variant and subset will be used for development and final
    reporting?
17. Which reasoning-retention suite and non-inferiority margin will test H3?
18. How many random seeds are affordable for the main comparison?
19. Should the primary H2 noise condition use fixed-token replacement (proposed)
or additive distractors? The choice must be frozen before evaluation.
19c. **Resolved by D029:** run HumanEval retention first, then one bounded
oracle-span repair pilot; do not continue full-diff scaling.

## Storage and transfer

19a. After the billing interruption, which current-run artifacts exist: no
     checkpoint, a 50M/100M weights-only snapshot, or a complete epoch
     model-plus-optimizer checkpoint?
19b. For future long runs, what rolling interval balances recovery loss and the
     time/disk cost of writing one full checkpoint?

20. What are the measured sizes of clean Parquet, ready data, the base model,
    one full optimizer checkpoint, environments, caches, and logs?
21. What sustained transfer rate is available between AutoDL and Aliyun Drive?
22. At what dataset scale should `tokens.npy` be replaced by a sharded loader
    with a bounded local cache?
23. Which concrete Aliyun Drive transfer tool/API will be used so checkpoint
    upload and checksum verification can become an exact engineering recipe?
