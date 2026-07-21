# HRM-Code CPT HumanEval Generation — 2026-07-21

## Result

The HRM-Code continuation-pretrained checkpoint completed deterministic
generation for all 164 HumanEval tasks. This is a generation gate, not yet a
functional pass@1 score.

## Frozen configuration

- checkpoint root: `/root/autodl-tmp/checkpoints/hrm-code/full`;
- checkpoint epoch: 1;
- dataset: `openai/openai_humaneval`;
- resolved revision: `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`;
- context/generation: 4,096/512;
- samples per task: 1;
- temperature: 0;
- tasks generated: 164;
- prompt overflows: 0.

The resulting `samples.jsonl` contains exactly 164 rows. Official isolated code
execution remains required before reporting pass@1.

