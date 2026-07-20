# Career Portfolio Strategy for HRM-Code

## Recommendation

Continue the project after the summer school, but time-box the extension to
roughly four to six focused weeks. Treat HRM-Code as one of the user's planned
two or three deep portfolio projects, not as an indefinitely scaling research
program.

The career objective is not to prove that HRM is a frontier architecture. It is
to produce auditable evidence that the user can independently execute and
explain a complete LLM workflow:

```text
data provenance and cleaning
→ continuation pretraining
→ retrieval-grounded SFT
→ controlled ablations
→ generation/execution evaluation
→ reproducible artifact and failure analysis
```

## Why this project has industrial value

The project can demonstrate several transferable skills relevant to LLM,
post-training, coding-model, evaluation, and Agent internships:

- streaming, filtering, deduplication, manifests, licensing, and leakage audit;
- tokenizer-aware dataset construction and objective design;
- single-GPU distributed training, BF16, gradient accumulation, checkpointing,
  interruption diagnosis, and warm-start recovery;
- target-only SFT and selective-module adaptation;
- RAG data construction, controlled noise, and evidence ablation;
- separating LM metrics from generated and executable task metrics;
- experiment registries, fixed baselines, reproducibility, and negative-result
  analysis.

The HRM architecture itself is niche. The portfolio narrative must therefore
lead with transferable methodology, not with an unsupported claim that HRM is
better than Transformers.

## Current weaknesses from an internship perspective

- Much of the first implementation was executed by copying AI-generated
  commands, so independent understanding is not yet demonstrated.
- The current corpus has unknown licenses, which prevents a defensible public
  model release.
- The strongest completed metric is still next-token validation, not functional
  code generation or repository repair.
- The project does not yet contain retrieval-grounded SFT results, module
  controls, a stable generation adapter, or SWE-bench evidence.
- A large repository with many scripts is not automatically a strong portfolio
  artifact if the candidate cannot explain data flow, tensor shapes, failure
  modes, and experimental choices in an interview.

## Four-to-six-week extension

### Block 1: Finish the narrow H3 experiment

- Build and audit the issue-plus-BM25-to-file-localization dataset.
- Implement frozen, low-only, full, and high-only scopes.
- Complete SFT pilots and the matched 5M-token matrix.
- Report clean/noisy/ablation grounding and retention results.

### Block 2: Add functional evaluation

- Integrate the teammate's frozen HumanEval/SWE-bench adapter.
- Run the same HRM checkpoints under fixed prompts and decoding.
- Add patch-format/application diagnostics even if resolved rate is low.
- Archive per-instance predictions and a failure taxonomy.

### Block 3: Make the artifact defensible

- Publish code, configs, manifests, synthetic examples, and tests.
- Do not release the unknown-license corpus or derived weights without a release
  review.
- If public weights are important, rebuild a smaller permissively licensed
  dataset and reproduce one representative run.
- Add a one-command small-data demo that does not require private artifacts.

### Block 4: Convert work into interview evidence

- Write a concise technical report and model/data cards.
- Record a five-minute architecture/data/evaluation walkthrough.
- Prepare an experiment table with hypotheses, controls, results, cost, and
  failures.
- Reimplement or modify one core component without copy-pasting instructions.
- Practice explaining every command's input, output, failure condition, and
  verification evidence.

## Completion gate

Archive the project and move to the next portfolio project when the user can:

1. draw the complete data/model/evaluation flow from memory;
2. explain PrefixLM, target masking, H/L freezing, token batching, checkpoint
   recovery, and Recall@k without notes;
3. reproduce a small end-to-end run from a clean environment;
4. diagnose one deliberately introduced data or training failure;
5. show at least one controlled post-training comparison and one generation or
   execution result;
6. clearly state what the evidence does and does not prove.

## Do not spend the extension on

- scaling the same private CPT corpus to more tokens without a new question;
- extending context length before the 4K retrieval experiment works;
- adding GRPO before SFT and deterministic rewards are established;
- chasing a publication at the expense of understanding and reproducibility;
- polishing infrastructure that never appears in a result or interview story.

## Relationship to later projects

After HRM-Code reaches the completion gate, the second project should emphasize
Agent systems and execution: tool use, environment interaction, trajectory data,
and evaluation. A third project may emphasize a humanistic or multilingual
application. This produces a broader portfolio than spending all six months on
one niche architecture.

