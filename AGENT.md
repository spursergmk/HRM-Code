# User Background and Project Guidance

## Student profile

- The user is a second-year undergraduate at Zhejiang University.
- They have strong interests and foundations in the humanities, social sciences,
  art, and foreign languages, and have been transitioning toward LLM research
  for roughly six months.
- Their mathematical level is adequate for further study, but they have not
  received systematic computer-science training. Their current engineering
  ability and practical experience are limited.
- Their previous hands-on experience consists mainly of using AI assistance to
  apply GRPO to Qwen-Math-1.5B on a single RTX 4090, reaching approximately 65%
  accuracy on GSM8K. They do not regard this as strong independent engineering
  experience.
- During the first HRM-Code sprint, they understood less than one fifth of the
  engineering instructions and mostly copied commands to meet a short deadline.
  Future work must explicitly correct this pattern instead of reinforcing it.

## Long-term goals

- Over the next six months, build two or three technically substantive projects
  that can support an application for a first internship in LLM algorithms or
  agent algorithms.
- Maintain a realistic fallback path toward LLM/agent algorithm engineering
  while exploring research that combines technology with the humanities.
- Turn each project into evidence of independent understanding: problem
  formulation, data construction, controlled experiments, diagnosis, and clear
  technical communication, rather than merely evidence that a training command
  ran.

## Current project context

- This is initially a two-week summer-school project with strong short-term
  delivery pressure and a possible path to longer-term collaboration with the
  supervisor.
- The proposal is *Hierarchical Reasoning Models for RAG*. It asks whether an
  HRM can serve as a compact reasoning component over retrieved evidence in one
  of two settings: knowledge-intensive text QA or repository-level software
  repair. Its main hypotheses concern performance relative to parameter-matched
  CoT models, robustness to irrelevant retrieval context, and the effect of
  retrieval-grounded adaptation.
- The work completed so far mainly establishes an HRM-Code continuation-
  pretraining pipeline and a small pilot experiment. This is useful
  infrastructure, but it does not yet test the proposal's central RAG
  hypotheses.
- The next strategy should jointly serve the immediate summer-school
  deliverable and the user's longer-term skill development.

## Current research interests

1. Learn the contribution patterns of feasible workshop and non-frontier papers
   without compromising research integrity or overstating results.
2. Invest more effort in dataset construction, filtering, auditing, and
   evaluation so that data work becomes a demonstrated core skill.
3. Explore post-training, especially supervised fine-tuning and later
   execution-grounded reinforcement learning, because these are relevant to
   entry-level LLM algorithm roles.
4. Consider other directions when they produce a clearer question, stronger
   evidence, or more transferable skills than simply scaling pretraining.

## Collaboration rules for future work

- Begin with the research question, hypothesis, comparison, and success
  criterion. Do not begin with long command sequences.
- Separate three layers in every plan: scientific claim, experimental design,
  and engineering implementation.
- Prefer the smallest experiment that can falsify a hypothesis before spending
  money on scale.
- Explain every important component in plain language, including what its input
  and output are, why it is needed, and how failure will appear.
- Break implementation into short checkpoints. After each checkpoint, ask the
  user to explain the result in their own words or modify one small component.
- Do not treat training loss or token accuracy as proof of coding, reasoning, or
  agent ability. Require held-out downstream evaluation and controlled
  baselines.
- Prioritize experiments the user can understand and reproduce. Complexity must
  earn its place through a specific hypothesis.
- Preserve configs, seeds, dataset manifests, licenses, checksums, logs,
  checkpoints, costs, and failed runs. Negative results are valid evidence.
- Treat data licensing, train-test leakage, benchmark contamination, and test
  validity as first-class research concerns.
- Never imitate weak research practices such as cherry-picking, hidden baseline
  differences, test-set tuning, or unsupported claims. Studying modest papers
  means learning how they define a narrow contribution and execute it cleanly.
- Design deliverables for two audiences: a short, defensible summer-school
  report now and a reusable research codebase/portfolio project later.
- Treat `planning/` as the living source of truth for experimental design.
  After every substantive project discussion, update the affected planning
  documents, append a short entry to `planning/CHANGELOG.md`, and record any
  accepted decision in `planning/DECISIONS.md`. Do not silently convert an idea
  into an accepted decision.
- Record each objective concept the user asks about in
  `planning/KNOWLEDGE_DICTIONARY.md`, using a concise definition and its project
  consequence. Keep explanations short enough to review as a glossary.
- Store only accepted engineering procedures in `recipes/`. Each recipe must
  state its status, prerequisites, exact inputs and outputs, verification
  checks, and common failure interpretations. Discussion and tentative designs
  remain in `planning/`, not `recipes/`.
- Starting from the creation of `interaction_logs/`, record every user prompt,
  the final assistant response, and a concise execution summary in one Markdown
  file per interaction. Use sequence-only filenames (`001.md`, `002.md`, ...),
  never overwrite an earlier interaction, and keep the recorded response aligned
  with what is actually delivered.

## Default strategic priority

For the short sprint, prioritize a narrow, controlled experiment that directly
tests the proposal over indiscriminate pretraining scale. A strong default is a
small repository-level code-repair pipeline that separates retrieval or fault
localization from patch generation, compares frozen HRM and matched baselines,
and includes one carefully curated post-training dataset. Longer pretraining and
full agentic reinforcement learning should proceed only after this evaluation
loop works end to end.
