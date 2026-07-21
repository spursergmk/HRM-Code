FROM python:3.10-slim

ARG HUMAN_EVAL_REF
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && git clone https://github.com/openai/human-eval.git /opt/human-eval \
    && cd /opt/human-eval \
    && git checkout "$HUMAN_EVAL_REF" \
    && pip install --no-cache-dir /opt/human-eval \
    && apt-get purge -y git \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/* /opt/human-eval/.git

ENTRYPOINT ["evaluate_functional_correctness"]
