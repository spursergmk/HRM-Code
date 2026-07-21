#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
result_dir="${1:?pass the HumanEval result directory}"
result_dir="$(cd "$result_dir" && pwd)"
image="hrm-human-eval:6d43fb9"

docker build \
  --build-arg HUMAN_EVAL_REF=6d43fb980f9f \
  -t "$image" -f "$repo_dir/downstream/docker/humaneval.Dockerfile" "$repo_dir"
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/evaluator_image_id.txt"

# The generated programs are untrusted. Runtime has no network, a read-only
# root, bounded CPU/memory/processes, and only the result directory mounted.
docker run --rm \
  --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=256m \
  --cpus 2 --memory 4g --pids-limit 128 \
  -v "$result_dir:/work:rw" \
  "$image" /work/samples.jsonl
