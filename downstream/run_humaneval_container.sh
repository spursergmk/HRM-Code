#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
result_dir="${1:?pass the HumanEval result directory}"
result_dir="$(cd "$result_dir" && pwd)"
image="hrm-human-eval:6d43fb9"
command -v docker >/dev/null || {
  echo "docker is unavailable; move this result directory to a Docker host" >&2
  exit 1
}
docker info >/dev/null 2>&1 || {
  echo "the Docker daemon is unavailable; do not execute generated code directly" >&2
  exit 1
}

docker build \
  --build-arg HUMAN_EVAL_REF=6d43fb980f9f \
  -t "$image" -f "$repo_dir/downstream/docker/humaneval.Dockerfile" "$repo_dir"
docker image inspect "$image" --format '{{.Id}}' > "$result_dir/evaluator_image_id.txt"

# The generated programs are untrusted. Runtime has no network, a read-only
# root, bounded CPU/memory/processes, and only the result directory mounted.
docker run --rm \
  --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=256m \
  --cap-drop ALL --security-opt no-new-privileges \
  --cpus 2 --memory 4g --pids-limit 128 \
  -v "$result_dir:/work:rw" \
  "$image" /work/samples.jsonl 2>&1 | tee "$result_dir/evaluator.log"

PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}" \
python3 "$repo_dir/downstream/summarize_humaneval.py" \
  --result-dir "$result_dir"
