#!/usr/bin/env bash
set -Eeuo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${1:?pass the directory containing HumanEval model result directories}"
root="$(cd "$root" && pwd)"
labels=(hrm_code_cpt localization_low localization_full localization_high patch_main_full_v3)

for label in "${labels[@]}"; do
  result="$root/$label"
  [[ -f "$result/samples.jsonl" ]] || { echo "missing $result/samples.jsonl" >&2; exit 1; }
  if [[ ! -f "$result/summary.json" ]]; then
    bash "$repo_dir/downstream/run_humaneval_container.sh" "$result"
  fi
done

PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}" \
python3 "$repo_dir/downstream/collect_humaneval_matrix.py" \
  --root "$root" --labels "${labels[@]}" --output "$root/comparison.json"
