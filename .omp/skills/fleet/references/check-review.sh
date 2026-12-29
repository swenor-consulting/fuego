#!/usr/bin/env bash
set -e -o pipefail

refuse() { printf 'Review check failed: %s\n' "$1" >&2; exit 1; }

# Count and match actual successful reads, not claims in the final answer.
session_evidence() {
  jq -n --arg patch "$dir/diff.patch" --arg policy "$dir/target-policy.md" \
    --argjson patch_lines "$(awk 'END {print NR}' "$dir/diff.patch")" \
    --argjson policy_lines "$(awk 'END {print NR}' "$dir/target-policy.md")" --argjson legacy "${2:-false}" '
    def read_lines($path; $count):
      select(.isError == false and .toolName == "read") | .details
      | select(.meta.source == {type:"path",value:$path} and .totalLines == $count
        and (.meta.truncation.partialLine | not) and (.raw == true or ($legacy and $path == $patch)))
      | .displayContent.lineNumbers[]? | select(type == "number" and . % 1 == 0 and . >= 1 and . <= $count);
    def text: [.content[] | select(.type == "text") | .text] | join("");
    reduce inputs as $e (
      {sessions:0, users:0, models:0, efforts:0, wrong_model:false, wrong_effort:false,
       other_tool:false, pending:{}, patch:{}, policy:{}};
      if $e.type == "session" then .sessions += 1 | .id = $e.id
      elif $e.type == "model_change" then .models += 1
        | .wrong_model |= (. or $e.model != "openai-codex/gpt-6.2-sol" or $e.resolvedModelIsFallback != false)
      elif $e.type == "thinking_level_change" then .efforts += 1
        | .wrong_effort |= (. or $e.thinkingLevel != "medium")
      elif $e.type == "message" then $e.message as $m | .last = $m
        | if $m.role == "user" then .users += 1 | if .users == 1 then .prompt = ($m | text) else . end
          elif $m.role == "assistant" then
            reduce ($m.content[] | select(.type == "toolCall")) as $c (. ;
              if $c.name == "read" then
                if $c.arguments.rev == null then .pending[$c.id] = true else . end
              elif $c.name == "grep" or $c.name == "glob" then .
              else .other_tool = true end)
          elif $m.role == "toolResult" and .pending[$m.toolCallId] then
            del(.pending[$m.toolCallId])
            | reduce ($m | read_lines($patch; $patch_lines)) as $n (. ; .patch[$n|tostring] = true)
            | reduce ($m | read_lines($policy; $policy_lines)) as $n (. ; .policy[$n|tostring] = true)
          else . end
      else . end)
    | .patch_complete = ($patch_lines > 0 and (.patch | length) == $patch_lines)
    | .policy_complete = ($policy_lines > 0 and (.policy | length) == $policy_lines)
    | .verdict = (if .last.role == "assistant" and .last.stopReason == "stop" then
        (.last | text | split("\n") | map(gsub("^[[:space:]]+|[[:space:]]+$"; "")) | map(select(length > 0))) as $lines
        | [$lines[] | select(. == "PASS" or . == "BASELINE-ONLY" or . == "WITHHOLD")] as $verdicts
        | if ($verdicts | length) == 1 and $lines[-1] == $verdicts[0] then $verdicts[0] else null end
      else null end)
    | del(.last, .pending, .patch, .policy)' "$1"
}

[[ $# == 1 && -d $1 ]] || refuse 'usage: bash check-review.sh DIR (from the intended repository).'
dir=$(cd -- "$1" && pwd -P)
input=$dir/review-input.json
[[ -f $input ]] || refuse 'review-input.json is missing.'

if jq -e 'type == "object" and (has("sha256") | not)' "$input" >/dev/null; then
  # Old recipes recorded the PR coordinates but not the prompt or script.
  # Report observable evidence without turning an old folder into a new receipt.
  legacy='legacy packet has no pinned script/prompt or SHA-256 manifest'
  [[ -f $dir/reviewer-exit ]] || legacy+='; reviewer-exit file is missing'
  shopt -s nullglob
  logs=("$dir"/session/*.jsonl)
  if [[ ${#logs[@]} == 1 && -f $dir/diff.patch && -f $dir/target-policy.md ]] &&
    evidence=$(session_evidence "${logs[0]}" true) && jq -e '.sessions == 1 and .models > 0 and .efforts > 0
      and (.wrong_model or .wrong_effort or .other_tool | not) and .patch_complete and .policy_complete and .verdict != null' \
      <<< "$evidence" >/dev/null; then
    legacy+="; session shows Sol medium, complete patch/policy reads and $(jq -r .verdict <<< "$evidence"), not verified for publication"
  fi
  refuse "$legacy; rerun the pinned runner."
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fleet-check-review.XXXXXXXX")
trap 'rm -rf -- "$scratch"; if [[ -f $dir/context.txt ]]; then cat "$dir/context.txt"; fi' EXIT

fields=$(jq -er '
  select(.target_sha == .base_sha and .target_is_ancestor_of_head == true)
  | [.target_repo, (.pr_number | tostring), .target_branch, .target_sha, .head_sha]
  | select(.[0] | test("\\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\\z"))
  | select(.[1] | test("^[1-9][0-9]*$"))
  | select(.[2] | type == "string" and (test("[[:space:]]") | not))
  | select(.[3] | test("^[0-9a-f]{40}$")) | select(.[4] | test("^[0-9a-f]{40}$")) | @tsv' "$input") ||
  refuse 'review-input.json does not identify one pinned PR, target and head.'
IFS=$'\t' read -r repo number branch target head <<< "$fields"

# Bootstrap trust without sourcing a script selected by the packet. Only use
# the recorded commit after independently matching it to the live target.
ck_git() { command git --no-replace-objects "$@"; }
ck_git check-ref-format "refs/heads/$branch" || refuse 'invalid target branch.'
origin=$(cat "$dir/origin-url") || refuse 'verified origin URL is missing.'
slug=${origin%.git}
[[ $slug =~ ^(https://github\.com/|git@github\.com:|ssh://git@(github\.com|ssh\.github\.com:443)/)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)$ ]] &&
  jq -en --arg origin "${BASH_REMATCH[3]}" --arg repo "$repo" \
    '($origin | ascii_downcase) == ($repo | ascii_downcase)' >/dev/null || refuse 'saved origin URL is not the recorded GitHub.com repository.'

check_target() {
  local resolved live
  resolved=$(ck_git ls-remote --get-url "$origin") && [[ $resolved == "$origin" ]] ||
    refuse 'Git rewrites the verified review URL.'
  live=$(ck_git ls-remote --exit-code --refs "$origin" "refs/heads/$branch") || refuse 'could not look up the live target tip.'
  [[ $live == "$target"$'\t'"refs/heads/$branch" ]] || refuse 'live target tip moved.'
}
check_target
ck_git merge-base --is-ancestor "$target" "$head" || refuse 'pinned target is not an ancestor of the pinned head, or the commits are missing locally.'
refs=.omp/skills/fleet/references
ck_git cat-file blob "$target:$refs/check-review.sh" > "$scratch/check-review.sh" && cmp -s -- "$0" "$scratch/check-review.sh" ||
  refuse 'the checker is not the exact check-review.sh blob of the pinned target.'
ck_git cat-file blob "$target:$refs/run-review.sh" > "$scratch/run-review.sh" || refuse 'pinned runner is missing.'
# shellcheck source=run-review.sh
source "$scratch/run-review.sh"

live_head=$(review_pr)
[[ $live_head == "$head" ]] || refuse 'live PR head changed.'
[[ ${dir##*/} == "fleet-review-${repo//\//+}-pr$number-$head."* ]] || refuse 'review directory does not match the recorded repository, PR and head.'

for file in run-review.sh prompt.txt context.txt diff.patch target-policy.md review.yml; do
  [[ -f $dir/$file ]] || refuse "$file is missing."
  digest=$(review_hash < "$dir/$file")
  jq -e --arg file "$file" --arg digest "$digest" '.sha256[$file] == $digest' "$input" >/dev/null ||
    refuse "$file does not match its recorded SHA-256."
done
cmp -s "$dir/run-review.sh" "$scratch/run-review.sh" || refuse 'run-review.sh differs from the pinned runner.'
review_regular_blob "$review_overlay" > "$scratch/review.yml" && cmp -s "$scratch/review.yml" "$dir/review.yml" ||
  refuse 'review.yml differs from the pinned overlay.'
review_policy > "$scratch/target-policy.md"
cmp -s "$scratch/target-policy.md" "$dir/target-policy.md" || refuse 'target-policy.md differs from the pinned policy bundle.'
review_diff "$scratch" > "$scratch/diff.patch"
cmp -s "$scratch/diff.patch" "$dir/diff.patch" || refuse 'diff.patch differs from the pinned target-to-head patch.'
review_context
review_prompt > "$scratch/prompt.txt"
cmp -s "$scratch/prompt.txt" "$dir/prompt.txt" || refuse 'prompt differs from the pinned template and its marked context.'

[[ -f $dir/reviewer-exit ]] || refuse 'reviewer-exit is missing.'
cmp -s "$dir/reviewer-exit" <(printf '0\n') || refuse 'reviewer did not exit zero.'
shopt -s nullglob
logs=("$dir"/session/*.jsonl)
[[ ${#logs[@]} == 1 && -f ${logs[0]} ]] || refuse 'expected exactly one reviewer session log.'
evidence=$(session_evidence "${logs[0]}") || refuse 'reviewer session log is unreadable or malformed.'
jq -e '.sessions == 1 and (.id | strings | length > 0)' <<< "$evidence" >/dev/null || refuse 'expected exactly one session header and ID.'
jq -e '.users == 1' <<< "$evidence" >/dev/null || refuse 'expected exactly one reviewer user message.'
jq -rj .prompt <<< "$evidence" > "$scratch/user-prompt"
cmp -s "$scratch/user-prompt" "$dir/prompt.txt" || refuse 'reviewer user message does not match the recorded prompt.'
jq -e '.models > 0 and (.wrong_model | not)' <<< "$evidence" >/dev/null || refuse 'reviewer model was not exclusively Sol without fallback.'
jq -e '.efforts > 0 and (.wrong_effort | not)' <<< "$evidence" >/dev/null || refuse 'reviewer thinking was not exclusively medium.'
jq -e '.other_tool | not' <<< "$evidence" >/dev/null || refuse 'reviewer called a tool other than read, grep or glob.'
jq -e .patch_complete <<< "$evidence" >/dev/null || refuse 'session does not show complete successful reads of diff.patch.'
jq -e .policy_complete <<< "$evidence" >/dev/null || refuse 'session does not show complete successful raw reads of target-policy.md.'
verdict=$(jq -er '.verdict | strings' <<< "$evidence") || refuse 'session does not end with one standalone PASS, BASELINE-ONLY or WITHHOLD verdict.'

live_head=$(review_pr)
[[ $live_head == "$head" ]] || refuse 'live PR head changed during verification.'
check_target
printf '%s\n' "$verdict"
