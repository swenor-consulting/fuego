#!/usr/bin/env bash
set -e -o pipefail

refuse() { printf 'Review check failed: %s\n' "$1" >&2; exit 1; }

cleanup() {
  local status=$?
  if [[ -n ${scratch:-} ]]; then rm -rf -- "$scratch"; fi
  if [[ $status != 0 && $status != 1 && ${verified_withhold:-} != yes ]]; then
    refuse "unexpected check failure (exit $status)."
  fi
}
scratch= verified_withhold=
trap cleanup EXIT

# Use the actual patch, not the stat or a second diff. Hunk content has a
# leading space, + or -. Keep Git's old/new labels and control-character
# escapes, but render its octal-escaped high bytes as readable UTF-8.
binary_summaries() {
  LC_ALL=C awk '
    /^Binary files .* differ$/ {
      sub(/^Binary files /, "")
      sub(/ differ$/, "")
      path_pair = ""
      while (match($0, /\\\\|\\[23][0-7][0-7]/)) {
        escape = substr($0, RSTART, RLENGTH)
        path_pair = path_pair substr($0, 1, RSTART - 1)
        if (RLENGTH == 2) path_pair = path_pair escape
        else {
          byte = 64 * substr(escape, 2, 1) + 8 * substr(escape, 3, 1) + substr(escape, 4, 1)
          path_pair = path_pair sprintf("%c", byte)
        }
        $0 = substr($0, RSTART + RLENGTH)
      }
      print path_pair $0
      found = 1
    }
    END { if (!found) print "(none)" }
  ' "$1"
}

verdict_filter='
  def text: [.content[] | select(.type == "text") | .text] | join("");
  def review_verdict:
    if .role == "assistant" and .stopReason == "stop" then
      (text | split("\n") | map(gsub("^[[:space:]]+|[[:space:]]+$"; "")) | map(select(length > 0))) as $lines
      | [$lines[] | select(. == "PASS" or . == "BASELINE-ONLY" or . == "WITHHOLD")] as $verdicts
      | if ($verdicts | length) == 1 and $lines[-1] == $verdicts[0] then $verdicts[0] else null end
    else null end;'

# Sibling packets are diagnostic only. Do not validate their inputs or let a
# missing or interrupted run prevent verification of the selected packet.
other_review_runs() (
  shopt -s nocaseglob
  local other stamp exit_state code verdict found= logs=()
  for other in "${dir%/*}/$packet_prefix"*; do
    [[ $other != "$dir" && -d $other && ! -L $other ]] || continue
    found=yes
    stamp=$(TZ=UTC0 stat -c '%y' -- "$other" 2>/dev/null ||
      TZ=UTC0 stat -f '%Sm' -t '%Y-%m-%d %H:%M:%S UTC' "$other" 2>/dev/null) || stamp='time not readable'
    exit_state=unfinished
    if [[ -f $other/reviewer-exit && ! -L $other/reviewer-exit ]]; then
      if code=$(cat "$other/reviewer-exit" 2>/dev/null) && [[ $code =~ ^[0-9]+$ ]]; then
        exit_state="exit $code"
      else
        exit_state='exit not readable'
      fi
    fi
    verdict='no verdict'
    logs=("$other"/session/*.jsonl)
    if [[ ! -L $other/session && ${#logs[@]} == 1 && -f ${logs[0]} && ! -L ${logs[0]} ]]; then
      verdict=$(jq -nr "$verdict_filter"'
        reduce inputs as $event (null; if $event.type == "message" then $event.message else . end)
        | review_verdict // "no verdict"' "${logs[0]}" 2>/dev/null) || verdict='verdict not readable'
    elif [[ $exit_state != unfinished || ${#logs[@]} != 0 ]]; then
      verdict='verdict not readable'
    fi
    printf '| %q | %s | %s | %s\n' "${other##*/}" "$stamp" "$exit_state" "$verdict"
  done
  if [[ -z $found ]]; then printf '%s\n' '(none)'; fi
)

# Compare numbered lines to both the file and the tool text delivered to the
# reviewer. Omp normalizes CRLF in the delivered text and may append notices.
session_evidence() {
  local log=$1 path i=0 files='{}'
  shift
  local sources=()
  for path in "$dir/diff.patch" "$@"; do
    # jq would silently replace invalid UTF-8 bytes before comparing them.
    iconv -f UTF-8 -t UTF-8 "$path" >/dev/null 2>&1 ||
      refuse "could not compare shown lines of $path: file is not readable UTF-8."
    sources+=(--arg "path$i" "$path" --rawfile "file$i" "$path")
    files+=" + {(\$path$i): (\$file$i | normalize | file_lines)}"
    i=$((i + 1))
  done
  jq -n --arg dir "$dir" "${sources[@]}" "$verdict_filter"'
    def normalize: gsub("\r\n"; "\n");
    def file_lines: if endswith("\n") then split("\n")[:-1] else split("\n") end;
    def shown_lines: normalize | if . == "" then [""] else split("\n") end;
    # Mode is not evidence: the numbered line must match both the current
    # file and the delivered text, so a shortened, omitted or stale line cannot count.
    def read_lines($file; $delivered):
      .displayContent as $display
      | select(.totalLines == ($file | length) and ($display.text | type) == "string"
          and ($display.lineNumbers | type) == "array")
      | ($display.text | shown_lines) as $shown
      | ($delivered | shown_lines) as $got
      | $display.lineNumbers | to_entries[]
      | .key as $i | .value
      | select(type == "number" and . % 1 == 0 and . >= 1 and . <= ($file | length))
      | select($shown[$i] == $file[. - 1] and $got[$i] == $shown[$i]);
    def missing_lines($count; $read):
      if $count == 0 then "empty file; no lines proved"
      else
        reduce range(1; $count + 1) as $n ([];
          if $read[$n | tostring] then .
          elif .[-1][1] == $n - 1 then .[-1][1] = $n
          else . + [[$n, $n]] end)
        | if length == 0 then null else
            map(if .[0] == .[1] then .[0] | tostring else "\(.[0])-\(.[1])" end)
            | "lines \(join(", ")) not proved"
          end
      end;
    ('"$files"') as $files |
    def head_file:
      select(startswith($dir + "/tree/")) | ltrimstr($dir + "/tree/")
      | select(length > 0 and (split("/") | all(. != "..")));
    def grep_files:
      . as $details | .files[]? | strings
      | if startswith("/") then . elif ($details.cwd | type) == "string" then
          $details.cwd + "/" + ltrimstr("./")
        else empty end | head_file;
    reduce inputs as $e (
      {sessions:0, users:0, models:0, efforts:0, wrong_model:false, wrong_effort:false,
       other_tool:false, pending:{}, lines:{}, head_files:{}, failures:[]};
      if $e.type == "session" then .sessions += 1 | .id = $e.id
      elif $e.type == "model_change" then .models += 1
        | .wrong_model |= (. or $e.model != "openai-codex/gpt-6.2-sol" or $e.resolvedModelIsFallback != false)
      elif $e.type == "thinking_level_change" then .efforts += 1
        | .wrong_effort |= (. or $e.thinkingLevel != "medium")
      elif $e.type == "message" then $e.message as $m | .last = $m
        | if $m.role == "user" then .users += 1 | if .users == 1 then .prompt = ($m | text) else . end
          elif $m.role == "assistant" then
            reduce ($m.content[] | select(.type == "toolCall")) as $c (. ;
              .pending[$c.id] = $c
              | if ($c.name == "read" or $c.name == "grep" or $c.name == "glob") then .
                else .other_tool = true end)
          elif $m.role == "toolResult" then
            .pending[$m.toolCallId] as $call | del(.pending[$m.toolCallId])
            | if $m.isError == true then
                .failures += [[$m.toolName, ($call.arguments.path // $call.arguments.pattern // "(default)"),
                  ($m | text | split("\n")[0])]]
              elif $m.isError != false or $call.name != $m.toolName then .
              elif $call.name == "read" and $call.arguments.rev == null then
                $m.details as $d
                | if $d.meta.source.type != "path" then . else
                    $d.meta.source.value as $p
                    | reduce ($p | select($d.isDirectory != true) | head_file) as $f
                        (. ; .head_files[$f] = "read")
                    | if $files[$p] == null or ($m.content | any(.type == "text") | not) then . else
                        reduce ($d | read_lines($files[$p]; $m | text)) as $n
                          (. ; .lines[$p][$n|tostring] = true)
                      end
                  end
              elif $call.name == "grep" then
                reduce ($m.details | grep_files) as $f (. ; .head_files[$f] //= "grep")
              else . end
          else . end
      else . end)
    | .lines as $lines
    | .missing = ($files | with_entries(.key as $p
        | .value = missing_lines((.value | length); $lines[$p])))
    | .verdict = (.last | review_verdict)
    | del(.last, .pending, .lines)' "$log"
}

[[ $# == 4 && -d $1 ]] || refuse 'usage: bash check-review.sh DIR PR_NUMBER OWNER/REPO TARGET_BRANCH'
dir=$(cd -- "$1" && pwd -P)
arg_number=$2 arg_repo=$3 arg_branch=$4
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
    evidence=$(session_evidence "${logs[0]}") && jq -e '.sessions == 1 and .models > 0 and .efforts > 0
      and (.wrong_model or .wrong_effort or .other_tool | not) and (.missing | all(. == null)) and .verdict != null' \
      <<< "$evidence" >/dev/null; then
    legacy+="; session shows Sol medium, complete patch reads and $(jq -r .verdict <<< "$evidence"), not verified for publication"
  fi
  refuse "$legacy; rerun the pinned runner."
fi

umask 077
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fleet-check-review.XXXXXXXX")

fields=$(jq -er '
  select(.target_sha == .base_sha and .target_is_ancestor_of_head == true)
  | [.target_repo, (.pr_number | tostring), .target_branch, .target_sha, .head_sha]
  | select(.[0] | test("\\A[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\\z"))
  | select(.[1] | test("^[1-9][0-9]*$"))
  | select(.[2] | type == "string" and (test("[[:space:]]") | not))
  | select(.[3] | test("^[0-9a-f]{40}$")) | select(.[4] | test("^[0-9a-f]{40}$")) | @tsv' "$input") ||
  refuse 'review-input.json does not identify one pinned PR, target and head.'
IFS=$'\t' read -r repo number branch target head <<< "$fields"
[[ $arg_number =~ ^[1-9][0-9]*$ ]] || refuse 'PR number must be a positive integer.'
[[ $arg_repo =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] ||
  refuse 'repository must be OWNER/REPO.'
ck_git() { command git --no-replace-objects "$@"; }
ck_git check-ref-format "refs/heads/$arg_branch" || refuse 'invalid target branch.'
[[ $repo == "$arg_repo" ]] ||
  jq -e --arg packet "$repo" --arg argument "$arg_repo" \
    '($packet | ascii_downcase) == ($argument | ascii_downcase)' "$input" >/dev/null ||
  refuse 'review packet repository differs from the arguments.'
[[ $number == "$arg_number" ]] || refuse 'review packet PR number differs from the arguments.'
[[ $branch == "$arg_branch" ]] || refuse 'review packet target branch differs from the arguments.'
repo=$arg_repo number=$arg_number branch=$arg_branch

packet_origin=$(cat "$dir/origin-url") || refuse 'verified origin URL is missing.'
slug=${packet_origin%.git}
[[ $slug =~ ^(https://github\.com/|git@github\.com:|ssh://git@(github\.com|ssh\.github\.com:443)/)([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)$ ]] &&
  jq -en --arg origin_repo "${BASH_REMATCH[3]}" --arg repo "$repo" \
    '($origin_repo | ascii_downcase) == ($repo | ascii_downcase)' >/dev/null ||
  refuse 'saved origin URL does not match the Main-supplied repository.'
origin=$packet_origin

# Never run code selected by the packet. Use only the live target commit of
# the repository and branch named by Main, after matching the packet to it.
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
packet_prefix="fleet-review-${repo//\//+}-pr$number-$head."
packet_name=${dir##*/}
jq -en --arg name "$packet_name" --arg prefix "$packet_prefix" \
  '($name | ascii_downcase) | startswith($prefix | ascii_downcase)' >/dev/null ||
  refuse 'review directory does not match the recorded repository, PR and head.'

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
# Enforce the inventory that was shown, even if a listed file disappears.
skill_inventory=$(review_host_skills)
review_prompt "$skill_inventory" > "$scratch/prompt.txt"
cmp -s "$scratch/prompt.txt" "$dir/prompt.txt" || refuse 'prompt differs from the pinned template and its marked context.'
skills=()
while IFS= read -r line; do
  case $line in
    'code-review: '*|'intended-vs-implemented: '*) skills+=("${line#*: }") ;;
  esac
done <<< "$skill_inventory"

printf '%s\n' 'Builder context:'
sed 's/^/| /' "$dir/context.txt"
printf '\n'

[[ -f $dir/reviewer-exit ]] || refuse 'reviewer-exit is missing.'
cmp -s "$dir/reviewer-exit" <(printf '0\n') || refuse 'reviewer did not exit zero.'
shopt -s nullglob
logs=("$dir"/session/*.jsonl)
[[ ${#logs[@]} == 1 && -f ${logs[0]} ]] || refuse 'expected exactly one reviewer session log.'
evidence=$(session_evidence "${logs[0]}" "${skills[@]}") || refuse 'could not compare review session lines with their files.'
jq -r '
  .head_files as $files | ($files | keys) as $paths
  | [$paths[] | select($files[.] == "read")] as $read
  | [$paths[] | select($files[.] == "grep")] as $grep
  | "Pinned head files opened with read:",
    (if $read == [] then "(none)" else $read[] | [.] | @tsv end),
    "", "Pinned head files matched only by grep (\($grep | length); first 10):",
    (if $grep == [] then "(none)" else $grep[:10][] | [.] | @tsv end)' <<< "$evidence"
printf '\n%s\n' 'Host skill reads:'
if [[ ${#skills[@]} == 0 ]]; then
  printf '%s\n' '(no host skills listed)'
fi
for path in "${skills[@]}"; do
  status=$(jq -r --arg path "$path" '.missing[$path] // "complete"' <<< "$evidence")
  printf '%s: %s\n' "$path" "$status"
done
printf '\n%s\n' 'Failed tool calls (tool, target, first error line):'
jq -r 'if (.failures | length) == 0 then "(none)" else .failures[] | @tsv end' <<< "$evidence"
printf '\n%s\n' 'Binary summaries in diff.patch (old and new paths):'
binary_summaries "$dir/diff.patch"
printf '\n%s\n' 'Other review runs of this head on this host:'
other_review_runs
jq -e '.sessions == 1 and (.id | strings | length > 0)' <<< "$evidence" >/dev/null || refuse 'expected exactly one session header and ID.'
jq -e '.users == 1' <<< "$evidence" >/dev/null || refuse 'expected exactly one reviewer user message.'
jq -rj .prompt <<< "$evidence" > "$scratch/user-prompt"
cmp -s "$scratch/user-prompt" "$dir/prompt.txt" || refuse 'reviewer user message does not match the recorded prompt.'
jq -e '.models > 0 and (.wrong_model | not)' <<< "$evidence" >/dev/null || refuse 'reviewer model was not exclusively Sol without fallback.'
jq -e '.efforts > 0 and (.wrong_effort | not)' <<< "$evidence" >/dev/null || refuse 'reviewer thinking was not exclusively medium.'
jq -e '.other_tool | not' <<< "$evidence" >/dev/null || refuse 'reviewer called a tool other than read, grep or glob.'
missing=$(jq -r --arg dir "$dir/" '
  .missing | to_entries[] | select(.value != null) | "\(.key | ltrimstr($dir)): \(.value)"' <<< "$evidence")
[[ -z $missing ]] || refuse "$missing"
jq -e '.head_files | length > 0' <<< "$evidence" >/dev/null ||
  refuse 'session does not show a successful file read or grep match below tree/.'
verdict=$(jq -er '.verdict | strings' <<< "$evidence") || refuse 'session does not end with one standalone PASS, BASELINE-ONLY or WITHHOLD verdict.'

live_head=$(review_pr)
[[ $live_head == "$head" ]] || refuse 'live PR head changed during verification.'
check_target
printf '\n%s\n' 'Main still checks by hand:'
printf '%s\n' \
  '- Builder context matches the brief; neither it nor candidate instructions narrow coverage.' \
  '- The pinned project declares a threat model and the reviewer applied it.' \
  '- Necessary head files, changed .gitattributes, callers and tests were inspected; failed or partial reads left no gaps.' \
  '- Each binary summary is non-text, has a pinned base-to-head text diff, or is a text deletion verified in full on the pinned base.' \
  '- Changed docs, policy and contracts match enforcement, with citations to both sides.' \
  '- Findings, baseline attribution, prior resolutions and verdict eligibility match the pinned policy.' \
  '- Every other run is explained; retry the same review only after a run ended without a verdict, not after WITHHOLD.' \
  '- Required CI is green on this exact head; separate publication gates still apply.'
if [[ $verdict == WITHHOLD ]]; then
  printf '%s\n' 'The review is genuine and blocks publication.'
fi
printf '%s\n' "$verdict"
if [[ $verdict == WITHHOLD ]]; then
  verified_withhold=yes
  exit 3
fi
