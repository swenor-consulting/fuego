#!/usr/bin/env bash
# Print the attribute source for a pinned target and BOM-free candidate.
set -e -o pipefail

review_git() { command git --no-replace-objects "$@"; }
root=$(review_git rev-parse --show-toplevel)
cd -- "$root"
target=$1
head=$2
attrs=':(top,glob)**/.gitattributes'

bom_paths() {
  { LC_ALL=C review_git --no-literal-pathspecs grep --basic-regexp --no-color --no-column -a -n -z -m1 -e $'^\xef\xbb\xbf' "$1" -- "$attrs" ||
    [ "$?" -eq 1 ]; } |
    while IFS= read -r -d '' path && IFS= read -r -d '' line && IFS= read -r _; do
      if [ "$line" = 1 ]; then
        printf '%s\0' "${path#*:}"
      fi
    done
}

bom_paths "$head" | (
  if IFS= read -r -d '' path; then
    printf 'Review refused: remove the UTF-8 BOM from candidate attributes %q.\n' "$path" >&2
    exit 1
  fi
)

# Preserve the target's full tree. Change only the attribute source, never the
# diff endpoints, the real index or any checked-out file.
bom_paths "$target" | (
  export GIT_INDEX_FILE=$3
  normalized=
  while IFS= read -r -d '' path; do
    if [ -z "$normalized" ]; then
      review_git read-tree "$target"
      normalized=1
    fi
    printf 'Review warning: stripping the UTF-8 BOM from target attributes %q for diffing.\n' "$path" >&2
    entry=$(review_git --literal-pathspecs ls-tree "$target" -- "$path")
    blob=$(review_git cat-file blob "$target:$path" | tail -c +4 | review_git hash-object --stdin -w)
    review_git update-index --cacheinfo "${entry%% *},$blob,$path"
  done
  if [ -z "$normalized" ]; then
    printf '%s\n' "$target"
  else
    review_git write-tree
  fi
)
