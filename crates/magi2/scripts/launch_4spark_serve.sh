#!/usr/bin/env bash
# Launch workers and then the coordinator on an operator-configured Spark ring.
# This does not stop or replace a running daemon.
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: bash $0 <launch-config.sh>" >&2
  exit 2
fi

# This file is operator-owned Bash, like the launcher itself.
source "$1"
: "${MAGI2_BIN:?set MAGI2_BIN}" "${PACK_DIR:?set PACK_DIR}" "${LOG_DIR:?set LOG_DIR}"
: "${RING_FILE:?set RING_FILE}" "${MAX_ROWS:?set MAX_ROWS}"

for rank in 0 1 2 3; do
  : "${HOSTS[rank]:?set HOSTS for all ranks}" "${BINDS[rank]:?set BINDS for all ranks}"
  if (( rank != 0 )); then
    : "${WORKERS[rank-1]:?set WORKERS for ranks 1 to 3}"
  fi
done

for rank in 1 2 3 0; do
  stem="${PACK_DIR}/magi2_rank${rank}_of_4"
  args=("$MAGI2_BIN" serve "$stem.fpack" "$stem.manifest.json" "$rank" 4 "$MAX_ROWS" "${BINDS[rank]}")
  if (( rank == 0 )); then
    args+=("${WORKERS[@]}")
  fi
  args+=(--attn "${ATTN_MODE:-exact}" --experts "${EXPERT_MODE:-exact}")
  {
    printf 'set -e\numask 077\n'
    printf 'test -x %q && test -r %q && test -r %q && test -r %q || { echo "Missing rank inputs or executable" >&2; exit 1; }\n' \
      "$MAGI2_BIN" "$RING_FILE" "$stem.fpack" "$stem.manifest.json"
    printf 'mkdir -p -- %q\n' "$LOG_DIR"
    printf 'log=$(mktemp -- %q)\n' "${LOG_DIR}/rank${rank}.XXXXXXXX"
    printf 'export FUEGO_MAGI2_RING=%q\n' "$RING_FILE"
    printf 'nohup'
    printf ' %q' "${args[@]}"
    printf ' </dev/null >"$log" 2>&1 &\n'
  } | ssh -o ConnectTimeout=5 -- "${HOSTS[rank]}" bash -s
  printf 'Submitted rank %s; inspect its newest rank log for readiness.\n' "$rank"
done
