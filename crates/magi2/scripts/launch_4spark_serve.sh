#!/usr/bin/env bash
# Launch workers and then the coordinator on an operator-configured Spark ring.
# This does not stop or replace a running daemon.
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: bash $0 <launch-config.sh>" >&2
  exit 2
fi

# This file is operator-owned Bash, like the launcher itself.
if ! source "$1" >/dev/null 2>&1; then
  printf 'Could not load the private launcher config.\n' >&2
  exit 2
fi
: "${MAGI2_BIN:?set MAGI2_BIN}" "${PACK_DIR:?set PACK_DIR}" "${LOG_DIR:?set LOG_DIR}"
: "${RING_FILE:?set RING_FILE}" "${MAX_ROWS:?set MAX_ROWS}"
: "${LAUNCH_DIAGNOSTICS_FILE:?set LAUNCH_DIAGNOSTICS_FILE}"
cuda_wait=${FUEGO_MAGI2_CUDA_WAIT-auto}
case "$cuda_wait" in
  auto|blocking) ;;
  *) printf 'FUEGO_MAGI2_CUDA_WAIT must be auto or blocking.\n' >&2; exit 2 ;;
esac
# Same all-mode cap as the daemon: one tile below Sol's limit keeps routed
# hidden element counts below INT_MAX.
if [[ ! $MAX_ROWS =~ ^[0-9]{1,6}$ ]] || (( 10#$MAX_ROWS < 4 || 10#$MAX_ROWS > 131008 || 10#$MAX_ROWS % 4 != 0 )); then
  printf 'MAX_ROWS must be in 4..=131008 and divisible by 4.\n' >&2
  exit 2
fi

for rank in 0 1 2 3; do
  : "${HOSTS[rank]:?set HOSTS for all ranks}" "${BINDS[rank]:?set BINDS for all ranks}"
  if (( rank != 0 )); then
    : "${WORKERS[rank-1]:?set WORKERS for ranks 1 to 3}"
  fi
done

# Open a fresh owner-only inode, then publish it without replacing or
# following any destination (including a symlink to a directory).
diagnostics_dir=.
if [[ $LAUNCH_DIAGNOSTICS_FILE == */* ]]; then
  diagnostics_dir=${LAUNCH_DIAGNOSTICS_FILE%/*}
fi
if ! {
  diagnostics_tmp=$(umask 077; mktemp -- "$diagnostics_dir/.magi2-launch.XXXXXXXX") &&
    exec {diagnostics_fd}>>"$diagnostics_tmp" &&
    ln -T -- "$diagnostics_tmp" "$LAUNCH_DIAGNOSTICS_FILE"
} 2>/dev/null; then
  if [[ -n $diagnostics_tmp ]]; then
    rm -f -- "$diagnostics_tmp" 2>/dev/null
  fi
  printf 'Could not create the private launcher diagnostics file; use a new path in an existing private directory.\n' >&2
  exit 2
fi
rm -- "$diagnostics_tmp" 2>/dev/null

if [[ ( ${ATTN_MODE:-exact} == fp8 || ${ATTN_MODE:-exact} == sol ) && -z ${PROJECTION_MODE:-} ]]; then
  printf 'ATTN_MODE=%s uses exact projections by default; set PROJECTION_MODE=fp8 to restore FP8 projections.\n' "$ATTN_MODE" >&2
fi

pids=()
for rank in 1 2 3 0; do
  stem="${PACK_DIR}/magi2_rank${rank}_of_4"
  args=("$MAGI2_BIN" serve "$stem.fpack" "$stem.manifest.json" "$rank" 4 "$MAX_ROWS" "${BINDS[rank]}")
  if (( rank == 0 )); then
    args+=("${WORKERS[@]}")
  fi
  args+=(--attn "${ATTN_MODE:-exact}" --projections "${PROJECTION_MODE:-exact}" --experts "${EXPERT_MODE:-exact}")
  printf 'Rank %s launch:\n' "$rank" >&"$diagnostics_fd"
  # Keep the entire SSH response private while extracting the expected PID.
  if ! {
    pids[rank]=$({
      printf 'set -e\numask 077\n'
      printf 'test -x %q && test -r %q && test -r %q && test -r %q || { echo "Missing rank inputs or executable" >&2; exit 1; }\n' \
        "$MAGI2_BIN" "$RING_FILE" "$stem.fpack" "$stem.manifest.json"
      printf 'mkdir -p -- %q\n' "$LOG_DIR"
      printf 'log=$(mktemp -- %q)\n' "${LOG_DIR}/rank${rank}.XXXXXXXX"
      printf 'export FUEGO_MAGI2_RING=%q\n' "$RING_FILE"
      printf 'export FUEGO_MAGI2_CUDA_WAIT=%q\n' "$cuda_wait"
      printf 'nohup'
      printf ' %q' "${args[@]}"
      printf ' </dev/null >"$log" 2>&1 &\nprintf "%%s\\n" "$!"\n'
    } | ssh -o ConnectTimeout=5 -- "${HOSTS[rank]}" bash -s |
      tee -a -- "/dev/fd/$diagnostics_fd")
  } 2>&"$diagnostics_fd"; then
    printf 'Rank %s launch failed; inspect the private launcher diagnostics.\n' "$rank" >&2
    exit 1
  fi
  if [[ ! ${pids[rank]} =~ ^[0-9]+$ ]]; then
    printf 'Rank %s launch did not return a valid process ID; inspect the private launcher diagnostics.\n' "$rank" >&2
    exit 1
  fi
done

sleep 3
status=0
for rank in 0 1 2 3; do
  printf 'Rank %s liveness check:\n' "$rank" >&"$diagnostics_fd"
  if {
    {
      printf 'state=$(ps -o stat= -p %s) || exit 1\n' "${pids[rank]}"
      printf 'case "$state" in ""|*Z*|*X*) exit 1;; esac\n'
    } | ssh -o ConnectTimeout=5 -- "${HOSTS[rank]}" bash -s
  } >&"$diagnostics_fd" 2>&1; then
    printf 'Rank %s is alive; inspect its newest rank log for readiness.\n' "$rank"
  else
    printf 'Rank %s liveness check failed; inspect the private launcher diagnostics and its newest rank log.\n' "$rank" >&2
    status=1
  fi
done
exit "$status"
