#!/usr/bin/env bash
# Fuego Hardware, Cross-Model Regression & SparkModelBench CI Gate
# Runs on NVIDIA DGX Spark (GB10, sm_121a) and emits a copy-pasteable PR Proof block:
#   Gate 0: Automatic text-model diff scope; isolated crates use their own DGX Spark proof.
#   Gate 1: Registry/protocol validation + full workspace Rust unit tests (cargo test --workspace)
#   Gate 2: Live HTTP/SSE engine contract suite (bench/test_engine_contract.py)
#   Gate 3: Long solo parity, concurrent text measurements and quality, and decode speed
#           The speed part reads a file that scripts/spark_speed.py measured before this run (--speed-file)
#   Gate 4: Optional SparkModelBench Protocol 4 lanes (--sparkmodelbench)
#
# Exit status: 0 every required gate ran and passed; 1 INCOMPLETE, a required gate is missing or
# failed (the receipt lists it); 2 the run could not start (arguments, dirty tree, base ref, server).
# Scope and verdict rules live in scripts/ci_gate.py.
#
# Usage:
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile muse1 --speed-file /tmp/fuego_speed.json
#   ./scripts/ci_spark.sh --url http://127.0.0.1:18080 --profile deep4-switch --speed-file /tmp/fuego_speed.json \
#       --sparkmodelbench --smb-dir /path/to/approved/sparkmodelbench --smb-metadata /path/to/metadata.json
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
URL=""
PROFILE=""
SPEED_FILE=""
SPEED_OPTIONS=()
BASE_REF="origin/main"
MAX_DROP_PCT="2.0"
ALLOW_DIRTY=0
RUN_CARGO=1
RUN_REGRESSION=1
RUN_SMB=0
SMB_DIR="/tmp/sparkmodelbench"
SMB_OUT="/tmp/fuego_smb_ci_out"
SMB_LANES="decode prefill c4 quality needles fidelity"
SMB_EFFORT="low"
SMB_METADATA=""
PROOF_OUT="/tmp/fuego_spark_proof.json"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url) URL="$2"; shift 2 ;;
        --profile) PROFILE="$2"; shift 2 ;;
        --base) BASE_REF="$2"; shift 2 ;;
        --speed-file) SPEED_FILE="$2"; shift 2 ;;
        --identical-programs-verified) SPEED_OPTIONS=(--identical-programs-verified); shift ;;
        --max-drop-pct) MAX_DROP_PCT="$2"; shift 2 ;;
        --allow-dirty) ALLOW_DIRTY=1; shift ;;
        --skip-cargo) RUN_CARGO=0; shift ;;
        --skip-regression) RUN_REGRESSION=0; shift ;;
        --sparkmodelbench) RUN_SMB=1; shift ;;
        --smb-dir) SMB_DIR="$2"; shift 2 ;;
        --smb-out) SMB_OUT="$2"; shift 2 ;;
        --smb-lanes) SMB_LANES="$2"; shift 2 ;;
        --smb-effort) SMB_EFFORT="$2"; shift 2 ;;
        --smb-metadata) SMB_METADATA="$2"; shift 2 ;;
        --proof-out) PROOF_OUT="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT

smb_git() {
    GIT_ALLOW_PROTOCOL=file GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git --no-replace-objects "$@"
}

smb_clone() {
    local source="$1" dest="$2" commit="$3"
    if [[ "$(smb_git -C "$source" rev-parse --show-toplevel 2>/dev/null)" != "$source" ]] \
        || ! smb_git clone --quiet --no-checkout --no-local --no-recurse-submodules --template= -- "$source" "$dest" \
        || ! smb_git -C "$dest" -c core.hooksPath=/dev/null checkout --quiet --detach "$commit"; then
        echo "ERROR: can't stage SparkModelBench checkout $source at $commit; prepare the pinned checkout locally" >&2
        exit 2
    fi
}

if [[ "$RUN_SMB" -eq 1 ]]; then
    python3 -I - "$SMB_METADATA" <<'PY' || exit 2
import json
import sys
from pathlib import Path

required = ("hardware", "topology", "model", "model_revision", "quantisation",
            "kv_cache_dtype", "serving_engine", "context_limit", "competing_traffic")

def refuse(reason):
    sys.exit(f"ERROR: {reason}. Required JSON fields: {', '.join(required)}")

if not sys.argv[1]:
    refuse("--sparkmodelbench requires --smb-metadata FILE")
path = Path(sys.argv[1])
if not path.is_file():
    refuse("--smb-metadata must name an existing file")
try:
    metadata = json.loads(path.read_text(encoding="utf-8"))
except (OSError, ValueError):
    refuse("--smb-metadata must be readable, valid JSON")
if not isinstance(metadata, dict):
    refuse("--smb-metadata must contain a JSON object")
if missing := [key for key in required if key not in metadata]:
    refuse(f"--smb-metadata is missing: {', '.join(missing)}")
PY
    if [[ -z "$URL" ]]; then
        echo "ERROR: --sparkmodelbench requires --url http://<host>:<port>" >&2
        exit 2
    fi
    SMB_METADATA="$(realpath -e -- "$SMB_METADATA")" || exit 2
    if ! SMB_ROOT="$(realpath -e -- "$SMB_DIR")" \
        || [[ "$(smb_git -C "$SMB_ROOT" rev-parse --show-toplevel 2>/dev/null)" != "$SMB_ROOT" ]] \
        || ! SMB_COMMIT="$(smb_git -C "$SMB_ROOT" rev-parse --verify 'HEAD^{commit}')"; then
        echo "ERROR: --smb-dir must be an existing SparkModelBench checkout with run.py" >&2
        exit 2
    fi
    SMB_DIR="$SMB_ROOT"
    SMB_DEST="$(realpath -m -- "$SMB_OUT")" || exit 2
    if [[ -z "$SMB_OUT" || "$SMB_DIR/" == "${SMB_DEST%/}/"* || "$SMB_DEST/" == "$SMB_DIR/"* ||
          "$REPO/" == "${SMB_DEST%/}/"* ||
          "$SMB_METADATA" == "${SMB_DEST%/}/"* || "$SMB_METADATA" == "$SMB_DEST" ]]; then
        echo "ERROR: --smb-out must not overwrite either checkout or the metadata" >&2
        exit 2
    fi
    if [[ -e "$SMB_OUT" || -L "$SMB_OUT" ]]; then
        echo "ERROR: --smb-out must be a new path (does not exist)" >&2
        exit 2
    fi
    SMB_OUT="$SMB_DEST"
    SMB_WORK="$(realpath -e -- "$WORK")"
    if [[ "$SMB_WORK/" == "$SMB_DIR/"* || "$SMB_WORK/" == "$REPO/"* ]]; then
        echo "ERROR: TMPDIR must be outside both checkouts" >&2
        exit 2
    fi
    SMB_CLONE="$SMB_WORK/sparkmodelbench"
    smb_clone "$SMB_DIR" "$SMB_CLONE" "$SMB_COMMIT"
    if [[ ! -f "$SMB_CLONE/run.py" || -L "$SMB_CLONE/run.py" ]]; then
        echo "ERROR: committed SparkModelBench run.py is missing or not a regular file" >&2
        exit 2
    fi
    smb_git -C "$SMB_CLONE" ls-tree -rz HEAD > "$WORK/smb-tree" || exit 2
    while IFS= read -r -d '' entry; do
        [[ "$entry" == "160000 commit "* ]] || continue
        path="${entry#*$'\t'}"
        pin="${entry%%$'\t'*}"
        smb_clone "$SMB_DIR/$path" "$SMB_CLONE/$path" "${pin##* }"
    done < "$WORK/smb-tree"
    SMB_COMMIT="$(smb_git -C "$SMB_CLONE" rev-parse --verify HEAD)" || exit 2
    echo "SparkModelBench checkout: $SMB_COMMIT"
fi

if [[ "${#SPEED_OPTIONS[@]}" -ne 0 && ( "$RUN_REGRESSION" -eq 0 || -z "$URL" || -z "$SPEED_FILE" ) ]]; then
    echo "ERROR: --identical-programs-verified requires the live speed check (--url and --speed-file)" >&2
    exit 2
fi
if [[ -n "$SPEED_FILE" && ! -f "$SPEED_FILE" ]]; then
    echo "ERROR: --speed-file $SPEED_FILE not found; measure it with scripts/spark_speed.py" >&2
    exit 2
fi
SPEED_FILE="${SPEED_FILE:+$(realpath "$SPEED_FILE")}"

cd "$REPO"
NVCC="/usr/local/cuda/bin/nvcc" # the path crates/kernels/build.rs uses, often not in PATH
GIT_SHA="$(git rev-parse HEAD)"
GIT_DIRTY="$(git status --porcelain --untracked-files=normal | wc -l | tr -d ' ')"
ARCH="$(uname -m)"
GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo 'none')"
NVCC_VER="$("$NVCC" --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+' | head -n 1 || echo 'none')"
TIMESTAMP_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [[ "$GIT_DIRTY" -ne 0 && "$ALLOW_DIRTY" -eq 0 ]]; then
    echo "ERROR: $GIT_DIRTY uncommitted files; commit them, or pass --allow-dirty for an INCOMPLETE trial run" >&2
    exit 2
fi

GATES="$WORK/gates.tsv"
: > "$GATES"
# record GATE passed|failed DETAIL: a gate without a record counts as not run.
record() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$GATES"; }

echo "=== [CI Gate 0: Diff Scope & Required Cross-Model Proofs] ==="
if ! BASE_COMMIT="$(git --no-replace-objects rev-parse --verify --end-of-options "${BASE_REF}^{commit}")"; then
    echo "base ref '$BASE_REF' not found" >&2
    exit 2
fi
BASE_POLICY="$(git --no-replace-objects ls-tree --full-tree "$BASE_COMMIT" -- spark-tiers.toml)" || exit 2
SCOPE_GATE="scripts/ci_gate.py"
if [[ -n "$BASE_POLICY" ]]; then
    SCOPE_GATE="$WORK/ci_gate.py"
    if ! git --no-replace-objects show "${BASE_COMMIT}:scripts/ci_gate.py" > "$SCOPE_GATE"; then
        echo "cannot extract the trusted scope gate at $BASE_COMMIT" >&2
        exit 2
    fi
else
    SHALLOW="$(git --no-replace-objects rev-parse --is-shallow-repository)" || exit 2
    POLICY_HISTORY="$(git --no-replace-objects rev-list -1 --full-history "$BASE_COMMIT" -- spark-tiers.toml)" || exit 2
    if [[ "$SHALLOW" != false || -n "$POLICY_HISTORY" ]]; then
        echo "spark-tiers.toml missing on the trusted base after installation, or its history is incomplete" >&2
        exit 2
    fi
fi
SCOPE_JSON="$(python3 -I "$SCOPE_GATE" scope --base "$BASE_COMMIT")" || exit 2
if [[ -z "$BASE_POLICY" ]]; then
    # Output check only; maintainers independently check the fixed profiles, definitions and legacy requirements.
    if ! python3 -I -c 'import json, sys; sys.exit(json.load(sys.stdin)["required_profiles"] != ["muse1", "muse2", "deep4-switch"])' <<< "$SCOPE_JSON"; then
        echo "first installation requires exactly muse1, muse2, deep4-switch" >&2
        exit 2
    fi
fi
echo "Scope: $SCOPE_JSON"
PREFLIGHT=(--scope "$SCOPE_JSON" --url "$URL" --profile "$PROFILE" --max-drop-pct "$MAX_DROP_PCT" --server-out "$WORK/server.json")
if [[ "$RUN_REGRESSION" -eq 0 ]]; then PREFLIGHT+=(--skip-regression); fi
LIVE_PROFILE="$(python3 scripts/ci_gate.py preflight "${PREFLIGHT[@]}")"
IFS=$'\t' read -r MODEL_ID EXPECTED_MODE <<< "$LIVE_PROFILE"
rm -f "$PROOF_OUT"

echo "=== [CI Gate 1: Unit Tests & Registry Validation] ==="
if python3 bench/results/validate.py \
    && python3 -m unittest bench/results/test_validate.py -v \
    && python3 -m unittest scripts/test_ci_gate.py; then
    record registry passed ""
else
    record registry failed "see log"
fi
if [[ "$RUN_CARGO" -eq 1 ]]; then
    if ! command -v cargo >/dev/null 2>&1; then
        echo "WARN: cargo not found in PATH; Rust unit tests did not run." >&2
    elif [[ ! -x "$NVCC" ]]; then
        echo "WARN: $NVCC not found; Rust unit tests did not run." >&2
    elif cargo test --locked --workspace; then
        record cargo passed "workspace"
    else
        record cargo failed "see log"
    fi
fi

if [[ -n "$URL" ]]; then
    echo "=== [CI Gate 2: Live Engine Contract Suite ($URL)] ==="
    CONTRACT_RESULT=passed
    python3 bench/test_engine_contract.py --url "$URL" | tee "$WORK/contract.log" || CONTRACT_RESULT=failed
    CONTRACT_COUNT="$(sed -n 's/^CONTRACT CHECKS: \([0-9]*\/[0-9]*\) passed$/\1/p' "$WORK/contract.log")"
    if [[ -z "$CONTRACT_COUNT" ]]; then
        CONTRACT_RESULT=failed
        CONTRACT_COUNT="suite stopped before its summary"
    elif [[ "${CONTRACT_COUNT%/*}" != "${CONTRACT_COUNT#*/}" || "$CONTRACT_COUNT" == 0/* ]]; then
        CONTRACT_RESULT=failed
    fi
    record contract "$CONTRACT_RESULT" "$CONTRACT_COUNT"

    if [[ "$RUN_REGRESSION" -eq 1 ]]; then
        echo "=== [CI Gate 3: Long Solo Parity, Concurrent Quality & Decode Speed] ==="
        if ! python3 scripts/spark_parity.py --url "$URL" --model "$MODEL_ID" \
            --expected-mode "$EXPECTED_MODE" > "$WORK/regression.tsv"; then
            grep -q $'^parity\tfailed\t' "$WORK/regression.tsv" || record parity failed "check stopped with an error, see log"
        fi
        if [[ -z "$SPEED_FILE" ]]; then
            echo "WARN: no --speed-file; the speed of this build is not proven." >&2
        elif ! python3 scripts/spark_speed.py compare --file "$SPEED_FILE" --max-drop-pct "$MAX_DROP_PCT" \
            --scope "$SCOPE_JSON" --commit "$GIT_SHA" --profile "$PROFILE" --server-file "$WORK/server.json" \
            "${SPEED_OPTIONS[@]}" >> "$WORK/regression.tsv"; then
            record speed failed "check stopped with an error, see log"
        fi
        tee -a "$GATES" < "$WORK/regression.tsv"
    fi
fi

if [[ "$RUN_SMB" -eq 1 ]]; then
    echo "=== [CI Gate 4: SparkModelBench Protocol 4 ($SMB_LANES)] ==="
    # shellcheck disable=SC2086
    if (cd "$SMB_CLONE" && python3 -E -B "$SMB_CLONE/run.py" \
        --base-url "$URL" \
        --model "$MODEL_ID" \
        --metadata "$SMB_METADATA" \
        --lanes $SMB_LANES \
        --effort "$SMB_EFFORT" \
        --out "$SMB_OUT"); then
        record sparkmodelbench passed "runner completed: $SMB_LANES; commit $SMB_COMMIT"
        if [[ " $SMB_LANES " == *" needles "* ]]; then
            record needles measured "no base comparison or quality threshold"
        fi
        echo "SparkModelBench run saved to $SMB_OUT"
    else
        record sparkmodelbench failed "$SMB_LANES; commit $SMB_COMMIT"
    fi
fi

if [[ -n "$URL" ]]; then
    if IDENTITY_DETAIL="$(python3 scripts/ci_gate.py preflight "${PREFLIGHT[@]}" --recheck 2>&1)"; then
        record identity passed "live /health unchanged"
    else
        record identity failed "$IDENTITY_DETAIL"
    fi
fi

python3 scripts/ci_gate.py report --out "$PROOF_OUT" --gates "$GATES" --scope "$SCOPE_JSON" --server-file "$WORK/server.json" \
    --commit "$GIT_SHA" --dirty "$GIT_DIRTY" --arch "$ARCH" --gpu "$GPU_INFO" --cuda "$NVCC_VER" \
    --timestamp "$TIMESTAMP_UTC" --model "$MODEL_ID" --profile "$PROFILE" --max-drop-pct "$MAX_DROP_PCT"
