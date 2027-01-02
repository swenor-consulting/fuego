# Copy outside the repository and replace the placeholders.
# Launcher-local: set a new file path in an existing private directory for each run.
# The file will be created with mode 0600 and may contain private endpoints and paths.
LAUNCH_DIAGNOSTICS_FILE=PATH_TO_NEW_PRIVATE_LAUNCHER_LOG
# The paths below are on each remote rank, not on the launcher machine.
HOSTS=(RANK_0_SSH RANK_1_SSH RANK_2_SSH RANK_3_SSH)
BINDS=(RANK_0_BIND:19300 RANK_1_BIND:19311 RANK_2_BIND:19312 RANK_3_BIND:19313)
WORKERS=(RANK_1_CONTROL:19311 RANK_2_CONTROL:19312 RANK_3_CONTROL:19313)
MAGI2_BIN=PATH_TO_FUEGO_MAGI2
PACK_DIR=PATH_TO_RANK_PACKS
LOG_DIR=PATH_TO_RANK_LOGS
RING_FILE=PATH_TO_RING_JSON
MAX_ROWS=65472
ATTN_MODE=exact
PROJECTION_MODE=exact
EXPERT_MODE=exact
# auto leaves CUDA's default scheduling unchanged; blocking opts in on all four ranks.
FUEGO_MAGI2_CUDA_WAIT=auto
