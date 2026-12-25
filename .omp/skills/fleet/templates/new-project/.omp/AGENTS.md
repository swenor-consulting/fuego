# {{PROJECT}} OMP routing and operating rules

Start at the worktree root so OMP loads `.omp/config.yml`. Main coordinates and never implements; it runs omp Opus 5.5 high. Main confirms each fresh Sol medium builder via `fleet --config {{FLEET_CONFIG}} launch TASK-N --slot SLOT`. Builders stay Run-unbound; the launch overlay pins model and effort without fallback. Independent reviewers use the unchanged unadvised overlay and pinned target policy.

| When you are… | The rule that applies | Open |
|---|---|---|
| Starting, restarting or compacting | Read the assigned task and the current process lessons. | [Root instructions](../AGENTS.md) · [Process lessons](#process-lessons) |
| Launching work or asking for a decision | Main decides ordinary project choices; use one durable task thread for a real gate. | [Decision rights](../docs/decision-rights.md) · [Fleet workflow](skills/fleet/SKILL.md) |
| Changing tests or creating scratch | One owning test per guarantee; do not touch anyone else's scratch. | [Test guarantee ownership](#test-guarantee-ownership) · [Scratch ownership](#scratch-ownership) |
| Reviewing or publishing | The authorized target owns review policy; keep the whole-PR watch armed. | [Review policy](../.github/review-policy.md) · [Review and publication](skills/fleet/references/review-and-publication.md) |
| Handling credentials or production data | Use private credential files and synthetic test data. | [Secrets](#secrets) · [Design brief](../docs/design-brief.md) |

## Process lessons

At session start and after restart or compaction, read Pad `{{PAD_PLAN}}` and `{{PAD_LESSONS}}` with their comments. Append dated lessons and mark old ones superseded. Preserve verified work, split independent wins early and file smaller issues without holding a correct change.

## Test guarantee ownership

Assert each guarantee in one owning test. If a valid change breaks copies of an incidental assertion, update the owner and remove the copies, not the guarantee.

## Scratch ownership

Put scratch under `/var/tmp/{{PROJECT}}-scratch/TASK-N/` with distinct subdirectories for parallel experiments. Keep durable evidence on Pad, not in scratch. Clean only your own completed scratch after recording evidence and confirming no process still uses it. Never overwrite another lane's files or caches. Main owns shared scratch and baselines.

## Secrets

No credentials or real private data in Git, Pad, logs, argv, screenshots, images or fixtures. Keep private credential files outside Git at mode 0600. Never trace commands handling secrets or dump the environment; print names, not values.
