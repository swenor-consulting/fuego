# Quota, PARK and saved resets

Unknown/stale usage and known reserve withhold new starts; neither authorizes
PARK, stop or retry. Fleet does not request PARK automatically. Main coordinates
a cooperative PARK without exit/interrupt/kill input. On a durable request,
finish the current step and resolve any pending decision before PARK.
Do not settle a new result first: PARK records completion without a merged PR.
Make `thread parked` the last lane action, then end the turn with a final message:
no further tools, background jobs, waits on your own terminal, or terminal input.
No FRESH-READY or `needs-next`. Main handles retirement and confirms any fresh
launch.

## Disposable log-mode PARK

For ordinary PARK, commit and push WIP on the journaled launch branch. If you
moved branches, preserve the pushed WIP and put it on the branch Fleet checks.
If that would overwrite or lose work, ask Main through the task thread first.
If there is no remote task branch and HEAD still matches the recorded launch
base, PARK does not require creating a branch on GitHub. Launches without that
base in their journal still require a matching pushed head. Name the resume
branch and full HEAD SHA in the Pad note; the note does not select the checkout.
The first line must be
`TASK-123 resume: Next-Action: rerun the focused checks`, using the current ref
and a concrete action. Post it at least 60 seconds after accepted dispatch.
Run `fleet --config CONFIG thread parked REF --resume-note COMMENT_ID` with
that exact comment ID. Do not edit the note, change the checkout or let another
writer push the branch during proof. Fleet verifies clean tracked files and
HEAD against the exact launch branch on GitHub.com, not a local remote.
Only an explicit absent ref from the recorded GitHub repository counts as
absence; lookup failures do not. The PARK receipt records the absent ref,
repository ID and matching launch base. Any unique local commit still requires
pushing it. Ordinary PARK refuses the reserved `GitHub WIP` marker.

A Main-briefed manual [cross-repo Review Bot task](https://github.com/cswenor/fleet/blob/main/docs/main/cross-repo-bot.md)
instead uses `thread parked REF --resume-note COMMENT_ID --repo-checkout PATH`
with the private clone and the runbook's exact `GitHub WIP` declaration.
Both checkouts must have clean tracked files. Bot WIP must be pushed; the Fleet
branch need not be. Follow that runbook to hand off PR watch before stopping.

Untracked files stay in place. The receipt gives each checkout's total and
lists up to 50 paths, with fewer when long or escaped names exceed the report
budget. Submodules, sparse checkouts and index flags that hide tracked edits
are refused.

A known native message ID can complete the same Pad receipt without a resend.
If delivery is unknown, reconcile native history with Main; never send again.
Main checks the fold; the native status alone is not proof of completion.
A completed `PARKED` fold remains occupied until Main retires the idle lane:
`fleet --config CONFIG retire --slot SLOT --launch EXACT_ID` (no `--pr`).
After `FREE`, `fleet --config CONFIG launch REF --slot SLOT --resume-parked`
works only while that PARK is the lane's last retirement, on the same ref
and slot with the recorded Fleet branch already checked out. Normal admission
applies; Fleet refuses configured launch hooks and does not switch or reset
the checkout. An unchanged recorded candidate can qualify for ordinary PR
completion at least 60 seconds after resume acceptance. Resume first or keep
the lane free if a tested candidate is waiting. Do not use legacy restart or
reconcile, log-mode ready, or log-mode needs-next to release a PARK.

### After the lane was reused

For ordinary Fleet PARK, a parked branch with work can block a normal launch
of the original ref: Fleet refuses when it would select that branch.
Preserve the parked branch:

1. Main creates a new Pad item for the remaining work, naming the parked ref,
   resume note, branch, full head SHA, PR if any, and where to find results.
   Main launches the new item normally in any free lane.
2. The builder opens its task thread on the prepared branch before switching.
   Confirm the local parked branch points to the recorded head, no worktree
   has it checked out, and tracked files are clean. Run
   `git switch --no-guess --no-overwrite-ignore BRANCH`. Recheck the branch,
   full HEAD and tracked cleanliness before starting work. If the checks or
   switch fail, stop and reconcile with Main. Finish without amending a
   tested head. In `auto_merge` mode, follow the launch's [publication policy](review-and-publication.md#opt-in-botnative-auto-merge-mode)
   for this PR and exact head (report, release or arming), and before any
   push verify that the parked PR is no longer armed or queued.
3. After the merge, the builder runs `thread result` on the new ref with the
   PR and final head in the body, then ends its turn without `ready` or
   `needs-next`. The Run-bound Main verifies the attribution and confirmed
   result message ID, records the evidence on Pad, and uses
   `retire --slot SLOT --launch ID --attest-pr N --evidence TEXT` for that
   launch. The PR must be in the recorded repo and have merged after launch
   acceptance. Main closes both Pad items after retirement.

If the parked branch has no commits of its own and is not on GitHub, Main can
instead run `git branch -d BRANCH` from a checkout whose HEAD contains it.
Never use `-D`. Then launch the original ref normally.

## Historical legacy PARK

On a pinned legacy build, ordinary PARK checks the **current canonical
attempt's branch**, not necessarily the original launch branch. An authorized
legacy `thread reopen` can change the attempt's branch. If you moved again,
preserve the pushed WIP, then put it on the attempt branch and push that branch
before PARK. Fleet checks clean tracked files and HEAD against that branch on
origin. Current builds use the log-mode procedure above instead.

## Reserve and reset approvals
Saved resets are never auto-spent;
owner approval must be durably recorded **before** a separate manual spend.
Main's cost authority is not budget or reset permission. Do not invoke a reset
command merely to refresh usage.

Builder/reviewer overlays disable the current reset switches and retain both
legacy `autoRedeem: 'no'` pins. A current CLI omitting a legacy key does not prove a
running session is safe: older binaries can still honor it. On Linux, run
`readlink /proc/<pid>/exe` for each long-running omp session. A `(deleted)` suffix
means it is still running a replaced binary; coordinate a safe restart after
checking [effective and raw omp settings](onboarding.md#check-omp-before-starting-sessions). Neither
upgrading the binary nor editing config proves a running session reloaded it.
