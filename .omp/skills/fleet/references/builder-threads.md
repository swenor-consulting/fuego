# Builder execution and decisions

Open the durable thread immediately; read the item and **all** comments:

```sh
fleet --config /private/project/fleet.yml thread open TASK-N --slot /path/to/lane
fleet --config /private/project/fleet.yml thread question TASK-N --body 'Proposal, risk, decision needed'
fleet --config /private/project/fleet.yml thread wait TASK-N --timeout 600
```

For a Main action, use `fleet --config CONFIG thread report TASK-N --kind
release_ready --pr N --head FULL_SHA "text"`; choose `release_ready`,
`review_request`, `ci_failed` or `result`. This sends one typed native question
with `payload.fleet_report` (`ref`, `kind`, `pr`, `head`); summaries print
kind/PR/head. Await `thread wait`; do not duplicate via direct question.
The same pending/ambiguous-question guards apply. Typed `result` does not
settle the attempt; `thread result` remains final settlement.

In log mode, add `--repo OWNER/REPO` for a PR hosted outside the launch repo.
Fleet uses the same GitHub.com read auth as `watch-pr --repo` (configured
App required if present; no snapshots). It verifies the named repository ID
on both PR sides, the PR number and head, and the source branch prefix
`<lowercase-primary-ref>-` instead of comparing the lane HEAD. The report
payload and summary include `repo`. This does not change publication gates.

Run anything that can exceed a few minutes (test suites, evals, profilers,
CI waits) as an async background job with an explicit timeout sized to the
expected runtime plus margin, and process its completion when it wakes you.
Bound EVERY wait segment to at most 600 seconds, including background inbox,
CI/watch-pr and wait-tool calls; long jobs may have longer execution deadlines.
Between waits run `fleet --config CONFIG thread check TASK-N`, act on each
Fleet-managed steering message, then `thread check TASK-N --ack TOKEN`.
Read-only `thread check` takes only the per-task lock, not the launcher lock.
`--ack` also takes the tiny launch-publication lock around final revalidation/write;
after at most 5s contention exits 4 with `launch publishing; retry` and holder info.
A changed launch refuses with `launch changed; re-run check`; inspect a fresh check
rather than reuse a stale token. Retry contention later, never loop tightly.
Launcher-required paths wait no more than 15s (immediate-refusal paths stay
immediate). On exit 4 / `launcher busy`, retry later (about 60s), never loop tightly.
The error names the holder PID, operation and UTC start when recorded.
Do not re-wait before acting. Reading does not acknowledge. Main uses
`thread send TASK-N --body TEXT` and `thread pending` to see unacknowledged or
ambiguous sends per current lane with age. Normal sends never input to terminals;
`--priority` refuses before side effects because the installed stock interrupt
injects text into the child PTY, not safe structured steering. These commands
do not replace native decision waits or all-type inbox checks; sender IDs remain
advisory, not authentication. Use the same project config throughout.
On a background timeout or no progress, inspect (output size, stack/py-spy,
logs) before re-running; a timeout is evidence, not a retry signal.
Use the explicit job timeout to detect background hangs.

Emergency only: configured Run-bound Main (or owner in that Main terminal) may
use `fleet --config CONFIG thread stop TASK-N --reason TEXT [--timeout 120]`.
It journals one bare Escape after exact OMP pane/process/session-lease proof,
waits for idle, clears a draft only in the idle composer, proves it empty, and
submits one fixed STOP line whose check command embeds the absolute shell-quoted
configuration path. No Orca `--interrupt`, child Ctrl-C, repeated Escape
or blind retry. Timeout/unknown identity or screen refuses; inspect the private
task journal and recipient response. Acceptance is not consumption. Builders
process the journaled instruction with `thread check` before acknowledging and
never resume interrupted work unless Main says so. This is not routine steering
or cooperative PARK, and does not authorize restart/retirement.


Do not bind a builder terminal to **any** Run. Keep a bounded asynchronous
`thread wait REF --timeout 600` armed until Main's decision is recorded on Pad.
Fleet does not submit decision reminders, and native enqueue does not prove wake.
Run `thread check REF` between segments for steering, using the same `--config`;
it does not read decision replies.
Decision requests use **exactly one channel**: `fleet thread question`, which
sends native type `question` to `run:<coordinator.run>` itself. Never also send a
direct orca send/ask/question for the same decision. Success output confirms the
native message ID and subthread: no separate direct send is needed. A pending
question refuses with its ID/subthread; resume the wait, never resend. Follow-ups
use reply/status in that same pending native subthread, not a new direct question.
Reports are `status`. Main replies to the original message ID.
Thread wait returns the current native observation intact but privately indexes
only the newest 64 task/subthread-related metadata rows per attempt, without bodies.
Canonical question records retain decision bodies for Pad retries; every ledger
write lazily compacts old indexes. Inspect unrelated native mail separately.
Task locks wait at most 15s, then exit 4 with `thread busy` and holder metadata.
Thread wait copies the matching decision to Pad; after timeout/Pad failure,
retry the same wait, not a duplicate question. Retain terminal until unseen
replies are copied; terminal history is capped and expires on closure. Ambiguous
question sends require reconciliation, not resend. No fake Task/Dispatch IDs.

If Main authorizes continuing after `thread result`, obtain and record the ruling,
then run `fleet --config CONFIG thread reopen REF --authorized-by MSG_ID [--reason TEXT]`
before any new question; never fall back to direct Run questions. The supplied ID
records authorization, not authenticated proof. Only the latest settled attempt
on the same authoritative launch, unbound terminal, live incarnation and worktree
may continue. Reopen archives it, creates a linked attempt/native primary subthread,
and reports the authorization/reason to Main and Pad. Repeating the current ID
returns that continuation; an unsettled attempt rejects a different ID. Known-ID
Pad retries never resend; ambiguous sends require reconciliation. Question/wait/
result use the continuation; ready still requires a merge after the original
launch and a later handoff. Supervisor completion/ready memos distinguish attempts.


## Keep the brief bounded

Proceed on contained work. Before implementing or pushing a fix that crosses
the briefed subsystem boundary or materially grows the diff, ask Main for a
split or rebrief through `thread question`. Judge growth by added behavior,
contracts and failure modes, not a byte or line limit. Give Main the original
acceptance, new surface, and a narrower stock or existing-path option. Main
records whether to keep the fix contained, split an independently useful
piece, or revise the brief. Continue unaffected work and keep any PR watch
armed. This checkpoint can fire in the first round; after two blocking rounds
on the same mechanism the [review stop](review-policy.md#review-rounds-and-escalation)
also applies, even if the diff has not grown.

## Rotate at a clean boundary

Use assistant-turn observations to plan a fresh session between major review
rounds or at another clean boundary; do not wait for a supervisor notice. Keep
`watch-pr` armed and keep handling the PR until Main approves a cooperative
PARK and can cover the gap to a fresh builder. Defer rotation if coverage or
fresh admission is uncertain, or a decision is still unanswered. Never freeze
the PR to rotate. Record the branch, full pushed SHA, PR, review/CI and gate state,
and first action in the Pad resume note. The successor checks the live head and
re-arms the same PR watch, then resumes the same task and branch; no gates are
waived. Use FRESH-READY only after its existing completion proof, never for PARK.

`watch-pr` may include advisory `churn` counts and a divergence marker
without changing its normal events. If Main escalates churn, report the counts
and propose a narrower diff, redesign, or close-and-rewrite. Keep the watch
armed; churn does not freeze a PR or change its publication gates.

## Verify the assigned work

Implement the assigned scope; escalate decisions before affected work. Preserve
unexpected edits. Verify the changed CLI/service/browser on the actual build:
where applicable, probe both added behavior and removed behavior. Run the
smallest checks that cover the change and its callers. Keep requested checks,
named edge cases and necessary build/browser or other real-surface proof.
Batch the verified changes into one push per candidate; let required remote
CI run its full configured matrix instead of duplicating it locally by default.
Record underlying exit codes, not wrapper status, and each unrun local suite
with its reason. After two green-test fixes leave the reported
symptom unchanged, stop patching, verify the target is running your build, and
get one observation that distinguishes the remaining explanations.

For a non-idempotent external write, persist intent before calling and the
external ID after success. Fault-inject at each crash point and check recovery.
Timeout, 5xx or a lost reply means unknown, not refused; reconcile before retry.

At natural checkpoints and before final reporting, inspect all inbox types and
process before acknowledging. Do not inject terminal input for reports,
interrupt other builders, or use sudo without explicit Main approval.

## Carry a prerequisite

Prerequisite exception: Main must record explicit approval on Pad and run
`fleet --config /private/project/fleet.yml carry --slot /path/to/lane --launch EXACT_ID --ref TASK-N --evidence 'Main approval'`
from the configured Main terminal. No approval inferred from task relations.
The exact current launch must have matching live terminal/incarnation and an
unsettled primary thread; primary ref, competing claim, unknown/settled launch,
empty evidence and non-Main callers refuse. The builder then opens TASK-N as a
separate canonical thread on that same attempt. Its questions/results remain
ref-local; primary settlement does not revoke a previously approved carry:
the builder may open and finish it on that same launch. New carry approval still
requires an unsettled primary. Carried ownership blocks ordinary next/launch
until exit, retirement or reconciliation. Restart exempts only the exact retiring
launch's claims, including carried NEXT; competing launches still block.
Replacement launches never inherit approval; restart OLD/NEXT uses the primary ref.
This is not native Dispatch or arbitrary task switching. Keep builder terminals unbound.

On stock Orca 1.4.266 a standalone terminal can use `orca orchestration check
--terminal TERMINAL --peek --full --json` to inspect unread mail without
consuming it. A consuming check can return messages absent from the peek;
process every returned row. Inspect-only scripts use `orchestration inbox`.
Fleet's stale-relay assessment remains read-only.
