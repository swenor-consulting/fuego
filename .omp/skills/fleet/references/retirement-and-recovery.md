# Completion, deployment and retirement

After merge, update the project roadmap and durable Pad result:
`fleet ... thread result TASK-N --body 'PR, exact review/CI receipts, runtime proof, outcome'`.
Unresolved decisions prevent settlement. Keep reusable slots. Pick the next piece
by plan priority, usually the same feature; the same ref is allowed. Never switch
to an unrelated task just to get a different ref. FRESH-READY requires this
session's NEXT piece merged after its launch and a concrete next-piece handoff
written after that merge, never an inherited boundary.

Before writing a Pad handoff or PARK resume note, reconcile `git status`, live
jobs and actual exit codes. Put the handoff declaration on line one and the
reconciled facts in the body. Add short **Choices**, **Spec corrections**, and
**Release follow-through** bullets as applicable: decisions, corrected
assumptions, and pending gates or rollout with owner. On pickup, check live
state before acting on the note.

Investigation-only exception: Pad done plus an exact-launch settled result with
a standalone `No-PR: reason` line qualifies without a PR, with the concrete
handoff strictly after settlement instead of merge (including same-ref).
After the primary thread result settles, make this the last lane action, then stop:

```sh
fleet --config /private/project/fleet.yml thread ready NEXT --body 'Next-piece handoff'
```

When complete but no concrete next ref exists, settle `thread result`, then make
`fleet --config CONFIG thread needs-next REF` the last lane action and end the
turn. It proves a newer merged PR, explicit park completion or validated no-PR
completion and sends one `NEEDS-NEXT-REF` native question per launch. Never
substitute a status report. No next-ref handoff is needed. The supervisor no
longer sends a lane-free fallback.

After a successful ready report, end your turn with a final message and do nothing
else: no further tool calls, no background jobs, and never a job that waits on your
own terminal/idle state or sends input to your own terminal. Main (or the owner)
retires the idle session via the documented retirement path below.

`--body TEXT` is optional. Use the same explicit config as `thread open` and
replace NEXT with the proposed next ref. The caller must be the unbound terminal
of the current authoritative primary launch, with a settled canonical attempt.
Post the Pad comment on NEXT. In disposable log mode, put
`TASK-123 handoff: Next-Action: verify PARK refuses submodules` on line one,
using the **finished launch's ref** (`TASK-123` here), even when NEXT is a
different item. For same-ref continuation, the comment and prefix both use
that ref. Write it at least 60 seconds after the new merge or investigation
handoff boundary. For historical legacy proof, the shorter
`TASK-123 handoff: document the findings` follows the new merge or no-PR
settlement. In disposable log mode, pass `--pr N` to `thread ready` or
`thread needs-next` for merged work;
omit it for a settled Pad-done investigation. Log-mode `ready` refuses a
first-line action with no ASCII letters or with a listed marker like `TBD`
(including `T.B.D.`) or `to be confirmed`, even inside otherwise valid prose.
Rephrase actions that mention a marker. Main still judges whether the action
is real and in scope.
For disposable PARK use the
[log-mode resume note and receipt procedure](quota-and-park.md#disposable-log-mode-park).
Pad done alone is insufficient. Never raw `orca send` for FRESH-READY or decisions; use
`thread question` for decisions. Ordinary progress/PARK reports may still
raw-send native `status`, never keystrokes.

Ready sends native `question` exactly once to wake Main's decision-filtered wait,
where it is a `builder_decision_request`. Main replies in that native thread with
the launch ruling; the builder stops after sending without waiting for the reply.
Existing sent `status` receipts remain valid: never resend them on upgrade.
Ready stores an idempotent receipt with
the native message ID before writing a Pad comment containing that ID. Retry
the same known-ID receipt to finish a failed Pad comment without resending.
Ambiguous sends without a message ID refuse duplicates: reconcile with
Main/native history, never raw-send a replacement. A message ID proves durable
enqueue, not wake/read or approval. Ready does not schedule or launch anything;
Main approves the fresh launch.

Merge is not deployment permission. A shared Fleet checkout may back every
project's launcher/supervisor: fast-forwarding it deploys behavior immediately.
Before updating shared code or changing launch/supervisor/admission behavior,
Main announces exact change/head/risk to **every affected project's Main**, offers
per-project pinning, and coordinates rollout/rollback and owner-only approvals.
Do not change other projects, restart shared services or imply installation from
merge alone. Verify actual deployed CLI/service/browser and report receipts.

For a completed investigation, the no-PR proof is Pad OLD done plus OLD's
exact launch/slot/terminal canonical result settled after launch, with a
standalone `No-PR: reason` line. `thread ready` and `thread needs-next`
also recognize a matching exact-launch Main no-PR retirement receipt.
Ordinary restart refuses an already recorded
retirement attempt for the current launch before checking completion.
No PR is reported; publication gates are unchanged.

The configured Run-bound Main can also supply evidence directly with
`fleet --config CONFIG restart NEXT --slot SLOT --finished-ref OLD --no-pr-evidence TEXT`.
This requires Pad OLD done and OLD's exact launch/slot/terminal canonical settled
result, but bypasses the result-marker and handoff requirements. Main's evidence
must be a nonempty printable line of at most 2000 characters; Fleet records it
on Pad before input and in the retirement receipt. OLD is the primary ref,
even for carried NEXT.


For finished work, Main can use
`fleet ... restart NEXT --slot /path/to/lane --finished-ref OLD`.
For publication-based completion, different-ref restart requires a merged PR
carrying OLD plus Pad OLD done or a post-publication handoff on NEXT. Same-ref
restart requires a PR carrying OLD merged strictly after the retiring launch
and a concrete handoff on that ref strictly after the merge. A valid park
receipt for the current launch also qualifies without a merge; same-ref restart
confirms a fresh resume on the parked branch.

For validated no-PR completion, ordinary restart requires the configured
Run-bound Main and the standalone result marker. Its completion check requires
a concrete Pad handoff on the same ref strictly after settlement for same-ref
restart, but no handoff for different-ref restart. The default launch policy
still rejects a `done` NEXT, so same-ref no-PR completion cannot lead to a
same-ref restart under that policy: reopening it would invalidate the no-PR
proof. Use an eligible different NEXT for restart.

All paths retain exact launch/session/foreground ownership, positive idle/empty
composer, next-task admission, and one journaled exit followed
by same-incarnation verified shell. No force, Esc, interrupt or blind retry.
Only strict bounded terminal-reply residue permits one journaled Ctrl-U (no Enter):
same-boot exact OMP PID/starttime exit, unchanged terminal incarnation, and sole
foreground bash/zsh/sh on the recorded pts with matching routing are required.
Restart revalidates proof before input and requires the exact clean prompt after.
Failure leaves `shell-verified-with-residue` and withholds launch; manually verify
and clear the line, never retry cleanup or restart. Normal launch stays prompt-only.
Inspect retirement receipts after partial failure. Only after verified retirement
does normal launch prepare NEXT's branch. If preparation refuses, preserve the
slot and inspect `launch-preparations`; after confirming no new builder input,
reconcile the Git/admission issue and retry `launch`, never repeat retirement.

For positively observed manual exit only, Main's configured terminal may run:
`fleet ... reconcile --slot /path/to/lane --launch EXACT_ID --evidence 'observed non-secret exit proof'`.
It records evidence, never stops anything; unknown/live/incomplete health refuses.
Missing terminal, transport loss or a stale shell screen is not exit proof.

For log-mode retirement, never type into the builder's pane during Main's
retirement. Fleet's empty-composer check is point-in-time; a draft typed
afterward may be submitted.
For a same-ref merged piece in log mode, check the project Fleet config before
running `retire --pr N`. If either `hooks.before_launch` or `hooks.after_launch`
is configured, `--continue-merged` will refuse and ordinary `launch` cannot
reuse the just-retired ref. Choose an eligible different ref or escalate to
Fleet Main before retiring. With neither hook configured, take `N` from the
exact launch's recorded same-ref FRESH-READY and use ordinary `retire --pr N`.
A different PR is refused before exit, even if it also merged during that
launch. Then use `launch REF --slot SLOT --continue-merged` in the same slot.
Fleet checks that receipt and its concrete post-merge Pad handoff before
preparing a separate task branch. This is not PARK resume and does not change
ordinary `launch` or `next`.

### Builder exited outside Fleet

Never type `/exit` into a log-mode builder by hand. For completed work and a
positively witnessed outside exit, **stop and ask Fleet Main via your Run**.
Do not release the lane, run internal recovery steps, or edit Fleet state.
Keep the checkout, journals and thread receipts intact. Unknown or unfinished
work stays occupied; a merge alone is not completion.

Collect the exact slot and launch ID, canonical settled result, PR or merge
proof (or explicit no-PR outcome), Pad resume note if available, and fresh
idle, exit and vacancy evidence. Report whether publication is quiescent.
Identify any missing or conflicting evidence; do not infer exit from a blank
screen or missing process. Fleet Main coordinates recovery after owner approval
on Pad and supplies the steps from its own installed Fleet docs. Execute only
under its direction in the affected project's existing authorized, Run-bound
Main context. Escalation does not transfer authority.

For either recovery case, send from your Run to the current Fleet Main Run
only after verifying the destination through an established Fleet contact or
[Hestia's mailbox](../SKILL.md#contact). If you cannot verify or reach that Run,
ask Hestia to route the evidence and keep the lane occupied. Never guess a Run ID.

### Disposable builder stopped with an error

Use durable steering and cooperative PARK if the builder can still act.
A queued steer is not proof of wake. If the builder remains error-ended,
Main accounts for outstanding steering in the Pad note before proceeding.
Pending decisions, ambiguous steering or thread registration, and in-progress
PARK block retirement.

In `lane_log: log`, have the configured Run-bound Main identify the exact
launch and its checked-out task branch. Preserve any tracked WIP locally in a
commit before proceeding; coordinate with the owner before changing someone
else's tracked work. Leave untracked files alone. On that exact slot, create
the local backup branch `fleet-backup/TASK-N-LAUNCH_ID` at `HEAD` without
switching branches or overwriting an existing backup. Do not push this backup
or write to the remote task or PR branch.

On the exact launch-bound Pad item, add a comment at least 60 seconds after
launch acceptance. Start it with `TASK-N resume: Next-Action: <concrete action>`.
Include `refs/heads/fleet-backup/TASK-N-LAUNCH_ID FULL_SHA` on a line by itself.
For each sent but unacknowledged steer, add a separate `MESSAGE_ID: disposition`
line using the exact native ID from the send receipt. Keep the disposition on
that line, for example `msg_a1b2c3: Carry the approved scope into the fresh brief`.
Fleet requires non-placeholder text in `Next-Action` (text inside angle
brackets does not count) and lists outstanding IDs without a non-empty
disposition. Fleet checks structure; Main is responsible for what the note
means and making its instructions actionable. Keep the Pad task open or in
progress.

```sh
fleet --config CONFIG retire --slot SLOT --launch LAUNCH_ID --error-ended \
  --resume-note COMMENT_ID --evidence 'Verified terminal error and accounted for steering'
```

Do not combine with `--pr`, `--attest-pr` or `--attest-no-pr`. Fleet checks the
backup against clean tracked `HEAD`, exact Pad handoff, launch/pane/incarnation,
live OMP session and foreground process, final assistant `stopReason=error`,
native `programStatus=error`, and an empty idle composer without running tools
or background jobs. Existing native auto-merge and queue guards still apply.
The exact target pane must be positively Run-unbound. Bound, unknown or changed
targets are refused before intent or input. Main keeps the lane quiescent and
does not steer the attempt or change either Run binding during retirement.
Fleet rechecks Main's binding before the final target checks. Preflight reads
finish before intent; the single send follows without another read.

Fleet journals intent before one `/exit`. If the result is uncertain, use
`reconcile --slot SLOT --launch LAUNCH_ID --seq N` from Main with the current
journal sequence; do not retry input or close the pane. Zero exit and confirmed
vacancy are separate proofs. `ERROR-ENDED` is not completion, PARK or
FRESH-READY. Once `FREE`, Main may use normal `fleet launch TASK-N --slot SLOT`
for a fresh session on the clean same-task branch, subject to all launch gates.

### Legacy builder stopped with an error

After `agent_prompt_blocked`, **stop and ask Fleet Main via your Run**. An
error is not completion. Leave the lane occupied. Do not retry ambiguous input
or run local exit or reconciliation steps. Anchor unpublished commits to a
durable local ref or a separate backup ref; never update a task branch or PR head.

Collect the [same launch and publication evidence](#builder-exited-outside-fleet)
and include the Pad resume note with the exact ref, its location, full commit
SHA, outstanding steering and concrete next step. Report whether the builder is
positively idle, positively exited, or unknown. Fleet Main coordinates recovery;
the same owner approval and authorized execution context apply.

For a shared service restart, use [Orca restart and recovery](orca-restart.md).
