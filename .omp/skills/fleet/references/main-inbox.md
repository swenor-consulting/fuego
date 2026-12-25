# Main startup and waiting

Read project roadmap, process lessons and outstanding task/PR/thread receipts.
From Main's own terminal, bind the configured Run (never borrow another identity):

```sh
orca orchestration run-use --id RUN --json
fleet --config /private/project/fleet.yml status
fleet --config /private/project/fleet.yml may-start --json
fleet --config /private/project/fleet.yml wait --wake-on question,escalation,urgent,builder --timeout 600 --loop --save /private/project/main-inbox.json --summary --auto-ack
```

Run `wait` as an async background command. Current native routing sends Run mail
and bound-terminal mail into one Run Delivery, not two independent inboxes.
The save parent must exist. `--loop` absorbs timeout/rearm checkpoints; the
single-shot default is unchanged. Use an explicit async-job deadline.
`--save PATH` atomically replaces the full JSON (0600); `--summary` defaults to
`--bodies`, printing every message's metadata, typed kind/PR/head and FULL body
in delimited blocks, including relays. Legacy terminal history is hidden unless
`--legacy-history` is supplied; the saved JSON retains it unchanged.
Process all output before rearming; no separate saved-file read is needed.
`--auto-ack` records only fully flushed/saved deliveries, acknowledging the
previous one once at the next invocation; native auto-handled batches are skipped.
Explicit `--ack-run` overrides. Intent is cleared before native I/O; reconcile
ambiguous outcomes instead of retrying an ack. `--no-bodies` is compact-only
and incompatible with `--auto-ack`.
Exclusive crash-safe flock per Run+caller rejects concurrent waits immediately
with exit 2 and the owning PID. Private 0600 receipts/locks live under
`$XDG_STATE_HOME/fleet/waits` (default `~/.local/state/fleet/waits`).
Save destinations are probed before consuming mail. A later save failure returns
exit 2 with full JSON stdout and `saveError` even with `--summary`; preserve it
because native delivery may already be acknowledged.
`--summary` requires `--save`, refusing before consumption if absent.
Historical status-type `FRESH-READY` subjects also print; wake/classification/ack stay unchanged.
An initial ack is sent only once, never repeated after ambiguous recovery.
Saved `rearmEvents` retain interrupted request metadata for reconciliation;
looping cannot recover a potentially auto-handled batch with a lost response.
`wait` refuses an unbound/wrong-Run caller. `--wake-on KINDS` accepts comma-separated
`question`, `escalation`, `urgent`, `builder`, `status`, or `all` (default `all`).
Main selects `question,escalation,urgent,builder` to wake on builder reports and
decisions while supervisor status relays stay quiet. `urgent` aliases native
`question`; supervised escalation remains selectable. Native-only selections
keep blocking waits. Stock Orca lacks sender/class wake predicates: builder
selection classifies read-only peeks within one async process every 3 seconds
(`--interval` 1–30), consuming one whole native batch only after a match.
A 100-row peek without a match fails explicitly (`builder_peek_incomplete`);
`all` and native-only selections bypass peeking. Explicit `--ack-run` submits
one immediate check/ack, then holds unselected relay-only batches.
Every Delivery stays whole with native replay/ack unchanged. Rows retain per-source/aggregate
counts: decisions first, then `supervisor_urgent`, then other reports.

Builder mode defers relay-only backlog/replay until selected mail or timeout.
Empty or relay-only ack results continue peeking for the remaining timeout;
the internal 1ms checkpoint is not an early return and the ack is never repeated.
Auto-handled runtimes combine held and selected batches; explicit-ack runtimes
return held mail on selected arrival or timeout, leaving selected mail queued
until the next invocation. Never ack held unprinted mail. Errors and loop
checkpoints retain held deliveries.
Stock read-only APIs cannot identify an active Delivery, so immediate relay-only replay cannot be preserved
without unsafe speculative consumption. Builder report summary rows show why
Main woke; saved payloads remain complete.

Configured coordinator sender + `[fleet ` body + `[urgent]` subject identifies
historical urgent relays, never `builder_decision_request`. These rows carry
`replyExpected: false` and
`triageNote: "no reply expected"`. Inspect every row; reply only to actual
decision requests from the owning terminal with
`orca orchestration reply --id MESSAGE_ID --body 'decision' --json`, and record
rulings on Pad. Labels/from handles are advisory, not authentication. Only after
processing **all** rows, re-arm the recommended command unchanged.
`--auto-ack` submits the previous printed delivery on explicit-ack runtimes.
On native auto-handled checks, `nativeAutoAck: true` and `deliveryAcknowledged`
mean already acknowledged natively: re-arm without `--ack-run`. `acknowledged`
is a native echo only. Retain `nativeRequestId` privately. For a lost terminal
or Run check response, use read-only `orca orchestration request-show --request
ID --full --json` from the original caller/runtime and read `result.receipt`.
If incomplete or unavailable, reconcile with read-only history, not a retry.
If the original command is still running, wait for it.
Fleet has no local replay store; never fabricate terminal delivery IDs or consume
legacy history to simulate reliable delivery. Full orchestration records are
requested only when per-verb stock help advertises `--full` (in-memory cache);
older Linux Orca keeps its explicit-ack output.
Exit 0/messages is delivery, 3/timeout a checkpoint, 4/rearm transport recovery
requiring explicit re-arm. Exit 2/error or runtime_unavailable needs diagnosis;
preserve returned batches/request IDs and never blindly repeat an ack.
Inspect read-only legacy terminal history separately. Send proves durable enqueue,
not wake/read; verify a real background completion before cutting reports over.
No model-turn polling or repeated status questions while a wait can block.

Do not wait for supervisor turn-ceiling or worktree notices. Read turn counts
and expected/stray classification from `fleet status --json` or the snapshot.
Do not wait for PR, Actions or merge-group mail. For
project-wide merge-group results, run `gh run list --repo OWNER/REPO --event merge_group`
or check the GitHub Actions tab. A per-PR `watch-pr` reports only failures
attributed to that PR.
On `Stalled:` status, check the exact launch, task thread, PR and live lane before
acknowledging. Coordinate the next step from Main; do not infer permission to
send input, switch models or restart from a notice. The `builder` wake selection
includes these notices but not routine supervisor status. A persistent stall
may send a question to the configured escalation Run. Status flags alone do not
send mail, and a quiet inbox does not prove health. Builders stay Run-unbound.
Fleet no longer sends the legacy `settled, no ready report` fallback. Use
the native [completion reports](retirement-and-recovery.md); a message ID
proves enqueue, not wake or approval.
Switch Main's wait during the coordinated deployment window only after deployed
native support and real background wake/replay/ack behavior are proved; merge is
not deployment approval. Preserve legacy diagnostics and process/ack full batches.
