# Orca shared-runtime restart / recovery

Distinct from `fleet restart` (one builder). Builders never restart Orca.
TASK-13's 2026-11-10 live service restart preserved terminal handles and omp
processes: PTYs run outside the service. Consult Fleet's
[restart-and-verify runbook](https://github.com/cswenor/fleet/blob/main/docs/orca-feature-map.md#task-80-restart-runbook-restart-verify-report)
and owner-approved host procedure; a different host/version still requires its
own evidence.

1. Main obtains owner approval and gives every affected project Main notice.
   Keep supervisors and all Main inbox wait jobs running; do not go quiet.
   Preserve native Delivery/message IDs and ack metadata privately; capture
   cannot reconstruct native Delivery identity.
2. Pin the reviewed source. Use a private version-2 plan: ID, state directory,
   stock service and `{name, config}` project entries, optional bounded timeout
   and existing systemd stop-policy approval. No Main commands/session records,
   idle confirmations, handoff mtimes or external timer are required.
3. Run `fleet --config CONFIG orca-restart --plan PRIVATE_PLAN --dry-run`.
   It prints planned actions and BEFORE capture without mutations. Resolve
   service identity/authority, incomplete pending mail, coordinator binding,
   terminal inventory or supervisor blockers before execution.
4. Only Main executes the same command without `--dry-run`, directly from its
   configured Run-bound terminal, asynchronously with a bounded job deadline.
   Verify the new active service PID/runtime, every prior handle connected,
   coordinator bindings and active supervisors.
   Automatic per-Run comparison reports lost/new pending IDs; lost or incomplete
   evidence prevents success. Active waits may legitimately dequeue a pending
   ID during capture; reconcile native receipts without stopping the waits.
5. Inspect private 0600 journal/BEFORE/AFTER receipts and native question outcome
   notifications to each project Run. Message IDs prove enqueue, not wake/read.
   A bounded read-only consumption report confirms zero-pending Runs or names
   undrained/unknown Mains after `consumption_timeout_seconds` (default 120).
   Nudge flagged Mains; do not assume enqueue woke their pre-existing panes.
   Reconcile Delivery replay/ack separately. No relaunch, rebind, config rewrite
   or supervisor reinstall is automatic. An ambiguous restart/send intent
   requires manual reconciliation, never a blind duplicate or new journal ID.
6. `fleet wait` recovers transport outages for up to 30 seconds; after an
   ambiguous consuming request it returns `rearm` (exit 4), never blind check/ack
   replay. Persistent outage returns `runtime_unavailable` (exit 2). Preserve
   returned batches/request IDs and re-arm explicitly.
7. Empty post-restart screens need safe operator redraw, not automatic input.
   Manually exited lanes retain launch claims until Main records positive exit
   with `fleet reconcile`; missing screen/process evidence is not exit proof.
