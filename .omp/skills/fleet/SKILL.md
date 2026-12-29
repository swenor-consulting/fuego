---
name: fleet
description: >-
  Operate the full Fleet project workflow: onboarding, Main Run and inbox waits,
  Pad briefs, fresh builders, task threads, independent review and CI, publication,
  deployment coordination, quota parking, retirement and Orca restart recovery.
metadata:
  version: 0.1.0
---

# Fleet workflow

Read the project's AGENTS instructions, Fleet configuration, roadmap, assigned Pad
item and all handoff comments first. Project bindings supply paths, workspace,
Run, lanes, approval records and deployment policy; examples below are placeholders.
Use the same explicit `fleet --config /private/project/fleet.yml` for every Fleet
command. `orca` below means the executable selected by the installed orca-cli skill,
not an assumed Linux binary. Load orca-cli/orchestration before native operations.
Never print credentials, provider identities, environments or sensitive deploy logs.

## Contact

Builders use `fleet thread question` to Main; Main resolves its own calls and
routes delegated engineering decisions to Hestia: owner Gate ticks and merges,
review-check or merge-queue overrides, non-critical waivers without Main
delegation, closing dead PRs/drafts, parking or deferring, scope cuts, CI/review-policy
changes, and internal-tool releases/deploys. This route grants no new authority:
respect the project's approval rules and existing standing approvals.
Hestia also handles infrastructure, models, DNS and tokens.

Reach Chris **only through Hestia's mailbox**. Reserve `For Chris:` for money,
deleting repositories or production data, rewriting production or historical
records, access changes, making things public, external messages, and
product/business decisions.

```sh
orca orchestration send --to run:run_e285f5071e94 --type question --subject 'For Chris: <one line>' --body-file FILE
```

In `FILE`, put the question in 1–2 lines, the options, your recommendation, and
whether work is blocked. Use `--type escalation --priority high` instead of
`--type question` only when work is stopped and the sender has an active
Dispatch. Without an active Dispatch (including ordinary Run-bound Main
terminals), use the same mailbox and `--type question`; say explicitly if work
is stopped. Never create a Dispatch to send owner mail or retry an ambiguous
send. Never use Orca Ask/approval dialogs, decision gates or bot chats to reach
Chris. Keep working on unaffected tasks instead of idling for Chris's reply.

Use Hestia's Orca runtime. From another runtime or if the address fails, ask your
project Main for the current route (project Mains ask Fleet Main); do not
contact Chris directly. Hestia never mails secrets: she installs them as `dev`
with mode `0600` and shares the path. Never paste secrets into mail.

### Review overrides

Follow the [two-round stop](references/review-policy.md#review-rounds-and-escalation).
If the pinned project policy explicitly delegates this decision to Main, use
the bound procedure: [Fleet's own waiver](https://github.com/cswenor/fleet/blob/main/docs/main/auto-merge.md#fleet-main-waiver)
or the [consumer Main-only waiver](references/manual-publication.md#main-only-waiver).
Otherwise, if the owner authorizes non-critical overrides and only non-critical
findings still hold the PR, Main may send Hestia a `question` with subject
`Override: OWNER/REPO#PR`, exact head, green non-review CI evidence, each
finding to waive and its backlog ref. This is a request, not approval.

Before sending, verify the live PR head. Do not send `Override:` while either
`codex-review` or `app-approval` is `queued` or `in_progress` on that head.
An initial `verdict.decision: ambiguous` is not a terminal verdict, even if
neither check is pending yet. Wait for automatic re-review on the exact head.
An ambiguous verdict is eligible only when the configured Review App’s review on that PR and head says
“ambiguous after re-review; waiting for a human” (`waitingForHuman=true`),
neither check is pending, and the other override conditions still hold.

Hestia handles any authorized override and merges as owner; builders do not
self-merge on it. After an observed merge, use ordinary `--pr` attribution
for completion and retirement. Do not request an override for missing review
evidence, real secret leakage, cross-user exposure, data loss or corruption,
broken core acceptance, or broken build/CI. Project gates and authority still bind.

## Project policy precedence

A project's own review policy, `AGENTS.md`, and committed project docs take
precedence over this generic recipe where they differ. Follow local reviewer
model routing and any stricter review, arming order or publication gates.
Use policy already in force on the PR's target branch, including the
[shared Fleet review policy](references/review-policy.md) when adopted;
a candidate's changes do not govern its own review or publication.
Project policy cannot waive independent review or green CI on the exact final
PR head. Record that SHA with the review evidence and meet any stricter evidence
requirements. A changed head requires fresh CI and normally fresh review;
only the pinned project's permitted [manual docs-only sync](references/manual-publication.md#carry-a-review-across-a-docs-only-target-sync)
can carry an accepted review forward. Follow the
[configured arming order](references/review-and-publication.md#opt-in-botnative-auto-merge-mode);
a manual-only `BASELINE-ONLY` verdict never authorizes arming.

Configuration selects the generated workflow; the pinned target must permit
the selected reviewer and arming order. Main reconciles mismatches before launching: use
`publication.release: main` when project policy requires CI, Review App approval
or other sign-off before arming. Use `none` only when the pinned policy permits
arming on the exact-head report before CI/App completion.

Project policy cannot weaken Fleet's owner-only approvals or safety invariants:
record owner consent before spending saved resets, keep secrets out of shared
artifacts, use only configured lanes and worktrees, fail closed on quota and
launch admission, and never interrupt a live lane outside Fleet's sanctioned
emergency stop procedure.

## Authority and stock-first boundary

- Main coordinates; builders implement only their assigned brief. Main confirms
  every launch; `next` is a read-only proposal, not an automatic dispatcher.
- Builders decide task-local implementation/tests. Main decides scope, public
  contracts, security posture and cross-project changes. Owner alone approves
  budget/reset spending, rollout projects/order, shared-runtime restarts and
  dispatcher mode. Record decisions on Pad before acting; unknown is not approval.
- Use stock omp skill discovery, config overlays and async commands, native Orca
  transport/reply/replay/ack, gh network/CI operations and systemd user services.
  Retain Fleet `next`, `launch`, `restart`, `reconcile`, `wait`, `watch-pr` and task
  threads: stock commands do not provide equivalent admission, overlay/thinking
  pins, exact retirement, Pad durability or whole-PR events. CI-only watches do not
  cover conflicts/reviews/closure/merge-group failure. Standalone builders cannot
  use Dispatch-only native `ask` or claim supervised `worker_done`.
- See the [Orca lifecycle audit (TASK-31)](https://github.com/cswenor/fleet/blob/main/docs/orca-feature-map.md#task-31-stock-first-lifecycle-audit-2026-11-06)
  and the [omp/gh audit (TASK-32)](https://github.com/cswenor/fleet/blob/main/docs/stock-omp-gh-audit.md).
  Recheck installed capabilities before proposing replacements; do not delete
  guards based on similar command names.

## Open the procedure before acting

At each new task or after compaction, read every reference that matches what
you are about to do. Project policy still takes precedence as described above.

| When you are… | The rule that applies | Open |
|---|---|---|
| Setting up Fleet for the first time | Pin saved resets off; use empty log bootstrap only when there is no prior Fleet state or supervisor. | [New repository](references/onboarding.md#setting-up-a-new-project) or [existing repository](references/onboarding.md#adopting-an-existing-repository) |
| Installing or updating Fleet in a project | Copy the entire Fleet skill folder and unchanged review overlay; do not overwrite project policy. | [Onboarding and discovery](references/onboarding.md) |
| Installing or proving Fleet on a Mac | CI is not actual-host acceptance; automatic retirement still requires unsupported exact proof and refuses on macOS. | [Common onboarding](references/onboarding.md) and [macOS onboarding](references/macos-onboarding.md) |
| Starting or re-arming Main's wait, recovering a delivery, or handling a `Stalled:` notice | Process the whole batch before acknowledging it; a stall notice is not authority to restart. | [Main startup and inbox](references/main-inbox.md) |
| Proposing or launching a task | Post the brief first; a proposal reserves nothing. | [Brief, propose, launch](#brief-propose-launch) and [quota and PARK](references/quota-and-park.md) |
| Opening a task, carrying a prerequisite, asking Main, or resuming after a decision | A builder stays unbound; use the canonical task thread, not a second decision channel. | [Builder execution and decisions](references/builder-threads.md) |
| Running long work, verifying a fix, steering, or responding to STOP | Bound the waits; process steering before ack. Only the sanctioned emergency stop may interrupt work. | [Builder execution and decisions](references/builder-threads.md), including [verification](references/builder-threads.md#verify-the-assigned-work) |
| Opening, reviewing, fixing, or merging a PR | Arm `watch-pr` while open; review under target policy with the stock overlay. Review and CI must cover the exact final head. | [Review, CI, and publication](references/review-and-publication.md) |
| GitHub returns 5xx or loses the PR create reply | Reconcile before any retry. | [Recover from an ambiguous PR create](references/pr-create-recovery.md) |
| Arming auto-merge, entering the queue, or pushing after arming | Follow the configured release mode. Verify disarm/dequeue before any new push. | [Opt-in bot/native auto-merge](references/review-and-publication.md#opt-in-botnative-auto-merge-mode) |
| Finishing, handing off, retiring, or proposing a shared rollout | Settle the attempt and prove completion; no readiness on inherited work, no deployment permission from merge. | [Completion, deployment and retirement](references/retirement-and-recovery.md) |
| A builder has already exited outside Fleet | Never type `/exit` into a log-mode builder by hand. Main needs recorded owner approval and fresh proof of completion and vacancy. | [Outside-exit recovery](references/retirement-and-recovery.md#builder-exited-outside-fleet) |
| Handling reserve, PARK, or saved resets | Unknown quota does not authorize PARK. Saved-reset spend needs prior recorded owner approval. | [Quota, PARK and saved resets](references/quota-and-park.md) |
| Restarting shared Orca or recovering after a restart | Builders never restart Orca; Main needs owner approval and project notice, and leaves inbox waits running. | [Orca shared-runtime restart and recovery](references/orca-restart.md) |

## Brief, propose, launch

Put one authoritative brief in one place on Pad **before** launch. Number
each acceptance point and give its test. Supply exact text as files to copy
and fixed commands instead of procedures to reconstruct. After the second
list of corrections, write one new brief that replaces all earlier text, or
start a fresh session with it. Include the [owner-contact rule](#contact):

```text
Pad-Ref: TASK-N
Goal / Why (optional): outcome and why it matters; use it to flag a better approach.
Target: one independently useful behavior, subsystem boundary, files/surface and non-goals.
Change: concrete behavior and contract.
Stock primitives: expected tools or existing paths; explain any custom replacement.
Constraints: invariants, approvals, no secrets/extra worktrees/stash.
Traps (optional): known false leads or assumptions to check.
Ownership: configured slot and task branch; no competing writer.
Observable acceptance:
1. Behavior or failure boundary — exact test command and expected result.
2. Real-surface proof — exact command and expected observation.
3. Publication — review and exact-head CI receipts.
```

Use the [scope checkpoint](references/builder-threads.md#keep-the-brief-bounded)
if a fix crosses the boundary or materially grows the diff. Contained work
does not need a separate design approval.

`fleet ... next --json` lists eligibility/slot exclusions; Main applies scope,
prose dates, budget and dependencies. It reserves nothing. Launch rechecks under
lock; unknown quota/liveness or unresolved receipts block starts. Tracked/staged
changes withhold launch; untracked files are preserved and listed in the receipt
(first 50 paths plus count) and protected by the builder prompt. Conflicting
checkouts refuse. Ordinary log-mode launch prepares a title-derived branch
from `origin/main`. It refuses published candidates, including the branch
already checked out, and reuses an existing branch only if unpublished and at
live `main`. Do not manually check out a tracking branch to bypass the refusal.
Merged names receive numeric suffixes when selecting a fresh branch. Use the
recorded [PARK resume](references/quota-and-park.md#disposable-log-mode-park)
or [merged continuation procedure](https://github.com/cswenor/fleet/blob/main/docs/design/lane-event-log.md#disposable-log-mode-retire-and-launch)
to return to the same ref after retirement. Existing branches are never reset/deleted.
The prompt and receipt name the prepared branch; primary `thread open` verifies
it against actual Git. Main does not switch a live OLD session's branch. Explicitly:

```sh
fleet --config /private/project/fleet.yml launch TASK-N --slot /path/to/lane
```

Require a fresh omp session per task, pinned to the resolved launch selection
(project default unless a plan mapping or paired one-shot override applies),
no model fallback, no auto-resume, extended context off, fixed `f200000`
compaction and fail-closed reserve. `builder.plan_models` maps the nearest
PLAN ancestor to `{model: provider/model, thinking: level}`; unmapped nearer
plans use defaults, never outer mappings. `builder.allowed_models` maps resolved
IDs to allowed thinking-level lists; the project default pair is implicitly
allowed. `launch`/`restart`/`relaunch --model ID --thinking LEVEL` requires both flags
and an allowed pair, overrides the plan for this launch only, and never rewrites
config. Main approves model/cost decisions; budget/reset approval stays owner-only.
Quota follows the selected provider; receipts, prompt headers and FRESH-READY
state model/thinking/source. Ready predicts the next selection; Main's later
launch resolves again, never inheriting the finished launch's override.
Verify actual `model_change` / `thinking_level_change` session events against
the receipt, not requested argv or launch.effective. Ambiguous receipt/input
acceptance forbids another launch; inspect launch/preparation receipts, terminal
incarnation and session first. Never bypass withheld admission or silently
change providers. Reviewer model and both publication gates remain unchanged.
