# Publication: two independent gates

Open a small PR with Pad ref and runtime evidence. Keep `watch-pr` armed
asynchronously until merge or closure. Follow your project runbook for watch
events, re-arming and steering; a CI-only watch is not a substitute.
[Fleet's watch runbook](https://github.com/cswenor/fleet/blob/main/docs/MAIN.md#waiting-and-inboxes)
describes the stock behavior.

### Run and check independent review

Use this route only when the [pinned policy](review-policy.md#choose-the-independent-reviewer)
requires local independent review. Projects using only the Review App skip it.
Use Bash, Git 2.41+, jq, gh, stock omp and system `iconv` on Linux or macOS;
no Python runner.

Set `REVIEW_REPO` from Fleet config or the intended GitHub.com PR, `PR_NUMBER`
from that PR, and `REVIEW_TARGET_BRANCH` from project policy or Main, **not**
from PR metadata. From the repository root, save tools privately from that
authorized GitHub target. Do not copy a shell block, use candidate tools or
substitute `baseRefOid` for the live tip.

```bash
review_refs=.omp/skills/fleet/references
review_tools=$(mktemp -d)
pinned_review_tool() {
  GH_HOST=github.com gh api --hostname github.com --method GET \
    -H 'Accept: application/vnd.github.raw+json' \
    "repos/$REVIEW_REPO/contents/$review_refs/$1" -f ref="$REVIEW_TARGET_BRANCH" \
    > "$review_tools/$1"
}
```

The builder saves `run-review.sh` via `pinned_review_tool run-review.sh` (stop
if download fails) and runs it asynchronously from the PR checkout:

```bash
bash "$review_tools/run-review.sh" "$PR_NUMBER" "$REVIEW_REPO" "$REVIEW_TARGET_BRANCH" "$brief_file"
```

Omit `"$brief_file"` only when the brief has no context. Include all current
brief invariants and non-goals, not a recommended verdict, exclusions or old
draft. The runner checks the actual PR and origin, refuses URL rewrites and
requires its own exact bytes on the fetched target tip. It uses that target's
overlay and policy, a raw Git tree and a patch using fixed Git diff settings
and the target's attributes. The [pinned helper](review-attr-source.sh) renders changed
attributes as text, warns about target BOMs and refuses candidate BOMs.
Keep the printed private `REVIEW_DIR` path; no secret or raw log goes on Pad or GitHub.

The default policy bundle includes the shared policy, `AGENTS.md`,
`.omp/AGENTS.md`, `.github/review-policy.md` and the two publication references.
Pin extra files on the target in `.omp/review-policy-paths`, one repository-relative
path per line (`#` starts a comment line). A missing or non-regular listed
file refuses review. The old `REVIEW_POLICY_PATHS` variable no longer counts.

Main saves `check-review.sh` via `pinned_review_tool check-review.sh` and runs it
on the same review host, from the repository with both recorded Git commits
available. Use the runner's printed `REVIEW_DIR`, the PR number Main was asked
to check, and the repository and target branch from Main's own project config
and policy, not from the packet. If the head is missing locally, fetch the PR
from the verified GitHub.com repository before checking.

```bash
bash "$review_tools/check-review.sh" "$REVIEW_DIR" "$PR_NUMBER" "$REVIEW_REPO" "$REVIEW_TARGET_BRANCH"
```

Require exit zero, an eligible verdict, and matching PR, target, head and
session. The checker verifies the pinned packet, exact prompt, Sol medium
without fallback, reviewer exit, embedded policy, complete patch and listed skill
reads, at least one pinned head file read or grep match, and live target/head.
Read mode is not a criterion: each numbered line must match both the file and
the text delivered to the reviewer. Use `:raw` to avoid shortening long lines;
the checker names unproved ranges. Read every listed `code-review` and
`intended-vs-implemented` SKILL.md in full, even for source-only changes:
a contract can live in source code alone. Open the listed code-review references
needed by the selected review dimensions; the checker does not verify reference
reads. Unlisted skills fall back to the bundled policy.

The last stdout line is the verified verdict. Exit 0 verifies a genuine verdict,
not its eligibility. The shared policy does not permit `BASELINE-ONLY` by itself;
the pinned project's policy decides whether it is eligible (My Palate and the bot
repository permit it under their conditions). The checker verifies that the
verdict is genuine, not that it is eligible.
Exit 3 means a genuine `WITHHOLD` that blocks publication.
Exit 1 is refusal with no verdict line. Hand-run reviews and old receipts
do not qualify after adoption; inspect for diagnosis and rerun to qualify.

Main uses the printed manual checks for brief and threat-model fit,
coverage, findings and exact-head CI. The binary-summary list shows both
patch labels (`/dev/null` for an absent side). Distinguish real binaries
from text: verify deleted text on the pinned base and require a text diff
for other text changes. A summary or failed call alone does not refuse.
The head-file report lists every file opened with `read`, then the count and
first ten files matched only by `grep`. The other-runs list shows sibling folders
for the same repo (ignoring case), PR and head, with directory modification time
(UTC), exit state and any readable verdict. It cannot
see runs on other hosts, under other temporary directories, or in deleted folders.
Retry the same review on the same head only if it ended without a verdict, and tell Main.
The overlay and tool flags disable discovery, fallback, advisors and delegation;
they are not an OS sandbox. Do not resume or override the run. A changed brief
requires fresh review even without a new head.

### Apply both publication gates

1. Apply the pinned verdict rules, configured allowlist, findings and round cap
   in the [review policy](review-policy.md). `WITHHOLD` is not an accepted
   verdict; a [Main-only waiver](manual-publication.md#main-only-waiver) is a
   separate manual route. Missing evidence always blocks. Manual-only verdicts
   never authorize arming.
2. Require green GitHub CI on the **same final head**. Record session ID, PR,
   branch and target commit, review base/head, findings and CI URL on Pad/PR.
   If the target moved, bring the branch up to date and rerun CI and review
   unless the pinned policy permits a [verified manual review carry](manual-publication.md#carry-a-review-across-a-docs-only-target-sync).

In `publication.mode: manual`, follow the [guarded manual merge](manual-publication.md)
after both gates and any Main GO.

### Opt-in bot/native auto-merge mode

In `auto_merge`, never merge directly or via `--admin`, or touch
`publication.hold_label` (default `hold`). `publication.release` is `main`
(default) or `none`, ignored in manual mode. An explicit `review.accepted_verdicts`
requires a local verdict allowed by that list and pinned policy. Otherwise cite
the pinned policy explicitly adopting `publication.review_app` as sole reviewer
(no local review, verdict or session ID); withhold if missing or unclear.

- `main`: send `thread report REF --kind release_ready --pr N --head FULL_SHA
  "evidence"` after exact-head required CI and App approval (or local verdict
  and green CI if configured). Await **RELEASE**. Main matches source-bound
  review to the live target tip and policy, verifies required CI and the App's
  check and APPROVE on that head, and rules out hold/draft/Gate vetoes. Withhold
  for missing, stale, dismissed or wrong-App evidence.
- `none`: post the local verdict if configured, then report before CI/App
  completion. Otherwise wait for both on the exact head unless pinned policy
  permits earlier arming explicitly. Main verifies head, review path, timing
  and vetoes. Request arming, not RELEASE. GitHub enforces merge gates.

Arm only via `fleet --config CONFIG review-bot arm N --head FULL_SHA` against
`REVIEW_REPO`. Operator gh auth verifies protection and bypass visibility;
the separate Builder App arms with the configured merge method. Under `none`,
Main runs it; never give builders operator credentials. Unknown protection
blocks launch/arming. Record observed actor and PR/head on Pad, plus RELEASE
for `main`; an unknown actor is not proof. Before **any push after arming**,
disarm/dequeue and verify removal or do not push. Repeat the sequence only for
a publication candidate, never PARK/WIP. Keep `watch-pr` armed through merge or
closure; arming and queue entry never prove completion or retirement.

The optional generic [Fleet Review Bot](https://github.com/cswenor/fleet-review-bot)
publishes `codex-review`, exact-head reviews and the App-owned `app-approval`
check, which enforces Review App approval and hold/draft/Gate boxes on PR and
synthetic queue heads. Require `app-approval` bound to the Review App, project CI
bound to its producer and visibly no bypass. Outside native queue mode also require
App-bound `codex-review`; queue mode omits it because it is not published on synthetic
heads and exact-head App APPROVE already requires passing review. Required CI must
trigger on `merge_group`; `ruleset --dry-run` gives best-effort readable-workflow warnings.

`publication.strict_required_checks` defaults to `true` (require up-to-date branches).
`false` plans non-strict checks and accepts either explicit live setting. With
live strictness off and no native queue, stale-base PRs can merge with green
head-only CI; Review App approval still must match the exact head.
[Quiesce arming and approve deploy before edits](https://github.com/cswenor/fleet/blob/main/docs/main/auto-merge.md#opt-in-native-auto-merge-publication).

Enable `review_bot.ruleset.merge_queue: true` or a queue-parameter mapping for native
queue publication; defaults ALLGREEN/build5/merge5/min1/wait0/timeout120, with the
merge method from `publication.merge_method`. Dry-run exposes effective values;
live protection must match. See the [Main runbook](https://github.com/cswenor/fleet/blob/main/docs/MAIN.md#native-merge-queue)
for API ranges.
Main rollback disarms/dequeues with verified removal, sets false and reviews/reapplies
the ruleset, restoring `codex-review`. Only the selected Fleet-owned ruleset is migrated.
Plan human approval count 0:
the read-only Review App's APPROVE does not satisfy GitHub's ordinary count;
`app-approval` is the exact-head approval authority.
The generic Actions `merge-gate` is hold-only, not bot-approval authority.
Use the [Review Bot runbook](https://github.com/cswenor/fleet/blob/main/docs/main/review-bot.md#review-bot-apps-pins-and-live-protection).
Log-mode init bootstraps only; after verifying live protection and the hold
label, authorized operators edit private publication policy. Never switch to
legacy to activate publication. Pinning and rollout need separate approval.
Owner/Main stop publication with hold, then disarm/dequeue and verify removal.
Builders never change hold. Asynchronous checks cannot undo a completed merge.

Watch semantic hold/draft, armed/disarmed and queue entry/exit events; unknown
queue evidence is not exit. Review commit IDs and App metadata must match the
current head/configured App for merge eligibility and before Main releases.
A review matching the current head remains current regardless of App identity;
that does not establish configured App authority. An older APPROVED head X
carried as the first parent of a two-parent current head, with its other parent
proven an ancestor of the base, is displayed only as **unverified carrier of
reviewed head X**. It is never exact-head approval or release eligibility.
Do not claim a clean merge without remerge-diff proof.
CI and merge-group failures remain visible while held. Completion guards use
actual task-linked merged PRs, independent of merger identity.
