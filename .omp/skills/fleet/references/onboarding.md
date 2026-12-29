# Onboard / update a project

For a new repository, start with [ship-first setup](#setting-up-a-new-project).
For an existing repository that has never run Fleet, use
[first-time adoption](#adopting-an-existing-repository). Both use the same
[Linux log-mode bootstrap](#bootstrap-log-mode). Prior legacy Fleet state or
a legacy supervisor needs the [cutover runbook and pinned legacy build](https://github.com/cswenor/fleet/blob/main/docs/main/lane-cutover.md),
not empty logs. For an existing log-mode setup, update only the vendored files
below after reviewing local differences; do not bootstrap or reinstall.
Owner chooses the project and rollout. Use a pinned Fleet source checkout.

### Inspect destinations before copying

Before any copy, inventory the whole batch: the files under
`.omp/skills/fleet/`, `.omp/unadvised-review.yml`, and any template files you
are installing. Map each source file to its exact destination and include
dotfiles. Check each existing parent component below the project root:
directories are fine, symlinks or other types stop the copy.

- For an existing destination, require a regular file, not a symlink.
  Use `cmp -s -- "$SOURCE_FILE" "$DEST_FILE"`; reuse an identical file in place.
  A difference, unreadable file or non-regular destination stops the batch
  **before any files are written**. Explicitly reconcile with the project
  maintainer, preserving local changes, then inspect again. Do not blanket-copy
  over an existing directory, even on first adoption.
- After all destinations pass, create missing parent directories and copy
  only absent files with `cp -n -- "$SOURCE_FILE" "$DEST_FILE"`. Do not run
  competing setup processes or write into the destinations during this step.

On update, never replace project policy or config via this copy procedure.
Reconcile intentional changes to vendored files in a reviewed project change.
Use `fleet.example.yml` as the reference for the private config, not as an
instruction to overwrite an existing one.

Install/update by copy, not a plugin or registry. Registry publication awaits
owner access; metadata proves neither publication nor a registry scope or
install spec. Commit the entire skill (including `references/run-review.sh`,
`references/check-review.sh` and `references/review-attr-source.sh`), unchanged
overlay and project policy. Pin the copy until explicitly updated; no symlinks
to a moving shared checkout.
Stock omp loads `<repo>/.omp/skills/<name>/SKILL.md`. Prove discovery in a fresh
session started inside the project: ask a workflow question without naming the
skill and retain its `SKILL.md` read, the routed reference read, and the answer.
File existence alone is not proof.

Install Fleet with `pipx install /path/to/fleet` (or a venv + `pip install`).
For macOS, see the [platform boundary](macos-onboarding.md); the current
log-mode service installer requires Linux.

### Check omp before starting sessions

From the project, inspect effective settings without printing unrelated config:
`omp config list --json | jq 'with_entries(select(.key == "composer.predictions" or (.key | test("^(codex|claude)Resets\\.")))) | map_values(.value)'`.
Require `composer.predictions: false` to avoid ghost drafts blocking idle wakes.
Require at least one `autoRedeem*` key per provider, all such values `no`, and
`codexResets.expirySalvage: false` where recognized. Also inspect raw settings
with `grep -n autoRedeem ~/.omp/agent/config.yml .omp/config.yml`: every configured
`autoRedeem*` must be `no`, including legacy keys absent from the current schema.
Arrange authorized corrections before starting sessions; see [saved reset policy](quota-and-park.md)
for processes still running a replaced binary.

## Adopting an existing repository

Main preserves existing GitHub, Pad and project policy; do not reseed the
repository or copy the new-project skeleton over it. Before provisioning,
verify `main` is the project's actual protected PR target and each lane will
fetch it as `origin/main`, which Fleet uses for new task branches. If the
project targets another branch, stop adoption until the project separately
approves and completes a switch to `main`; the mere existence of `main`
is not enough.

Link the checkout to its Pad workspace and identify the plan, process notes
and first eligible task. Copy the Fleet skill and overlay as above. Use the
[decision-rights template](https://github.com/cswenor/fleet/blob/main/templates/AGENTS.decision-rights.md)
for authority and bindings only; do not copy its legacy command examples
into `builder.rules_file` or other project instructions. Log mode has no
`thread reopen` or `restart`: use the generated builder prompt and the
[log-mode retirement and separate launch procedure](https://github.com/cswenor/fleet/blob/main/docs/design/lane-event-log.md#disposable-log-mode-retire-and-launch).
Have the target's `.github/review-policy.md` reference the bundled
[shared review policy](review-policy.md); record the project's threat model,
actual CI checks and publication constraints. Apply [runner and visibility
checks](#runners-and-visibility) before landing the policy and matching recipe
on `main`. Verify live required CI and use manual publication for first
adoption; do not enable a Review Bot during bootstrap.

Check [omp settings](#check-omp-before-starting-sessions), then follow the common
[bootstrap](#bootstrap-log-mode). Verify there is no prior Fleet state or
supervisor for the repository, including any previous host or state home,
before taking this path; an empty current directory is not sufficient.

## Setting up a new project

One operator (Fleet Main) sets up a project; never run two setups for the same repository at once.

Ask through [Hestia's mailbox](../SKILL.md#contact) only for the GitHub
organization, visibility and product (including any non-negotiables). Derive the repo slug and
record those answers as scope. Default everything within that scope: Main
chooses stack, integrations, deployment and scope within the plan. No
owner questionnaire or launch hold for Main-owned decisions. If later work
actually requires spending, accounts/credentials or a change to a product
non-negotiable, get that approval for the affected work only. This is not
permission for paid resources, a shared-runtime restart or a cross-project rollout.

1. **Seed Pad and instructions before any project agent session.** Bootstrap
   the project's Pad workspace with a plan, process lessons and an actionable
   first task; set `workspace` in the repo's `.pad.toml`. Install Fleet from the
   pinned source checkout as above. Render
   [`templates/new-project`](../templates/new-project/) in private scratch
   before any template copy. Fill the `{{…}}` bindings: project
   slug, Pad workspace, private Fleet config path, plan/lessons refs and CI
   check names. Main writes `docs/design-brief.md` from the product answer,
   naming its non-negotiables and choosing the stack, toolchain and verification.
   From the same product description, Main fills the **Threat model** in
   [`.github/review-policy.md`](../templates/new-project/.github/review-policy.md)
   before seeding `main`: name the actors, protected assets and trust boundaries,
   trusted infrastructure, and out-of-scope compromises. Do not copy another
   project's assumptions or leave any of the three bindings unfilled. Main owns
   the declaration; a review-policy edit needs an owner `Gate:` only if it
   changes a non-negotiable. Use the
   [destination preflight and copy procedure](#inspect-destinations-before-copying)
   for the rendered templates, skill and unchanged overlay. Keep the root
   instructions, OMP router and separate decision-rights doc. Before **any**
   agent session (even a discovery probe),
   verify the checked-in `.omp/config.yml` pins `autoRedeem`, `autoRedeem5h`,
   `autoRedeemWeekly` and `autoRedeemFable` to quoted `'no'` for both
   `codexResets` and `claudeResets`, and `codexResets.expirySalvage: false`.
   [Check effective settings and raw legacy keys](#check-omp-before-starting-sessions);
   do not start if an override can spend.
2. **Seed GitHub.** Create the repo in the confirmed organization and
   visibility, with `main` and the rendered policy as the target.
   Apply [runner and visibility checks](#runners-and-visibility). Bring up CI
   with the real stack build/test
   commands; no speculative keyword greps. For a docs-only seed with no
   stack yet, check committed changes for whitespace, not a pretend build.
   On PRs check out the PR head (`github.event.pull_request.head.sha` in
   GitHub Actions) with full history and set `CI_BASE` to the PR's base SHA
   (`github.event.pull_request.base.sha`). Run
   `git diff --check "${CI_BASE:?missing PR base SHA}"...HEAD`; a missing
   or unfetched base fails CI. On `main` pushes check the committed tree with
   `git diff --check "$(git hash-object -t tree /dev/null)" HEAD`.
   Protect `main` with squash-only PRs, strict required CI
   using the actual check producer, and no force push, deletion or bypass.
   Verify the live rules and check names. Default to manual publication:
   independent review, required CI and exact-head Main GO; no Review Bot
   or automatic arming. Apply the concrete blocking bar in the
   [review policy template](../templates/new-project/.github/review-policy.md#merge-criteria).
   Keep advisory findings out of the publication gate. Required checks and
   product non-negotiables still apply.
3. Continue to [bootstrap log mode](#bootstrap-log-mode).

### Runners and visibility

Recheck repository visibility just before rules land on `main`. Treat it as
current state, not a promise that a project stays private. Keep public-repo
access off on private runner groups and use GitHub-hosted runners for public
repos. A fork PR can supply its own workflow, so only runner group settings,
not workflow conditions, keep forks off private runners. Ask for workflow-run
approval for all outside contributors.

If a CI or release host lacks the project's build toolchain, specify in the
review policy what build/test evidence replaces the checks that cannot run
there. Keep all required publication checks.

## Bootstrap log mode

One Main, one private config, a repository with no prior Fleet state or
supervisor, and an unused systemd unit name. This is first installation, not
cutover or recovery. Do not start a state writer during bootstrap.

1. **Register two lanes.** Use the stock Orca CLI guide. Reuse an existing Orca
   repo registration, or register with `orca repo add --path "$ROOT" --json`.
   From the dedicated Main shell, create and bind one project Run with
   `orca orchestration run-create --objective "$PRODUCT" --json`, or reuse the
   intended project's Run and bind it there with `orca orchestration run-use --id "$RUN" --json`.
   Use observed IDs. Create two fresh, dedicated Fleet lane worktrees, distinct
   from all existing worktrees, each with
   `orca worktree create --repo "id:$REPO_ID" --no-parent --name "$LANE" --json`
   and no agent. Inspect the worktree roster before creation and use unused
   names and destinations. If a destination already exists, stop; do not
   enroll, switch, clean or otherwise touch any existing worktree. A pane-free
   worktree can still contain unpushed commits on a task branch.
   Record only the two new paths as `builder.slots`. Keep the Main shell.
   `orca worktree create` opens one shell per lane; close only those shells
   after proving they are unused, Run-unbound and have no child or jobs, using
   `orca terminal close --terminal HANDLE --json`. Require complete
   `orca worktree list --repo "id:$REPO_ID" --json` and
   `orca terminal list --limit 1000 --json` inventories showing one exact
   registration and no panes in each lane. Preserve existing work; never stash
   changes or close an occupied or unknown pane to make a lane pass.
2. **Configure and seed empty lane history.** Fill the sample's repository,
   root, Pad workspace/status mapping, Orca repo ID, Main terminal and Run,
   disk/quota and two lane paths. Set `lane_log: log`, `publication.mode: manual`,
   `builder.max: 2`, and `builder.rules_file` to the project's instructions.
   Keep the default Sol medium builder. If allowing Claude launches, set
   `builder.allowed_models.anthropic/claude-opus-5-6` to `[high]`.
   Set `builder.footer: ''` explicitly
   to keep only generated log-mode directions; omitting it selects legacy
   footer text. Omit `hooks.event`. Keep the absolute
   `CONFIG` outside Git, mode 0600, with no credentials. Use the same config
   for Main, builders and supervisor.
   Seed from an **empty** private scratch directory on the same host. Run
   from the pinned Fleet source checkout in the setup shell, not a subprocess.
   If `python3` on `PATH` is not the interpreter for that install, set
   `FLEET_PYTHON` to its absolute path:

   ```bash
   umask 077
   [ -n "${XDG_STATE_HOME:-}" ] || unset XDG_STATE_HOME
   FLEET_PYTHON=${FLEET_PYTHON:-python3}
    STATE=$("$FLEET_PYTHON" -c 'import sys
   from fleet.config import load
   print(load(sys.argv[1], require_orca=False)["_state"])' "$CONFIG") &&
    mkdir -m 0700 -p "$(dirname "$STATE")" &&
    "$FLEET_PYTHON" -c 'from pathlib import Path
   import sys
   dest = Path(sys.argv[1])
   if any(p.name.casefold() == dest.name.casefold() for p in dest.parent.iterdir()):
       sys.exit("Fleet state name already exists; stop and follow Repository name reuse")' "$STATE" &&
    mkdir -m 0700 "$STATE" &&
    SCRATCH=$(mktemp -d) &&
    "$FLEET_PYTHON" -c 'import json, sys
   from fleet.config import load
   from fleet.lane_import import import_legacy
   c = load(sys.argv[1], require_orca=False)
   rows = import_legacy(c, sys.argv[2])
   print(json.dumps(rows, indent=2))
   sys.exit(not rows or any(r != {"phase": "FREE", "seq": 1} for r in rows.values()))' \
     "$CONFIG" "$SCRATCH" &&
   install -m 0600 "$SCRATCH"/slot-*.jsonl "$SCRATCH"/slot-*.lock "$STATE/"
   ```

   Fleet resolves the destination from `CONFIG`; the bootstrap unsets an
   exported-empty `XDG_STATE_HOME` to use `~/.local/state`.
   Keep that setting (unset, or the same absolute override) for later Fleet
   commands and the supervisor. Do not normalize the environment of an existing
   project as part of this bootstrap.
   Reject any existing exact or case-only state name, even a dangling symlink;
   follow [Repository name reuse](https://github.com/cswenor/fleet/blob/main/docs/main/installation.md#repository-name-reuse)
   instead of seeding. The final `mkdir` also refuses an exact path that
   appeared after the check. Verify both log/lock pairs; stop on partial setup
   and reconcile before starting a writer.
3. **Verify vacancy and activate the new supervisor.** Run
   `fleet --config "$CONFIG" status --json`. Require both `.lane_log.lanes[]`
   to be `FREE` at sequence 1, no lane errors, and
   `.lane_log.lane_capacity_available == true`. File-only FREE is not enough.
   The invoking shell and systemd user manager must resolve the same
   `XDG_CONFIG_HOME` and `XDG_STATE_HOME`; the service pins the verified state root.
   Stop if the unit already exists; do not overwrite it or assume it needs migration.
   For an unused unit on Linux systemd 255 or later, run
   `fleet --config "$CONFIG" install-service`. Central is off by default; if
   approved, use [Connect project supervisors](https://github.com/cswenor/fleet/blob/main/README.md#connect-project-supervisors)
   for the token-file install variant and verify receipt after enabling pushes.
   Require an active unit and a fresh `snapshot.json` for the configured
   repository in the pinned state directory before starting Main.
4. **Start Main in its bound terminal.** Run omp at the project root with
   `--model anthropic/claude-opus-5-6 --thinking xhigh`; do not use agy as
   orchestrator. Retain the actual startup model/effort and prove the installed
   skill is discovered as above. Main uses native inbox waits; the `builder`
   selection includes [supervisor stall notices](main-inbox.md#main-startup-and-waiting).
   Builders arm `watch-pr` for PR transitions, not supervisor PR relays.
   Main confirms each `fleet launch` only after normal admission
   and watch-readiness checks pass; no further owner setup decision is needed
   for eligible work within the plan.
