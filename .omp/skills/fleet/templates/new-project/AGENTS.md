# {{PROJECT}} agent guidance

These instructions apply to every coding agent in this repository. Open the matching routes in [.omp/AGENTS.md](.omp/AGENTS.md) before acting.

## Project context

- Read [the design brief](docs/design-brief.md) for what the product does, who uses it, the plan and the owner's non-negotiables. Never weaken a non-negotiable to ship another change.
- Run commands from the worktree root with the toolchain recorded in the design brief. Work only in a configured Fleet lane; never implement on `main`. Preserve unrelated changes and untracked files.
- Pad owns scope and status. Orca owns worktrees and visible checkpoints. GitHub owns PRs, CI and merge history. Read the task, parent, dependencies and comments before planning.
- Read [decision rights](docs/decision-rights.md) before escalating. Record the project's threat model in the [review policy](.github/review-policy.md); apply the pinned target's model during review.

## Must-merge-before dependencies

If task A must merge before task B proceeds, record `pad --workspace {{PAD_WORKSPACE}} item block A B` and comment with the exact prerequisite PR/task and condition that clears it. Resolve PR numbers to Pad refs first. Check `item deps B` against live task comments at startup and handoff. On clearance, run `item unblock A B` and record why. A prose wait, status or priority is not a dependency; do not link preferences or historical waits.

## Architecture

Give each rule, invariant and boundary one owner. Keep deterministic decisions in domain code; put storage, transport, external integrations and clocks at adapters. Validate external input at ingress. Prefer the smallest design with a real consumer and remove obsolete paths at cutover.

## Implementation

Read the current owners of affected behavior. State the observable outcome, exclusions and verification path. Reproduce bugs once; migrate all consumers of changed contracts. Use existing conventions. Update the Orca checkpoint at meaningful state changes; keep durable evidence on Pad.

## Verification

Run the narrow checks and exercise the real changed surface. Re-run the failing case after a bug fix. CI runs the stack's real build and tests, not speculative keyword greps. Keep each product guarantee in a test that would fail if behavior regressed; see [test guarantee ownership](.omp/AGENTS.md#test-guarantee-ownership).

## Review and delivery

Use the [project's review policy](.github/review-policy.md) and the [pinned Fleet procedure](.omp/skills/fleet/references/review-and-publication.md). Include the Pad ref, outcome, verification actually run and open decisions on each PR. Default to manual squash merge by the builder only after independent review, required green CI and Main GO on the exact final head. No admin bypass; never claim checks, approval or merge you did not observe. Apply [Bias to shipping](docs/decision-rights.md#bias-to-shipping) without weakening those gates.
