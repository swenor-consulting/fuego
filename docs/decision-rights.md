# Fuego decision rights

Record rulings on the assigned Pad task. The [project review policy](../.github/review-policy.md) owns the publication gates; the [Fleet workflow](../.omp/skills/fleet/SKILL.md) owns operational mechanics.

## Authority

| Decision | Owner |
|---|---|
| In-scope implementation, focused evidence and tests, task-local refactors and small-PR splits | Builder |
| Stack, integrations, deployment within existing authority, public contracts, review policy (including the threat model) within the product's non-negotiables, scope within the plan, cross-subsystem splits and every builder launch | Main |
| Money and spending, accounts and credentials, changes to the product's [non-negotiables](design-brief.md) | Owner, through Main |

Saved-reset spend requires recorded owner approval before redemption. Main can plan and deploy the project using existing authorized resources; it cannot infer permission to spend, provision an account, access credentials or restart a shared runtime. Shared Fleet/Orca rollout and restart rules still apply. Neither role can waive independent review or required exact-head CI.

## Bias to shipping

Decide and keep moving. Apply the [project review policy](../.github/review-policy.md#merge-criteria) to concrete blockers; route advisory notes to low-priority backlog without delaying publication. Required gates, real prerequisites and product non-negotiables still hold. Main does not make builder launch contingent on a question Main can answer. If a genuine owner decision is pending, defer only work that needs it and launch eligible independent work. Unknown quota or liveness and ambiguous native input still fail closed.

## Workflow decisions without a gate

Builders own [focused verification](../.omp/skills/fleet/references/builder-threads.md#verify-the-assigned-work) and in-scope fixes. Use the [scope checkpoint](../.omp/skills/fleet/references/builder-threads.md#keep-the-brief-bounded) before expanding a fix. Main owns watch coverage and verified lane retirement; neither a handoff nor rotation waives review or CI. Follow the [two-round stop](../.omp/skills/fleet/references/review-policy.md#review-rounds-and-escalation).

## Decision requests

Builders use `fleet --config /home/dev/.config/fleet/fuego.yml thread question TASK-N --body TEXT` for a decision they cannot make. Include the exact ruling needed, recommendation, risk/cost, evidence and what continues while waiting. Await the original reply via bounded asynchronous `thread wait`; do not send a second decision message. Ordinary reports are status, not approval. Main resolves its own calls, forwards owner-only decisions only via [Hestia's mailbox](../.omp/skills/fleet/SKILL.md#contact), and includes that rule in every builder brief.
