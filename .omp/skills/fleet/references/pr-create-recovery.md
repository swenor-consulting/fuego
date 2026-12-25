# Recover from an ambiguous PR create

A create that returns a 5xx or loses its reply may still have opened a PR.
Look up the exact source repository and branch in **all** PR states before
retrying. Do not filter by base: a PR may have been retargeted. Adopt a matching
open PR after verifying its target and head SHA; stop and reconcile any closed,
mismatched or unreadable result.

An empty lookup is not proof the first request has settled. Give Main the
request ID and do not retry while the original request could still create a
PR. Once Main has evidence the write cannot still take effect (for example,
GitHub confirms it did not commit and will not resume), repeat the all-state
lookup immediately before one coordinated retry. If it
still finds no PR, retry on the same pushed branch. For a branch in the target
GitHub.com repository (`repo` is `OWNER/REPO`), this REST draft request created
[Fleet #252](https://github.com/cswenor/fleet/pull/252):

```sh
gh api --hostname github.com --method POST "repos/$repo/pulls" \
  -f "head=$branch" -f "base=$base" -f "title=$title" \
  -f "body=Pad-Ref: $ref" -F draft=true
```

Verify the returned PR's source and target repositories, branches and head
SHA and arm the PR watch. Add the full description with `gh pr edit` and use
`gh pr ready` when publication policy permits. If the retry is ambiguous or
GitHub reports a duplicate, reconcile and report the request IDs to Main
without another create. This does not change the
[review, CI or release gates](review-and-publication.md).
