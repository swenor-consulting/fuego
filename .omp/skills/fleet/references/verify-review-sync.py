"""Prove Git equivalence for a manual review carry; never authorize publication."""

import argparse
import json
import os
import re
import subprocess
import sys


# Restrict automatic classification to plain Markdown. Main additionally checks
# the actual purpose of each document and supplies project-specific policy paths.
EXCLUDED = re.compile(
    rb'(?:^|[/_.-])(?:agents?|claude|copilot|instructions?|polic(?:y|ies)|review\w*|fleet|'
    rb'tests?|ci|configs?|workflows?|runbooks?|governance|decision-rights)(?:$|[/_.-])'
)


def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args])


def raw_diff(old, new):
    return git('diff-tree', '--raw', '--no-commit-id', '--no-abbrev', '--no-renames',
               '--ignore-submodules=none', '-r', '-z', old, new, '--')


def doc_paths(delta, protected):
    fields = iter(delta.split(b'\0')[:-1])
    for metadata, path in zip(fields, fields, strict=True):
        old_mode, new_mode, _, _, _ = metadata[1:].split()
        name = path.lower()
        if (not name.endswith(b'.md') or any(part.startswith(b'.') for part in name.split(b'/'))
                or EXCLUDED.search(name)
                or any(name == p or name.startswith(p + b'/') for p in protected)
                or not {old_mode, new_mode} <= {b'000000', b'100644'}):
            raise ValueError(f'target touched a path outside eligible documentation: {os.fsdecode(path)!r}')
        yield path


def verify(h1, t1, h2, t2, protected):
    if git('rev-parse', '--is-shallow-repository').strip() != b'false':
        raise ValueError('full Git history is required')
    for oid in (h1, t1, h2, t2):
        if git('cat-file', '-t', oid).strip() != b'commit':
            raise ValueError(f'not a commit: {oid}')
    if h1 == h2 or t1 == t2:
        raise ValueError('both head and target must advance')
    git('merge-base', '--is-ancestor', t1, t2)
    if git('merge-base', '--all', h1, t2).split() != [t1.encode()]:
        raise ValueError('the reviewed target must be the sole merge base of the sync')
    if git('rev-list', '--parents', '-1', h2).decode().split() != [h2, h1, t2]:
        raise ValueError('new head is not a two-parent target merge directly onto the reviewed head')

    paths = set()
    for line in git('rev-list', '--parents', f'{t1}..{t2}').decode().splitlines():
        commit, *parents = line.split()
        if not parents:
            raise ValueError(f'target introduced an unrelated root: {commit}')
        # A first-parent comparison can hide a code revert relative to a
        # second parent that is already on target (and a later restoration).
        for parent in parents:
            paths.update(doc_paths(raw_diff(parent, commit), protected))
    target_delta = raw_diff(t1, t2)
    pr_delta = raw_diff(t1, h1)
    if not paths or not pr_delta:
        raise ValueError('expected nonempty reviewed PR and target documentation history')
    # Compare both sides of the merge. Raw deltas include the complete before
    # and after blob IDs and modes; matching both forbids overlap and merge edits.
    if pr_delta != raw_diff(t2, h2) or target_delta != raw_diff(h1, h2):
        raise ValueError('sync changed the reviewed PR delta or did not exactly incorporate the target delta')

    # Disjoint path deltas can still conflict when Git detects a directory
    # rename. Use Git's stock rename settings, including the default limit
    # (7000), so a local merge.renameLimit or diff.renameLimit cannot hide it.
    try:
        remerged_tree = git('-c', 'merge.renames=true', '-c', 'merge.directoryRenames=conflict',
                            '-c', 'merge.renameLimit=7000',
                            'merge-tree', '--write-tree', '--no-messages', h1, t2).strip()
    except subprocess.CalledProcessError as error:
        if error.returncode == 1:
            raise ValueError('stock remerge of the reviewed head and new target conflicts') from error
        raise
    if remerged_tree != git('rev-parse', '--verify', f'{h2}^{{tree}}').strip():
        raise ValueError('stock remerge tree does not match the final head tree')
    return sorted(map(os.fsdecode, paths))


def full_oid(value):
    if not re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', value):
        raise argparse.ArgumentTypeError('expected a full lowercase commit ID')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reviewed_head', 'reviewed_target', 'final_head', 'final_target'):
        parser.add_argument(name, type=full_oid)
    parser.add_argument('--policy-path', action='append', default=[], metavar='PATH',
                        help='additional repo-relative project policy file or directory; repeat as needed')
    args = parser.parse_args()
    evidence = vars(args).copy()
    protected = [os.fsencode(p.rstrip('/')).lower() for p in evidence.pop('policy_path')]
    try:
        if any(set(p.split(b'/')) & {b'', b'.', b'..'} for p in protected):
            raise ValueError('policy paths must be repo-relative')
        evidence['target_docs'] = verify(
            args.reviewed_head, args.reviewed_target, args.final_head, args.final_target, protected
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f'Withhold review carry: {error}')
    print(json.dumps(evidence, sort_keys=True))


if __name__ == '__main__':
    main()
