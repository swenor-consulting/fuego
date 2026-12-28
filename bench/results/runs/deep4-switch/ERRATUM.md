# DeepSeek benchmark erratum (2026-12-27)

The [results registry](../../v1.json) listed `DeepSeek-V4.1-Flash-1214` as the
model card starting on 2026-12-24. The card was corrected on 2026-12-27 to
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518).
That is the checkpoint for both historical switch and ring results. The
registry now links to 1214 for the later single-user Thinking Off switch
result; this does not change the checkpoint for the historical ring result.

The published runs on 2026-12-24 and 2026-12-25 used the only DeepSeek pack
that existed for Fuego. Its backbone weight files were written on 2026-12-23
and have not changed since. The Engram repair on 2026-12-27 added the small
Engram files and updated the index without rewriting the backbone weights.
On 2026-12-27 the operator compared 35 of the pack's tensors byte by byte with
both official releases: all match 1017, none match 1214. The Engram tables
and draft layers are from 1017 as well. The official 1214 checkpoint was not
on any of the DGX Sparks before 2026-12-27.
No build log for the pack was kept, and the pack did not identify its release.

The [original evaluation](eval.json) and its registry entry at the time
recorded `weights_revision` as `1589ebaad349c28fa53ee02584ff0b48c1728522` (1214).
The raw record, its metadata, and its checksum are kept unchanged on purpose.
The engine did not load the Engram tables because the pack index did not list
them, although it reported Engram as enabled. This was fixed in
[PR #29](https://github.com/swenor-consulting/fuego/pull/29). No measured values
changed. At the time of this erratum, DeepSeek was `tuning` pending a new run.

The published runs used a second MXFP4 copy of the dense weights and branched
drafts. [PR #33](https://github.com/swenor-consulting/fuego/pull/33) removed
that copy and made linear drafts the default. The newer engine can produce
different answers and decoded about 19% slower in the paired benchmark
(105.4 to 85.1 tok/s). The published numbers describe the historical builds,
not current `main`.
