# DeepSeek benchmark erratum (2026-12-27)

The [results registry](../../v1.json) listed `DeepSeek-V4.1-Flash-1214` as the
model card starting on 2026-12-24. The card now points to
[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518).

The published runs on 2026-12-24 and 2026-12-25 used the only DeepSeek pack
that existed for Fuego. Its files were written on 2026-12-23 and have not
changed since. On 2026-12-27 the operator compared 35 of its tensors byte by
byte with both official releases: all match 1017, none match 1214. The Engram
tables and draft layers are from 1017 as well. The official 1214 checkpoint
was not on any of the machines before 2026-12-27.
No build log for the pack was kept, and the pack did not identify its release.

The [original evaluation](eval.json) and its registry entry still record
`weights_revision` as `1589ebaad349c28fa53ee02584ff0b48c1728522` (1214). The raw
record, its copied metadata, and its checksum are kept unchanged on purpose.
The engine did not load the Engram tables because the pack index did not list
them, although it reported Engram as enabled. This was fixed in
[PR #29](https://github.com/swenor-consulting/fuego/pull/29). No measured values
changed. DeepSeek remains `tuning` until it is benchmarked again.
