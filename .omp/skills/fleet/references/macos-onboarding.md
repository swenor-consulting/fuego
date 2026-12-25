# macOS onboarding boundary

The LaunchAgent backend and macOS CI do not replace actual-host acceptance.
Obtain owner-approved host access; never borrow a Mac merely because SSH
discovery lists it. Linux still uses systemd unchanged.
On macOS, install Python >=3.11/PyYAML, omp, gh, pad and Orca's CLI, authenticate
the tools, and use actual Mac project/lane paths. Explicit `orca:` or
`ORCA_CLI_COMMAND` wins; default discovery uses macOS `orca`, Linux `orca-ide`
(never Linux bare `orca`). The installing PATH must resolve the required tools.
Reusable zsh lanes need a supported explicit prompt such as
`PROMPT='%n@%m:%~%% '`; unknown prompts stay occupied.

macOS project supervisors require a pinned historical build; the current
log-mode project supervisor installer requires Linux systemd. On the pinned
build, use `fleet ... install-service --environment-file /absolute/private/project.env`.
Only PATH enters the plist; tokens are read
at process startup from the private file. Strict literal `KEY=value`, optional
matching outer quotes, full-line comments/blank lines; no escaping, shell
expansion/execution or multiline values. File must be owned, regular, exactly
0600 and not a final symlink; checks repeat on startup. Do not print token values.
The same literal subset works in Linux systemd files. Central also uses this
loader on macOS, plus its existing HTTP readiness.

Plist: `~/Library/LaunchAgents/fleet-owner-project.plist`; label is the Linux unit
without `.service`. Installer uses `launchctl bootstrap gui/UID`, bootouts only
that existing label on reinstall, and requires running state + positive PID.
No sudo/system daemon/domain fallback. Inspect `launchctl print gui/UID/LABEL`
privately (raw output may contain secrets). `launchctl bootout gui/UID/LABEL`
stops only the approved supervisor; no builder/Orca restart. Login is required;
state stays under XDG_STATE_HOME / ~/.local/state.

macOS automatic `fleet restart` explicitly refuses unsupported exact foreground/
argv/cwd/routing proof. Do not weaken it to ps/lsof/idle-only evidence. Main must
verify manual retirement positively and reconcile the exact receipt.
`python3 -m fleet.orca_capture` retains private Orca + allowlisted launchd metadata
but returns explicit partial process/boot evidence, null boot ID, exit 1;
missing procfs is not a crash, an empty inventory is never exit proof.
Actual-host acceptance on the pinned legacy builder release covered service
active/reinstall, status/may-start, fresh Sol-medium launch events, restart
refusal/reconciliation, partial capture and actual wake delivery. Runner CI is
not runtime proof.

Apply the [common adoption steps](onboarding.md) as well.
