# Driver failures and captain freezes

The 10–11 December integration incidents had three mechanical causes: full-command
process lookups matched their own waiting shells; a trailing echo hid a refused
check; a timed freeze both expired under a live captain and outlived a stalled one.

## Shell commands

drive-loop.sh checks shell drivers before claiming the driver slot and prepares
them through scripts/checked_command.py (both paths are under
skills/campaign-orchestration/). The helper refuses pgrep -f / --full inside shell
loops. Wait on a known PID or a result file instead. Bash and Zsh drivers run with
errexit and pipefail; sh runs with errexit. An unhandled failed check therefore
survives a trailing log command. Explicitly handled failures (if, or an intentional
conditional) retain shell semantics.

Use the helper directly for a foreground shell step:

    python3 skills/campaign-orchestration/scripts/checked_command.py bash -c 'check-command; echo finished'

Pass shell script drivers as bash script.sh (or the matching shell). The helper
inspects shell argv and script text; it is not a general shell parser or a sandbox,
and cannot enforce status handling inside Python, a separately launched nested
shell, a script that explicitly disables errexit, or an opaque executable.
driver.cmd retains the original argv, so keeper restarts do not accumulate wrappers.

## Captain freezes

Take the integration lease before setting the same owner's captain freeze.
A live matching lease and PID keep the freeze effective even after its timer
lapses. A captain freeze ends once the lease has lapsed and there has been no
repository commit or registered captain transcript activity for an hour. The
lease's expiry and freeze creation are also activity boundaries. New freezes
retain their lease expiry and session ID so an absent/replaced lease cannot turn
a captain baton into a six-hour unconditional hold.

An explicit timed freeze without a matching captain lease keeps its existing
duration. Clearing a freeze still ends it immediately. These changes do not
authorize another writer to bypass an active integration lease.
