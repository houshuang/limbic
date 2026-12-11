"""Driver shell admission and fail-fast execution, not a general shell sandbox."""
from pathlib import Path
import os
import shlex
import sys


def refuse_process_wait(source):
    """Reject full-command pgrep within shell loops: its own argv matches."""
    lexer = shlex.shlex(source, posix=True, punctuation_chars=True)
    lexer.whitespace = ' \t\r'  # keep command boundaries, including newlines
    tokens = list(lexer)
    loops = 0
    for index, token in enumerate(tokens):
        if token in ('while', 'until', 'for', 'select'):
            loops += 1
        elif token == 'done':
            loops = max(0, loops - 1)
        elif loops and Path(token).name == 'pgrep':
            for arg in tokens[index + 1:]:
                if arg == '\n' or arg in (';', '&&', '||', '|', ')', '&'):
                    break
                if arg == '--full' or (arg.startswith('-') and not arg.startswith('--') and 'f' in arg):
                    raise ValueError('refused pgrep -f wait loop: shell argv can match itself; wait on a PID or a result file')


def shell_source(argv):
    """Read a shell -c string or script file without executing it."""
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == '--':
            index += 1
            break
        if not arg.startswith('-'):
            break
        if arg.startswith('-') and not arg.startswith('--') and 'c' in arg[1:]:
            return argv[index + 1] if index + 1 < len(argv) else ''
        index += 2 if arg in ('-o', '-O') else 1
    if index < len(argv) and Path(argv[index]).is_file():
        return Path(argv[index]).read_text()
    return ''


def prepare(argv):
    argv = list(argv)
    if not argv:
        raise ValueError('driver command is empty')
    shell = Path(argv[0]).name
    if shell in ('bash', 'zsh', 'sh'):
        source = shell_source(argv)
        refuse_process_wait(source)
        # Drivers that inspect statuses must reach their own failure reporting.
        # Otherwise an unhandled refusal must survive trailing logging/pipelines.
        if '$?' not in source and 'PIPESTATUS' not in source:
            flags = ['-e'] + (['-o', 'pipefail'] if shell != 'sh' else [])
            argv[1:1] = flags
    return argv


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = argv[0] if argv and argv[0] in ('--check', '--prepare') else None
    try:
        command = prepare(argv[1:] if mode else argv)
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 65
    if mode == '--prepare':
        print(shlex.join(command))
    elif not mode:
        os.execvp(command[0], command)
    return 0


if __name__ == '__main__':
    sys.exit(main())
