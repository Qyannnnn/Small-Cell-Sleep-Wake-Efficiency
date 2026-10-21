"""Record which code produced a results folder: appends the git commit, nearest tag, uncommitted file list and the
uncommitted code diff (changed files only) to <out>/code_version.txt (appended, so re-runs such as --rank-only keep earlier entries).
results/ and the Milan dataset are left out of the status and diff (generated data, not code)."""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOT_CODE = [':(exclude)results', ':(exclude)MILAN dataset', ':(exclude)*.docx']


def _git(*cmd):
    r = subprocess.run(['git', *cmd], cwd=HERE, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f'(git {cmd[0]} failed: {r.stderr.strip()})'


def write(out_dir):
    status = _git('status', '--short', '--', '.', *NOT_CODE)
    lines = [f'=== {time.strftime("%Y-%m-%d %H:%M:%S")}  {" ".join(sys.argv)}',
             f'commit: {_git("rev-parse", "HEAD")}  ({_git("log", "-1", "--format=%ci %s")})',
             f'branch: {_git("rev-parse", "--abbrev-ref", "HEAD")}   nearest tag: {_git("describe", "--tags", "--always", "--dirty")}',
             'uncommitted code changes: ' + ('none' if not status else '\n' + status)]
    if status:
        # deleted files are listed in the status above; their full text is not repeated
        lines += ['--- diff against the commit (deleted files omitted) ---', _git('diff', 'HEAD', '--diff-filter=d', '--', '.', *NOT_CODE)]
    with open(Path(out_dir) / 'code_version.txt', 'a') as f:
        f.write('\n'.join(lines) + '\n\n')
