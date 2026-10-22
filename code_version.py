"""Record which code produced a results folder:
- appends the git commit, nearest tag, uncommitted file list and the uncommitted code diff (changed files only) to
  <out>/code_version.txt (appended, so re-runs such as --rank-only keep earlier entries);
- saves a copy of the source code, source-code_<commit>[-dirty-<hash>].tar.gz: every tracked file as it is on disk
  when the run starts (so uncommitted edits are included), about 0.2 MB. Skipped if the same copy is already there.
results/ outputs, the Milan dataset and the proposal are left out (data, not code)."""
import hashlib, io, subprocess, sys, tarfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOT_CODE = [':(exclude)results', ':(exclude)MILAN dataset', ':(exclude)*.docx']


def _git(*cmd):
    r = subprocess.run(['git', *cmd], cwd=HERE, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else f'(git {cmd[0]} failed: {r.stderr.strip()})'


def save_source(out_dir, commit, dirty):
    """Tar of every tracked file as it is on disk now (results/ pipeline scripts included, they are tracked code)."""
    files = [f for f in _git('ls-files').splitlines() if (HERE / f).is_file()]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tar:
        for f in sorted(files):
            tar.add(HERE / f, arcname=f'source-code/{f}')
    data = buf.getvalue()
    tag = commit[:7] + (f'-dirty-{hashlib.sha1(data).hexdigest()[:8]}' if dirty else '')
    path = Path(out_dir) / f'source-code_{tag}.tar.gz'
    if not path.exists():
        path.write_bytes(data)
    return path.name


def write(out_dir):
    status = _git('status', '--short', '--', '.', *NOT_CODE)
    commit = _git('rev-parse', 'HEAD')
    lines = [f'=== {time.strftime("%Y-%m-%d %H:%M:%S")}  {" ".join(sys.argv)}',
             f'commit: {commit}  ({_git("log", "-1", "--format=%ci %s")})',
             f'branch: {_git("rev-parse", "--abbrev-ref", "HEAD")}   nearest tag: {_git("describe", "--tags", "--always", "--dirty")}',
             'uncommitted code changes: ' + ('none' if not status else '\n' + status)]
    try:
        lines.append(f'source code copy: {save_source(out_dir, commit, bool(status))}')
    except Exception as e:  # never stop an experiment because the copy failed
        lines.append(f'source code copy FAILED: {e}')
    if status:
        # deleted files are listed in the status above; their full text is not repeated
        lines += ['--- diff against the commit (deleted files omitted) ---', _git('diff', 'HEAD', '--diff-filter=d', '--', '.', *NOT_CODE)]
    with open(Path(out_dir) / 'code_version.txt', 'a') as f:
        f.write('\n'.join(lines) + '\n\n')
