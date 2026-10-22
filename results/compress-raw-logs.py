"""Compress the raw per-step logs of finished runs: in every run folder (training/<run>, evaluation/<run>, ...) that holds
raw logs, pack them into raw-logs.tar.xz, check the archive against the files on disk (tar --compare: every byte), and
only then delete the uncompressed files. A folder whose raw files are hard links of an already-archived folder gets a
hard link of that archive (same files, no second compression). Restore: cd <run folder>; tar -xJf raw-logs.tar.xz
Raw logs = transitions.jsonl, steps.csv, simulator-*.log, simulator-*.stderr, episode-persistence.jsonl.
Usage: python3 results/compress-raw-logs.py <results folder> ... [--parallel N] [--dry-run]"""
import argparse, fnmatch, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor, as_completed

ap = argparse.ArgumentParser()
ap.add_argument('folders', nargs='+')
ap.add_argument('--parallel', type=int, default=20)
ap.add_argument('--dry-run', action='store_true')
args = ap.parse_args()
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = ['transitions.jsonl', 'steps.csv', 'simulator-*.log', 'simulator-*.stderr', 'episode-persistence.jsonl']
ARCHIVE = 'raw-logs.tar.xz'
LOG = os.path.join(ROOT, f'raw-logs-compressed_{time.strftime("%Y%m%d-%H%M")}.log')

# run folder -> sorted raw file names in it
jobs = {}
for top in args.folders:
    top = os.path.join(ROOT, top.rstrip('/'))
    if not os.path.isdir(top):
        raise SystemExit(f'not found: {top}')
    for dp, _, fn in os.walk(top):
        raw = sorted(f for f in fn if any(fnmatch.fnmatch(f, p) for p in RAW))
        if raw:
            if ARCHIVE in fn:
                raise SystemExit(f'{dp} has both {ARCHIVE} and raw files; check it by hand')
            jobs[dp] = raw


def key(d, names):
    """Same (name, inode) set = hard-linked copy of the same run."""
    return tuple((n, os.lstat(os.path.join(d, n)).st_ino) for n in names)


def compress(d, names):
    tmp = os.path.join(d, ARCHIVE + '.part')
    size = sum(os.lstat(os.path.join(d, n)).st_size for n in names)
    r = subprocess.run(['tar', '-cf', tmp, '-I', 'xz -6 -T1', '-C', d, '--', *names], capture_output=True, text=True)
    if r.returncode:
        return False, f'tar create failed: {r.stderr.strip()}', size
    r = subprocess.run(['tar', '--compare', '-f', tmp, '-I', 'xz', '-C', d], capture_output=True, text=True)
    listed = subprocess.run(['tar', '-tf', tmp, '-I', 'xz'], capture_output=True, text=True).stdout.split()
    if r.returncode or sorted(listed) != names:
        return False, f'check failed (compare rc {r.returncode}: {r.stdout.strip()[:200]} {r.stderr.strip()[:200]})', size
    os.replace(tmp, os.path.join(d, ARCHIVE))
    return True, 'ok', size


def remove(d, names):
    for n in names:
        os.remove(os.path.join(d, n))


by_key = {}
for d, names in jobs.items():
    by_key.setdefault(key(d, names), []).append(d)
print(f'{len(jobs)} run folders with raw logs ({sum(map(len, jobs.values()))} files); {len(by_key)} distinct (others are hard-linked copies)')
if args.dry_run:
    raise SystemExit(0)

t0, done, failed, before, after = time.time(), 0, 0, 0, 0
with open(LOG, 'w') as log, ThreadPoolExecutor(args.parallel) as ex:
    log.write(f'# {time.ctime()} folders={args.folders}\n# raw patterns: {RAW}\n# status  raw_MB  archive_MB  folder\n')
    futs = {ex.submit(compress, ds[0], jobs[ds[0]]): ds for ds in by_key.values()}
    for f in as_completed(futs):
        ds = futs[f]
        ok, msg, size = f.result()
        first = ds[0]
        if not ok:
            failed += 1
            log.write(f'FAIL {size / 1e6:9.1f}  -  {os.path.relpath(first, ROOT)}: {msg}\n'); log.flush()
            continue
        arc = os.path.join(first, ARCHIVE)
        asize = os.lstat(arc).st_size
        for d in ds[1:]:  # hard-linked copies of the same run: link the checked archive, same files
            os.link(arc, os.path.join(d, ARCHIVE))
        for d in ds:
            remove(d, jobs[d])
            log.write(f'ok   {size / 1e6:9.1f}  {asize / 1e6:9.1f}  {os.path.relpath(d, ROOT)}{"" if d == first else " (hard link)"}\n')
        before += size; after += asize; done += 1
        log.flush()
        if done % 100 == 0:
            print(f'  {done}/{len(by_key)} distinct runs, {before / 1e9:.1f} GB -> {after / 1e9:.2f} GB, {time.time() - t0:.0f}s', flush=True)
    log.write(f'# done {done}, failed {failed}: {before / 1e9:.1f} GB raw -> {after / 1e9:.2f} GB archives\n')
print(f'done {done}, failed {failed} (failed folders keep their raw files): {before / 1e9:.1f} GB -> {after / 1e9:.2f} GB; log: {LOG}')
