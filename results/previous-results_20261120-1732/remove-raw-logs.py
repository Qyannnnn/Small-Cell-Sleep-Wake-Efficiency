"""Delete raw per-step logs from finished result folders, keeping every summary, CSV, graph, verification log,
episodes.csv, summary/config JSON and trained model. Folders given with --keep are not touched at all.
Raw logs = transitions.jsonl, steps.csv, simulator-*.log, simulator-*.stderr, episode-persistence.jsonl.
Files hard-linked into a kept folder only lose this name; their data stays for the kept folder.
Usage: python3 results/remove-raw-logs.py --keep <folder> ... [--dry-run]"""
import argparse, fnmatch, os, time

ap = argparse.ArgumentParser()
ap.add_argument('--keep', nargs='+', required=True)
ap.add_argument('--dry-run', action='store_true')
args = ap.parse_args()
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = ['transitions.jsonl', 'steps.csv', 'simulator-*.log', 'simulator-*.stderr', 'episode-persistence.jsonl']
keep = set(k.rstrip('/') for k in args.keep)
missing = [k for k in keep if not os.path.isdir(os.path.join(ROOT, k))]
if missing:
    raise SystemExit(f'keep folders not found: {missing}')

# inodes used by kept folders: deleting another name of them frees nothing (data stays for the kept run)
kept_inodes = set()
for k in keep:
    for dp, _, fn in os.walk(os.path.join(ROOT, k)):
        for f in fn:
            if any(fnmatch.fnmatch(f, p) for p in RAW):
                kept_inodes.add(os.lstat(os.path.join(dp, f)).st_ino)

LOG = os.path.join(ROOT, f'raw-logs-removed_{time.strftime("%Y%m%d-%H%M")}.log')
n = freed = 0
seen = set()
per_folder = {}
with open(LOG, 'w') as log:
    log.write(f'# {time.ctime()} dry_run={args.dry_run} keep={sorted(keep)}\n# raw patterns: {RAW}\n')
    for top in sorted(os.listdir(ROOT)):
        if top in keep or not os.path.isdir(os.path.join(ROOT, top)):
            continue
        cnt = 0
        for dp, _, fn in os.walk(os.path.join(ROOT, top)):
            for f in fn:
                if not any(fnmatch.fnmatch(f, p) for p in RAW):
                    continue
                p = os.path.join(dp, f)
                st = os.lstat(p)
                if st.st_ino not in kept_inodes and st.st_ino not in seen and st.st_nlink >= 1:
                    seen.add(st.st_ino)
                    freed += st.st_size  # counted once per inode; freed only when its last name goes
                log.write(os.path.relpath(p, ROOT) + '\n')
                if not args.dry_run:
                    os.remove(p)
                n += 1; cnt += 1
        if cnt:
            per_folder[top] = cnt
    log.write(f'# {"would remove" if args.dry_run else "removed"} {n} files; up to {freed / 1e9:.1f} GB freed\n')
for k, v in per_folder.items():
    print(f'  {k}: {v} files')
print(f'{"would remove" if args.dry_run else "removed"} {n} raw-log files; up to {freed / 1e9:.1f} GB freed; log: {LOG}')
