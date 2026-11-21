"""Remove duplicate copies under results/ by replacing each extra copy with a hard link to the first copy.
Every path keeps existing with identical content (checked by size + blake2b hash); only the duplicated bytes are freed.
Skips folders given with --skip (runs still writing). Writes a log of every replacement.
Usage: python3 results/dedup-results.py [--dry-run] [--skip final-v9-wl3_... final-v9-wl6_...]"""
import argparse, hashlib, os, time
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--skip', nargs='*', default=[])
args = ap.parse_args()
ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, f'dedup_{time.strftime("%Y%m%d-%H%M")}.log')


def skipped(p):
    rel = os.path.relpath(p, ROOT)
    return any(rel == s or rel.startswith(s.rstrip('/') + os.sep) for s in args.skip)


by_size = defaultdict(list)
for dp, dn, fn in os.walk(ROOT):
    if skipped(dp):
        dn[:] = []
        continue
    for f in fn:
        p = os.path.join(dp, f)
        st = os.lstat(p)
        if st.st_size >= 1 << 16 and os.path.isfile(p) and not os.path.islink(p):
            by_size[st.st_size].append((p, st.st_ino, st.st_dev))


def digest(p):
    h = hashlib.blake2b(digest_size=16)
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


freed = files = 0
with open(LOG, 'w') as log:
    log.write(f'# dedup run {time.ctime()} dry_run={args.dry_run} skip={args.skip}\n# replaced_path <- kept_path (bytes)\n')
    for size, items in by_size.items():
        first = {}
        for p, ino, dev in items:
            first.setdefault((dev, ino), p)
        if len(first) < 2:
            continue
        by_hash = defaultdict(list)
        for p in first.values():
            by_hash[digest(p)].append(p)
        for paths in by_hash.values():
            if len(paths) < 2:
                continue
            keep, *dups = sorted(paths)
            for p in dups:
                log.write(f'{os.path.relpath(p, ROOT)} <- {os.path.relpath(keep, ROOT)} ({size})\n')
                if not args.dry_run:
                    tmp = p + '.dedup-tmp'
                    os.link(keep, tmp)
                    os.replace(tmp, p)  # atomic: the path never disappears
                freed += size; files += 1
    log.write(f'# {"would free" if args.dry_run else "freed"} {freed / 1e9:.2f} GB in {files} files\n')
print(f'{"would free" if args.dry_run else "freed"} {freed / 1e9:.2f} GB by linking {files} duplicate files; log: {LOG}')
