# Check that every calibration run finished cleanly: summary.json status per run folder, and any real error lines
# in the .stdout files (a JSON field such as "error": null is not an error).
# Usage: python3 check.py
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
bad = 0
for d in sorted(f for f in glob.glob(os.path.join(HERE, '*')) if os.path.isdir(f)):
    p = os.path.join(d, 'summary.json')
    status = json.load(open(p)).get('status') if os.path.exists(p) else 'missing'
    log = open(d + '.stdout', errors='replace').read() if os.path.exists(d + '.stdout') else ''
    errors = [l for l in log.splitlines() if re.search(r'Traceback|Error\b|error:', l) and '"error": null' not in l]
    if status != 'PASS' or errors:
        bad += 1
        print(os.path.basename(d), status, errors[:2])
print('runs checked:', len(glob.glob(os.path.join(HERE, '*', ''))), '| problems:', bad)
