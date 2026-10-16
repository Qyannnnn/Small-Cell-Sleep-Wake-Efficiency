"""Turn the Telecom Italia Milan dataset into per-SBS load factors for real-trace evaluation.

Raw files (MILAN dataset/sms-call-internet-mi-2013-11-DD.txt) are tab-separated:
square_id, time_interval (ms, 10-min slots), country_code, sms_in, sms_out, call_in, call_out, internet.
Internet activity is summed over country codes per square and slot (cached as internet-10min.npz).

Seven adjacent grid squares (one per SBS) are mapped to load factors:
    load_i(t) = peak_load * x_i(t) / P99(x over the 7 squares and all slots), clipped to [min_load, max_load]
so that the busy hours of the busiest square sit at the CP2 nominal load and the night hours fall
well below it. One test episode is then simulated per 10-min slot with those load factors.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / 'MILAN dataset'
CACHE = RAW / 'internet-10min.npz'
GRID = 100  # Milan grid is 100 x 100 squares, id = row * 100 + col + 1


def aggregate():
    if CACHE.exists():
        z = np.load(CACHE)
        return z['times'], z['internet']
    files = sorted(RAW.glob('sms-call-internet-mi-*.txt'))
    if not files:
        raise FileNotFoundError(f'no Milan files in {RAW}')
    parts = []
    for f in files:
        df = pd.read_csv(f, sep='\t', header=None, usecols=[0, 1, 7], names=['square', 'time', 'internet'],
                         dtype={'square': np.int32, 'time': np.int64, 'internet': np.float64})
        parts.append(df.groupby(['time', 'square'])['internet'].sum())
        print(f'{f.name}: {len(df)} rows', flush=True)
    s = pd.concat(parts).groupby(level=[0, 1]).sum()
    times = np.sort(s.index.get_level_values(0).unique().to_numpy())
    matrix = s.unstack(fill_value=0.0).reindex(index=times, columns=range(1, GRID * GRID + 1), fill_value=0.0)
    internet = matrix.to_numpy(dtype=np.float32)
    np.savez_compressed(CACHE, times=times, internet=internet)
    return times, internet


def cluster(centre):
    """Centre square plus its 6 nearest neighbours (left, right, up, down, two diagonals)."""
    r, c = divmod(centre - 1, GRID)
    cells = [(r, c), (r, c - 1), (r, c + 1), (r + 1, c), (r - 1, c), (r + 1, c + 1), (r - 1, c - 1)]
    return [rr * GRID + cc + 1 for rr, cc in cells]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--centre', type=int, default=5060, help='Milan square id at the cluster centre (5060 = Duomo area)')
    ap.add_argument('--days', nargs='+', default=['2013-11-06', '2013-11-10'], help='Days to export (local Milan time)')
    ap.add_argument('--peak-load', type=float, default=1.0)
    ap.add_argument('--min-load', type=float, default=0.02)
    ap.add_argument('--max-load', type=float, default=2.0)
    ap.add_argument('--output', type=Path, default=HERE / 'traces/milan-loads.csv')
    args = ap.parse_args()

    times, internet = aggregate()
    squares = cluster(args.centre)
    x = internet[:, [s - 1 for s in squares]].astype(np.float64)
    scale = np.percentile(x, 99)
    loads = np.clip(args.peak_load * x / scale, args.min_load, args.max_load)
    stamps = pd.to_datetime(times, unit='ms', utc=True).tz_convert('Europe/Rome')
    keep = np.isin(stamps.strftime('%Y-%m-%d'), args.days)
    rows = pd.DataFrame(loads[keep], columns=[f'sbs{i}' for i in range(len(squares))])
    rows.insert(0, 'slot', np.arange(keep.sum()))
    rows.insert(1, 'time', stamps[keep].strftime('%Y-%m-%d %H:%M'))
    rows.insert(2, 'day', stamps[keep].strftime('%Y-%m-%d'))
    rows.insert(3, 'mean_load', loads[keep].mean(axis=1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output, index=False, float_format='%.4f')
    meta = dict(source='Telecom Italia Big Data Challenge, Milan grid, internet activity (sum over country codes)',
                files=sorted(p.name for p in RAW.glob('sms-call-internet-mi-*.txt')), squares=squares, centre=args.centre,
                scale_p99_internet=float(scale), peak_load=args.peak_load, min_load=args.min_load, max_load=args.max_load,
                days=args.days, slots=int(keep.sum()), slot_minutes=10,
                mapping='load_i(t)=clip(peak_load*x_i(t)/P99(x), min_load, max_load); one 128 ms test episode per 10-min slot')
    args.output.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(rows.groupby('day')['mean_load'].describe())
    by_hour = rows.assign(hour=rows['time'].str[11:13]).groupby(['day', 'hour'])['mean_load'].mean().unstack(0)
    print(by_hour.round(2).to_string())


if __name__ == '__main__':
    main()
