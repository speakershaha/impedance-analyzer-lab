"""Run the synthetic impedance comparison. No downloads or external files."""
import argparse
import cmath
import csv
import math
import os
import sys
from collections import Counter
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key] = '1'
if not __debug__:
    raise SystemExit('Enable assertions to verify the replay.')
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import FREQ
from experiment import GROUPS, TONES, FAULTS, challenge, evaluate, setup, components
from plant import truth, Acquisition
from meter import measure
from observer import POINTS


def save(folder, name, rows):
    with (folder/name).open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def quantile(x):
    return sorted(x)[math.ceil(len(x)*.95)-1] if x else math.inf


def stats(rows):
    ok = [v for v in rows if v['accepted']]
    n = len(rows)
    success = sum(v['success'] for v in rows)
    ep = quantile([v['err_pct'] for v in ok])
    dp = quantile([v['deg'] for v in ok])
    peak = max(v['peak_mV'] for v in rows)
    covered = sum(v['covered'] for v in ok)
    passed = (100*success >= 95*n and ep <= 1 and dp <= .5
              and 100*covered >= 90*len(ok) and peak <= 100)
    return dict(n=n, accepted=len(ok), success=success, covered=covered,
                p95err=ep, p95deg=dp, peak_mV=peak, passes=int(passed))


def history(folder):
    """Score the original 12-point grid without exposing out-of-domain readings."""
    records = []
    for group in ('hold','fresh'):
        for f in FREQ:
            series = []
            for seed in GROUPS[group]:
                table, thru = setup(seed,f)
                for p in components(group):
                    acq = Acquisition(seed,f,p)
                    r = measure(f,table,thru,acq.window,'seq',.75,85)
                    e, d = math.inf, math.inf
                    if not r.reason:
                        known = truth(p,f)
                        e = 100*abs(r.z-known)/abs(known)
                        d = abs(math.degrees(cmath.phase(r.z/known)))
                    series.append(dict(accepted=not r.reason, success=e<=2 and d<=1,
                                       covered=not r.reason and e<=r.U, err_pct=e,
                                       deg=d, peak_mV=1000*acq.peak))
            records.append(dict(group=group,policy='seq',Hz=f,**stats(series)))
        subset = [v for v in records if v['group']==group]
        print('Original',group,sum(v['success'] for v in subset),'/',sum(v['n'] for v in subset))
        assert sum(v['success'] for v in subset)=={'hold':632,'fresh':154}[group]
    grid = tuple(f for f in FREQ if all(v['passes'] for v in records if v['Hz']==f))
    assert grid==POINTS
    save(folder,'history.csv',records)


def probes():
    p = components('hold')[4]
    rows = [evaluate(43,3000,p,mode,k) for mode in TONES for k in ('clean','plus','burst')]
    first = rows[1]
    assert math.isclose(first['err_pct'],7.550287356964939,abs_tol=1e-9,rel_tol=0)
    assert math.isclose(first['deg'],4.326911875074759,abs_tol=1e-9,rel_tol=0)
    assert rows[-2]['status']=='timing' and rows[-1]['status']=='timing'
    for case in ('common','before-injection','alias','first-only'):
        # Use a multi-window DUT for the first-window-only control.
        part = components('hold')[14] if case=='first-only' else p
        rows.append(evaluate(43,3000,part,'dual',case))
    assert rows[-3]['accepted'] and not rows[-3]['success']
    assert rows[-1]['status']=='timing'
    alias = evaluate(43,125,p,'dual','alias')
    assert alias['accepted'] and alias['deg'] > 89
    rows.append(alias)
    for t in (.1,.3,.45,.6,1.):
        rows.append(evaluate(43,3000,p,'dual',f'{t}us',t))
    for device in (challenge(),components('hold')[14]):
        for mode in ('seq','dual'):
            left, mid, right = [evaluate(43, f, device, mode) for f in (1000,1125,1500)]
            assert left['accepted'] and right['accepted']
            assert mid['status']=='off-grid' and mid['R'] is None
            assert mid['internal']==('U' if device.label=='X77' else 'ok')
            rows.extend((left,mid,right))
    return rows


def experiment(folder):
    history(folder)
    records, bands, summary = [], [], []
    checks = {}
    seen = set()
    for group, boards in GROUPS.items():
        parts = components(group)
        keys = {(p.kind,p.R,p.L,p.C) for p in parts}
        assert not keys & seen
        seen.update(keys)
        cases = [(seed,f,p) for seed in boards for f in POINTS for p in parts]
        batches = {}
        for mode in TONES:
            for fault in FAULTS:
                rows = [evaluate(seed,f,p,mode,fault) for seed,f,p in cases]
                records.extend(dict(group=group, **row) for row in rows)
                batches[mode,fault] = rows
                status = Counter(v['status'] for v in rows)
                summary.append(dict(group=group, mode=mode, fault=fault, n=len(rows),
                    released=status['ok'], timing=status['timing'], other=len(rows)-status['ok']-status['timing'],
                    wrong_released=sum(v['accepted']-v['success'] for v in rows),
                    windows=sum(v['windows'] for v in rows),
                    peak_mV=max(v['peak_mV'] for v in rows)))
                if fault == 'clean':
                    for f in POINTS:
                        cohort = [v for v in rows if v['Hz']==f]
                        bands.append(dict(group=group,method=mode,Hz=f,**stats(cohort)))
        b = batches['seq','clean']
        q = batches['dual','clean']
        lost = sum(a['accepted'] and not d['accepted'] for a,d in zip(b,q))
        baseline = sum(a['accepted'] for a in b)
        loss_ok = 100*lost <= baseline
        passed = all(r['passes'] for r in bands if r['group']==group and r['method']=='dual')
        faults = [r for r in summary if r['group']==group and r['mode']=='dual' and r['fault']!='clean']
        trips = all(r['timing']==len(cases) for r in faults)
        safe = all(r['peak_mV']<=100 for r in summary if r['group']==group and r['mode']=='dual')
        wins = all(any(r['released'] for r in summary if r['group']==group and r['mode']==m
                       and r['fault']!='clean') for m in ('low','high','bracket'))
        checks[group] = loss_ok and passed and trips and safe and wins
        print(group,'N',len(q),'lost',lost,'/',baseline,'all bands',passed,
              'all timing',trips,'peak',safe,'paired advantage',wins,flush=True)
    save(folder,'records.csv',records)
    save(folder,'bands.csv',bands)
    save(folder,'summary.csv',summary)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='Write all evidence to a new directory')
    args = parser.parse_args()
    rows = probes()
    print('Synthetic impedance | offline error flags use known loads only after release')
    for r in rows:
        if r['mode'] in ('seq','bracket','dual'):
            print(f"{r['part']:4} {r['Hz']:4} Hz {r['mode']:4} {r['case']:16} {r['status']:10}",
                  f"Z = {r['R']:.3f} {r['X']:+.3f}j ohm" if r['accepted'] else 'Z withheld',
                  'internal',r['internal'],
                  f"WRONG RELEASE ({r['err_pct']:.3f}%, {r['deg']:.3f} deg)"
                  if r['accepted'] and not r['success'] else '')
    if args.out:
        args.out.mkdir(exist_ok=False)
        save(args.out,'examples.csv',rows)
        checks = experiment(args.out)
        if not all(checks.values()):
            raise SystemExit('A gate failed. Inspect the output files.')
        print('PASS: fixed synthetic matrix only')
    else:
        print('Examples passed. Use --out NEW_DIRECTORY for the full experiment.')


if __name__=='__main__':
    main()
