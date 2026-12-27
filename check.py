"""Re-score the raw rows and reconstruct a witness without the meter's OSL or DFT code."""
import cmath
import csv
import math
import os
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from types import SimpleNamespace

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
if not __debug__:
    raise SystemExit('Run with assertions enabled.')
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
GRID = (125, 250, 500, 1000, 1500, 2000, 3000, 4000)
SETS = {'hold': (43, 59, 73, 89), 'fresh': (101, 113), 'reserve': (137, 151)}
TRIPS = {
    'seq': (),
    'bracket': ('plus', 'minus'),
    'low': ('plus', 'minus', 'burst', 'cancel-B'),
    'high': ('plus', 'minus', 'burst', 'cancel-A'),
    'dual': ('plus', 'minus', 'burst', 'cancel-A', 'cancel-B'),
}


def read(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def reference_z(model, hz):
    r, l, c = (float(model[k]) for k in ('R_ohm', 'L_H', 'C_F'))
    w = math.tau * hz
    if model['topology'] == 'PC':
        return r / complex(1, w*c*r)
    return complex(r, w*l - (1/(w*c) if c else 0))


def audit(out):
    models = {r['id']: r for f in ('parts', 'fresh', 'reserve')
              for r in read(ROOT / (f+'.csv')) if r['set'] in SETS}
    cases = ('clean', *TRIPS['dual'])
    missing = {(group, board, hz, label, mode, fault)
               for label, model in models.items() for group in [model['set']]
               for board, hz, mode, fault in product(SETS[group], GRID, TRIPS, cases)}
    assert len(missing) == 22560
    peak = 0
    counts = defaultdict(Counter)
    bands = defaultdict(list)
    pooled = defaultdict(Counter)
    clean = defaultdict(list)
    for row in read(out/'records.csv'):
        group, hz, mode, fault = row['group'], int(row['Hz']), row['mode'], row['case']
        missing.remove((group, int(row['board']), hz, row['part'], mode, fault))
        expected = 'timing' if fault in TRIPS[mode] else 'ok'
        assert row['status'] == row['internal'] == expected
        assert int(row['accepted']) == (expected == 'ok')
        n = int(row['windows'])
        assert n == len(row['path'].split('|')) + 2*(mode == 'bracket')
        bound = float(row['peak_mV'])
        assert 0 < bound <= 100
        peak = max(peak, bound)
        count = counts[mode, fault]
        count['windows'] += n
        batch = pooled[group, mode, fault]
        batch['n'] += 1
        batch['windows'] += n
        batch['peak_mV'] = max(batch['peak_mV'], bound)
        if expected == 'timing':
            assert not any(row[k] for k in ('R', 'X', 'deg', 'err_pct'))
            assert float(row['max_delay_us']) > .45
            assert row['success'] == row['covered'] == '0'
            count['timing'] += 1
            batch['timing'] += 1
            continue
        if mode != 'seq':
            assert 0 <= float(row['max_delay_us']) <= .45
        ref = reference_z(models[row['part']], hz)
        z = complex(float(row['R']), float(row['X']))
        error = 100*abs(z-ref)/abs(ref)
        angle = abs(math.degrees(cmath.phase(z * ref.conjugate())))
        u = float(row['U_pct'])
        assert abs(error-float(row['err_pct'])) < 1e-10
        assert abs(angle-float(row['deg'])) < 1e-10
        assert 0 <= u <= 2 and int(row['covered']) == (error <= u)
        ok = error <= 2 and angle <= 1
        assert int(row['success']) == ok
        count['wrong'] += int(not ok)
        batch['released'] += 1
        batch['wrong_released'] += int(not ok)
        if fault == 'clean':
            clean[group, mode, hz].append((error, angle, error <= u, ok, bound))
        if fault == 'clean' and mode == 'dual':
            bands[group, hz].append((error, angle, error <= u, ok))
    assert not missing and len(bands) == 24
    assert len(pooled) == 90 and len(clean) == 120
    for row in read(out/'summary.csv'):
        actual = pooled.pop((row['group'], row['mode'], row['fault']))
        for name in ('n', 'windows', 'timing', 'other', 'released', 'wrong_released'):
            assert int(row[name]) == actual[name], row
        assert float(row['peak_mV']) == actual['peak_mV']
    assert not pooled
    for row in read(out/'bands.csv'):
        cohort = clean.pop((row['group'], row['method'], int(row['Hz'])))
        e, a, u, hit, bound = zip(*cohort)
        n = len(cohort)
        assert int(row['n']) == int(row['accepted']) == n
        assert int(row['covered']) == sum(u) and int(row['success']) == sum(hit)
        assert float(row['peak_mV']) == max(bound)
        p = (95*n-1)//100
        assert abs(sorted(e)[p] - float(row['p95err'])) < 1e-10
        assert abs(sorted(a)[p] - float(row['p95deg'])) < 1e-10
        passed = (100*sum(hit) >= 95*n and sorted(e)[p] <= 1 and sorted(a)[p] <= .5
                  and 100*sum(u) >= 90*n and max(bound) <= 100)
        assert int(row['passes']) == passed
    assert not clean
    for mode, fault in product(TRIPS, cases):
        c = counts[mode, fault]
        trip = fault in TRIPS[mode]
        assert c['timing'] == 752*trip
        assert c['wrong'] == (470 if not trip and fault != 'clean' else 0)
        assert c['windows'] == (3106 if mode == 'bracket' else 752 if trip else 1602)
    print('22560 unique rows | 3760 dual trips | 0 clean losses | peak %.6f mV' % peak)
    for group in SETS:
        maxima = []
        for hz in GRID:
            rows = bands[group, hz]
            n = len(rows)
            p95 = [sorted(col)[(95*n-1)//100] for col in zip(*rows)]
            assert p95[0] <= 1 and p95[1] <= .5
            assert sum(v[2] for v in rows) >= .90*n
            assert sum(v[3] for v in rows) >= .95*n
            maxima.append(p95[:2])
        print(group, 'worst point P95 %.6f %% / %.6f deg' % tuple(map(max, zip(*maxima))))
    hist = read(out/'history.csv')
    assert len(hist) == 24
    for name, hits, total in [('hold', 632, 768), ('fresh', 154, 192)]:
        rows = [v for v in hist if v['group'] == name]
        assert sum(int(v['success']) for v in rows) == hits
        assert sum(int(v['n']) for v in rows) == total
    assert {(v['group'], int(v['Hz'])) for v in hist} == set(product(
        ('hold', 'fresh'), (*GRID, 6000, 8000, 12000, 16000)))
    assert {v['group']: int(v['success']) for v in hist if v['Hz'] == '6000'} == {
        'hold': 64, 'fresh': 14}
    assert {int(v['Hz']) for v in hist} - {int(v['Hz']) for v in hist
                                         if v['passes'] == '0'} == set(GRID)


def project(raw, hz):
    # Scalar quadrature, recomputing each signed Q15 coefficient.
    z = 0j
    for n, code in enumerate(raw):
        theta = math.tau * (n*hz % 64000) / 64000
        z += (int(code)-2048)*complex(round(32767*math.cos(theta)),
                                      -round(32767*math.sin(theta)))
    return z * (2*3.3 / (4096*1024*32767))


def witness(out):
    from plant import Acquisition, Part
    from experiment import reference_window
    from observer import check, release

    def pair(raw, hz):
        return np.array([project(channel, hz) for channel in raw])

    # Share only the forward simulator. Reconstruct OSL as a linear system
    # z = (a*u + b*v) / (c*u + v) from three non-ideal standards.
    f = 3000
    s = 1j*math.tau*f
    zstd = [1/(s*2.6e-12), .12+s*70e-9, 1000/(1+s*3e-9)]
    matrix = []
    rhs = []
    for standard, z in zip(('open', 'short', 'load'), zstd):
        a = Acquisition(43, f, standard)
        u, v = np.mean([pair(a.window(1000, rep=j, raw=True), f) for j in range(4)], axis=0)
        matrix.append([u, v, -z*u])
        rhs.append(z*v)
    a, b, c = np.linalg.solve(matrix, rhs)
    device = Acquisition(43, f, Part('hold', 'H5', 'R', 2400, 0, 0))
    u, v = pair(device.window(1000, raw=True, signals=[(0, ()), (4e-6, ())]), f)
    z = (a*u+b*v)/(c*u+v)
    examples = read(out/'examples.csv')
    index = {(r['part'], int(r['Hz']), r['mode'], r['case']): r for r in examples}
    assert len(index) == len(examples) == 37
    old = index['H5', f, 'seq', 'plus']
    assert abs(z-complex(float(old['R']), float(old['X']))) < 1e-8
    assert abs(z/2400-1) > .075
    hz = (4500, 5000)
    ref = {h: np.mean([pair(reference_window(43, 'dual', k), h)
                       for k in range(4)], axis=0) for h in hz}
    raw = device.window(1000, raw=True, signals=[
        (t, tuple((h, .005, t) for h in hz)) for t in (0., 4e-6)])
    delays = []
    for h in hz:
        x, y = ref[h]
        u, v = pair(raw, h)
        shifts = cmath.phase(v/y) - cmath.phase(u/x)
        delays.append(-math.remainder(shifts, math.tau)*1e6/(math.tau*h))
    alarm = index['H5', f, 'dual', 'plus']
    assert alarm['status'] == 'timing'
    assert alarm['delays'] == ','.join(f'{h}={t:.5f}' for h, t in zip(hz, delays))
    assert abs(max(delays)-float(alarm['max_delay_us'])) < 1e-9
    print('H5 linear solve %.6f %+.6fj ohm | scalar delays %.6f %.6f us' %
          (z.real, z.imag, *delays))
    for hz, fault, limit in [(3000, 'before-injection', 4), (125, 'alias', 89)]:
        row = index['H5', hz, 'dual', fault]
        assert row['accepted'] == '1' and float(row['deg']) > limit
    for name, reason in [('X77', 'U'), ('H15', 'ok')]:
        row = index[name, 1125, 'dual', 'clean']
        assert row['internal'] == reason and row['status'] == 'off-grid'
        assert not row['R'] and not row['X']
    reading = SimpleNamespace(z=2400+0j, U=.5, reason='')
    assert release(1000, reading) == ('ok', 2400)
    for hz in (1000.01, 1125, 3999, 6000, math.nan):
        assert release(hz, reading) == ('off-grid', None)
    reading.U = math.nan
    assert release(1000, reading) == ('invalid', None)
    assert check(raw, {4500: ref[4500]})[0] == 'missing'
    assert check([raw[0][:-1], raw[1]], ref)[0] == 'missing'
    assert check([np.zeros(1024, dtype=int), raw[1]], ref)[0] == 'rail'
    assert check([np.full(1024, 2048), raw[1]], ref)[0] == 'pilot-level'
    assert check(raw, {h: v*1.5 for h, v in ref.items()})[0] == 'pilot-level'
    print('PASS | grid, missing data, level and rail vetoes | two known false releases retained')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python check.py EVIDENCE_DIRECTORY')
    path = Path(sys.argv[1])
    audit(path)
    witness(path)
