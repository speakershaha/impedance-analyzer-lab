"""Physical stimuli, paired noise and scoring. None of the fault labels enter the meter."""
from functools import cache
from math import tau, degrees
from cmath import phase
from core import N, np, read, readout
from plant import Acquisition, Part, make_adc, parts, truth
from setup_ac import calibrate
from meter import measure, Reading
from observer import check, pilot_values, release

A, B = 4500, 5000
TONES = {'seq': (), 'bracket': (B,), 'low': (A,), 'high': (B,), 'dual': (A, B)}
FAULTS = ('clean', 'plus', 'minus', 'burst', 'cancel-A', 'cancel-B')
GROUPS = {'hold': (43, 59, 73, 89), 'fresh': (101, 113), 'reserve': (137, 151)}
setup = cache(calibrate)


def components(label):
    if label == 'hold':
        return parts('hold')
    return [Part('hold', row['id'], row['topology'], float(row['R_ohm']),
                 float(row['L_H']), float(row['C_F'])) for row in read(label+'.csv')]


def challenge():
    return Part('hold', 'X77', 'SLC', .5, .01, 1 / ((tau*1125)**2 * .01))


def tones(mode, delay, mask=None):
    freqs = TONES[mode]
    return tuple((f, .010/len(freqs), 0. if f == mask else delay) for f in freqs)


def reference_window(seed, mode, rep, skew=0., live=0, key=0):
    rng = np.random.default_rng([3745, seed, rep, key])
    noise = rng.normal(0, .55, (2, N))
    return [make_adc(seed, 1000, j, 1, 0., live, noise[j], 0.,
                     tones(mode, j*skew))[0] for j in (0, 1)]


@cache
def reference(seed, mode):
    samples = [pilot_values(reference_window(seed, mode, k), TONES[mode])
               for k in range(4)]
    return {f: tuple(sum(v[f][j] for v in samples)/4 for j in (0, 1))
            for f in TONES[mode]}


def evaluate(seed, f, part, mode='dual', case='clean', extra_us=None):
    cal, thru = setup(seed, f)
    device = Acquisition(seed, f, part)
    skew = (extra_us if extra_us is not None else
            {'clean': 0., 'minus': -4., 'alias': 2000.}.get(case, 4.)) * 1e-6
    estimates = []
    bracket = []
    if mode == 'bracket':
        # Observe a common reference before and after every measurement.
        # The held-out burst is absent from both reference windows.
        offset = skew if case in ('plus', 'minus') else 0.
        for rep in (4, 5):
            raw = reference_window(seed, mode, rep, offset, 1, device.key*100000+f)
            error, delays = check(raw, reference(seed, mode), TONES[mode])
            bracket.append(error)
            estimates.append(delays)

    def acquire(r, g):
        delay = skew if case != 'first-only' or not estimates else 0.
        pilot = 0. if case == 'before-injection' else delay
        masked = {'cancel-A': A, 'cancel-B': B}.get(case)
        common = int(case == 'common')
        mixed = mode in ('low', 'high', 'dual')
        signals = [(j*delay, tones(mode, j*pilot, masked) if mixed else ())
                   for j in (common, 1)]
        raw = device.window(r, g, raw=True, signals=signals)
        err, measured = check(raw, reference(seed, mode), TONES[mode]) if mixed else ('', {})
        estimates.append(measured)
        vals = [readout(a, f) for a in raw]
        return tuple(v for v, _ in vals), err or vals[0][1] or vals[1][1]

    result = measure(f, cal, thru, acquire, 'seq', .75, 85)
    if any(bracket):
        result = Reading(result.r, result.g, result.history, next(e for e in bracket if e))
    reason, z = release(f, result)
    # The lines below are offline scoring only.
    actual = truth(part, f)
    e = 100*abs(z/actual-1) if z is not None else None
    ph = abs(degrees(phase(z/actual))) if z is not None else None
    return dict(board=seed, Hz=f, part=part.label, mode=mode, case=case,
                status=reason, internal=result.reason or 'ok',
                accepted=int(z is not None),
                success=int(z is not None and e <= 2 and ph <= 1),
                U_pct=result.U, covered=int(z is not None and e <= result.U),
                R=z.real if z is not None else None, X=z.imag if z is not None else None,
                err_pct=e, deg=ph, windows=len(result.history)+len(bracket),
                peak_mV=1000 * max(device.peak, .010 if bracket else 0.),
                path='|'.join('%d/%d/%d'%a for a in result.history),
                max_delay_us=max((abs(v) for item in estimates for v in item.values()),
                                 default=None),
                delays=';'.join(','.join(f'{k}={v:.5f}' for k,v in item.items())
                                for item in estimates if item))
