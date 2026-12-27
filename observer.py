"""Decision boundary. No board seed, injected fault, or DUT model here."""
import cmath
import math
from core import LSB, N, readout

POINTS = (125, 250, 500, 1000, 1500, 2000, 3000, 4000)
MAX_US = 0.45


def pilot_values(raw, frequencies):
    return {f: tuple(readout(channel, f)[0] for channel in raw) for f in frequencies}


def check(raw, reference, expected=(4500, 5000)):
    """Return a reason and per-tone relative delay estimates in microseconds."""
    if (len(raw) != 2 or not reference or set(reference) != set(expected)
            or any(len(pair) != 2 for pair in reference.values())
            or any(channel.shape != (N,) or channel.dtype.kind not in 'iu'
                   for channel in raw)):
        return 'missing', {}
    if any(channel.min() < 187 or channel.max() > 3908 for channel in raw):
        return 'rail', {}
    observed = pilot_values(raw, reference)
    residual = {}
    for f, (a, b) in observed.items():
        x, y = reference[f]
        if any(not cmath.isfinite(z) or abs(z) < 8*LSB for z in (a, b, x, y)):
            return 'pilot-level', residual
        if max(abs(abs(a/x)-1), abs(abs(b/y)-1)) > .10:
            return 'pilot-level', residual
        residual[f] = -1e6 * cmath.phase(b*x/(a*y)) / math.tau / f
    bad = any(abs(us) > MAX_US for us in residual.values())
    return ('timing' if bad else ''), residual


def release(f, reading):
    """Never round or interpolate an unsupported request."""
    if f not in POINTS:
        return 'off-grid', None
    if reading.reason:
        return reading.reason, None
    if (reading.z is None or not cmath.isfinite(reading.z)
            or reading.U is None or not 0 <= reading.U <= 2):
        return 'invalid', None
    return 'ok', reading.z
