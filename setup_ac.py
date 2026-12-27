"""Physical calibration runs. No DUT used."""
from core import RANGES, GAINS
from plant import Acquisition

def calibrate(seed,f):
    def mean(p,r,g):
        a=Acquisition(seed,f,p)
        windows=[a.window(r,(g,g),i) for i in range(4)]
        assert all(not err for _,err in windows)
        return tuple(sum(v[j] for v,_ in windows)/4 for j in (0,1))
    table={r:tuple(mean(p,r,1) for p in ('open','short','load')) for r in RANGES}
    thru={g:mean('thru',1000,g) for g in GAINS}
    return table,thru
