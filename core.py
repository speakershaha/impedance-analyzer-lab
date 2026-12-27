from pathlib import Path
from functools import cache
import math, csv
import numpy as np

ROOT = Path(__file__).resolve().parent
RANGES=(100,1000,10000)
GAINS=(1,4,16)
FREQ=(125,250,500,1000,1500,2000,3000,4000,6000,8000,12000,16000)
N,FS=1024,64000
LSB=3.3/4096
def read(f):
    return list(csv.DictReader((ROOT/f).read_text('utf8').splitlines()))
@cache
def ref(f):
    assert f*N%FS==0 and 0<f<FS/2
    a=math.tau*((np.arange(N)*f)%FS)/FS
    sine=np.sin(a)
    cosine=np.cos(a)
    return (cosine,sine,np.rint(32767*cosine).astype('int64'),np.rint(-32767*sine).astype('int64'))

def project(raw,f,gap=None,clip=None):
    _,_,c,s=ref(f)
    assert raw.shape==(N,) and raw.dtype.kind in 'iu' and raw.min()>=0 and raw.max()<=4095
    x=(raw.astype('int64')-2048)*16
    if gap is not None:
        x[gap]=0
    i,q=int(x@c),int(x@s)
    assert -(1<<41)<=i<1<<41 and -(1<<41)<=q<1<<41
    return i,q,0 if gap is None else int(gap.sum()),int(clip is not None and np.any(clip if gap is None else clip & ~gap))
def readout(raw,f,gap=None,clip=None):
    i,q,ng,k=project(raw,f,gap,clip)
    reason='gap' if ng else 'clip' if k else 'rail' if raw.min()<187 or raw.max()>3908 else ''
    return complex(i,q)*2*LSB/(32767*N*16),reason
