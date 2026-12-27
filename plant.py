"""Forward-only AC network, then coherent time samples. No use of the inverse OSL."""
from core import ROOT, np, N, LSB, ref, readout, read
from afe.network import Circuit
import math, cmath
from functools import cache
from dataclasses import dataclass
deck=Circuit(ROOT/'afe/afe_B.cir')
@dataclass(frozen=True)
class Part:
    group:str
    label:str
    kind:str
    R:float
    L:float
    C:float
def parts(group):
    return [Part(row['set'],row['id'],row['topology'],*[float(row[k]) for k in
             ('R_ohm','L_H','C_F')]) for row in read('parts.csv') if row['set']==group]

def truth(p,f):
    # Evaluation only; the simulator uses individual elements and internal nodes.
    s=2j*math.pi*f
    if p.kind=='PC':
        return 1/(1/p.R+s*p.C)
    return p.R+s*p.L+(1/(s*p.C) if p.C else 0j)

@cache
def board(seed):
    return np.random.default_rng([8820,seed]).uniform(-1.,1.,64)

def solve(seed,f,r,device,check=False):
    # a,b are the two shunt terminals, c the DUT reference plane.
    d=board(seed)
    s=2j*math.pi*f
    live=isinstance(device,Part)
    switch=int(live)
    y=np.zeros((6,6),complex)
    def stamp(i,j,g):
        y[i,i]+=g
        if j is not None:
            y[i,j]-=g
            y[j,i]-=g
            y[j,j]+=g
    rs=50*(1+.01*d[0])
    source=.080*(1+.012*d[1]+switch*.003*d[2])
    sense=r*(1+.002*d[3+int(math.log10(r))]+switch*.0003*d[7])
    stamp(0,None,1/rs)
    stamp(0,1,1/(sense+s*50e-9)+s*12e-12)
    stamp(1,None,1/1.2e6+s*((145+12*d[8]+switch*1.5*d[9])*1e-12))
    stamp(1,2,1/(.38+.05*d[10]+switch*.012*d[11]+s*230e-9))
    count=3
    if device=='open':
        stamp(2,None,s*(2.6+.4*d[12])*1e-12)
    elif device=='short':
        stamp(2,None,1/(.12+.02*d[13]+s*(70+10*d[14])*1e-9))
    elif device=='load':
        stamp(2,None,1/(r*(1+.0008*d[15]))+s*(3+d[16])*1e-12)
    elif device.kind=='PC':
        stamp(2,None,1/device.R)
        stamp(2,None,s*device.C)
    else:
        chain=[1/device.R]
        if device.L:
            chain.append(1/(s*device.L))
        if device.C:
            chain.append(s*device.C)
        count=2+len(chain)
        for j,v in enumerate(chain):
            stamp(2+j,None if j==len(chain)-1 else 3+j,v)
    J=np.zeros(count,complex)
    J[0]=source/rs
    M=y[:count,:count]
    x=np.linalg.solve(M,J)
    assert max(abs(M@x-J))<2e-11
    if check and live:
        assert abs(x[2]/((x[1]-x[2])/(.38+.05*d[10]+.012*d[11]+s*230e-9))/truth(device,f)-1)<1e-6
    return x[1],x[0]-x[1]

@cache
def response(seed,f,ch):
    a=board(seed)[18+ch*10:28+ch*10]
    edits=dict(R33=3300*(1+.001*a[0]),R34=33000*(1+.001*a[1]),
               C32=1e-6*(1+.1*a[2]),C33=1e-9*(1+.02*a[3]),
               R35=8200*(1+.001*a[4]),R36=8200*(1+.001*a[5]),
               C34=1e-8*(1+.02*a[6]),C35=4.7e-9*(1+.02*a[7]),
               R37=100*(1+.01*a[8]),C36=2.2e-9*(1+.05*a[9]))
    h=deck.run(f,edits)
    return h['AFE_GAIN'],h['AFE_DRV'],h['ADC_IN']

def make_adc(seed,f,ch,g,z,live,noise,skew=0,tones=()):
    d=board(seed)
    base=38+ch*8
    pole={1:3e6,4:950e3,16:240e3}[g]*(1+d[base]*.08)
    gain=g*(1+.008*d[base+{1:1,4:2,16:3}[g]]+.0004*live*d[base+4])
    z=z*gain/(1+1j*f/pole)
    a,b,h=response(seed,f,ch)
    # All ordinary points must stay in the small-signal model. Do not use
    # internal voltage to choose ranges or to censor a point.
    assert max(abs(a*z),abs(b*z))<1.53,(seed,f,ch,g,z)
    lag=(d[base+5]*.65e-6+live*d[base+6]*55e-9+skew)
    sig=z*h*cmath.exp(-2j*math.pi*f*lag)
    c,s,_,_=ref(f)
    volts=1.65+.003*d[base+7]+sig.real*c-sig.imag*s
    # Coherent tones share the analog filter and ADC but enter after
    # the gain stage. Sum voltages BEFORE the one and only quantizer.
    peak,p1,p2=abs(z),abs(a*z),abs(b*z)
    for hz,amplitude,delay in tones:
        ha,hb,hc=response(seed,hz,ch)
        phasor=amplitude*hc*cmath.exp(-2j*math.pi*hz*(lag-skew+delay))
        cos,sin,_,_=ref(hz)
        volts+=phasor.real*cos-phasor.imag*sin
        peak+=abs(amplitude)
        p1+=abs(ha*amplitude)
        p2+=abs(hb*amplitude)
    assert max(p1,p2)<1.53
    samples=volts/LSB+noise
    raw=np.clip(np.floor(samples),0,4095).astype(np.int64)
    return raw,peak

class Acquisition:
    def __init__(self,seed,f,device,skew=0.):
        self.seed,self.f,self.device,self.skew=seed,f,device,skew
        self.frames={}
        self.peak=0.
        self.key=int(device.label[1:])+{'dev':100,'hold':200,'edge':300}[device.group] if isinstance(device,Part) else {'open':1,'short':2,'load':3,'thru':4}[device]
    def window(self,r,g=(1,1),rep=0,raw=False,signals=None):
        if signals is not None and not raw:
            raise ValueError('Mixed captures must bypass the single-tone cache')
        key=(r,*g,rep)
        if key in self.frames and not raw:
            return self.frames[key]
        seed,f,p=self.seed,self.f,self.device
        live=int(isinstance(p,Part))
        rng=np.random.default_rng([758088,seed,f,self.key,*key])
        noise=rng.normal(0,.55,(2,N))
        if p=='thru':
            u,v=.005,.005
        else:
            u,v=solve(seed,f,r,p)
        # Small differential pick-up ahead of the PGA is included in OSL.
        d=board(seed)
        pair=(u+.0009*d[55]*v,v+.0007*d[56]*u)
        frames=[]
        for ch in range(2):
            timing,tones=signals[ch] if signals else (ch*self.skew,())
            data,z=make_adc(seed,f,ch,g[ch],pair[ch],live,noise[ch],timing,tones)
            self.peak=max(self.peak,z)
            frames.append(data)
        if raw:
            return frames
        values=[readout(a,f) for a in frames]
        out=(tuple(w[0] for w in values),values[0][1] or values[1][1])
        self.frames[key]=out
        return out
