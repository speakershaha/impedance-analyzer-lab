"""Meter receives a measured standard table and a data callback. Units Vpk, Hz, ohm."""
from core import LSB, N, GAINS, RANGES
import math, cmath, itertools
from dataclasses import dataclass

def det(x,y):
    return x[0]*y[1]-x[1]*y[0]

def sep(x,y):
    n=math.hypot(*map(abs,x))*math.hypot(*map(abs,y))
    return abs(det(x,y))/n if n else 0.

def standards(f,r):
    s=1j*math.tau*f
    return s*2.6e-12,.12+s*70e-9,1/(1/r+s*3e-12)

def osl(ref,x,o,s,l):
    yo,zs,zl=ref
    a=det(x,s)*det(l,o)*(zl-zs)
    b=det(x,o)*det(l,s)*(1-yo*zl)
    return (a+zs*b)/(b+yo*a)

def compare(f,r,x,cal):
    o,s,l=cal[r]
    ref=standards(f,r)
    # These expressions are evaluated for the accepted OSL subset only.
    return dict(raw=r*x[0]/x[1],
                load=ref[2]*x[0]*l[1]/(x[1]*l[0]),
                OS=-r*det(x,s)*o[0]/(det(x,o)*s[1]),
                ideal=r*det(x,s)*det(l,o)/(det(x,o)*det(l,s)),
                parasitic=osl(ref,x,o,s,l))

def uncertainty(f,r,values,thru,g,z):
    noise=.65*LSB*math.sqrt(2/N)
    ref=standards(f,r)
    w=math.tau*f
    # Analytic (holomorphic) dependence on each complex phasor. Equal I/Q
    # variances give factor two on the squared real-axis derivative magnitude.
    var=0.
    for k,pair in enumerate(values):
        for ch,v in enumerate(pair):
            if k:
                sigma=noise/2
            else:
                lo,hi=abs(thru[1][ch]),abs(thru[g[ch]][ch])
                sigma=noise*lo/hi
                if g[ch]!=1:
                    sigma=math.hypot(sigma,abs(v)*noise/2*math.hypot(1/lo,1/hi))
            step=max(1e-10,abs(v)*1e-6)
            def perturb(h):
                data=list(values)
                q=list(pair)
                q[ch]+=h
                data[k]=q
                return osl(ref,*data)
            deriv=(perturb(step)-perturb(-step))/(2*step)
            var+=2*(abs(deriv)*sigma)**2
    mag=abs(z)
    bounds=[.02/mag,.012/mag,w*10e-9/mag,w*mag*.4e-12,w*mag*1.5e-12,
            .0008,w*r*1e-12,.0004,.0004,.0003,w*55e-9,w*55e-9]
    return 200*math.sqrt(var/mag**2+sum(t*t for t in bounds))

@dataclass
class Reading:
    r:int
    g:tuple
    history:tuple
    reason:str
    z:complex=None
    U:float=None
    x:tuple=None
    low:float=None
    sep:float=None

def measure(f,cal,thru,acquire,mode,scale=1.,target=85):
    history={}
    one=(1,1)
    def sample(r,g=one):
        if (r,*g) not in history:
            history[r,*g]=acquire(r,g)
        return history[r,*g]
    def select(levels):
        return tuple(max((g for g in GAINS if g*amp<=target/1000),default=1) for amp in levels)
    def span(r):
        return min(sep(a,b) for a,b in itertools.combinations(cal[r],2))
    g=one
    if mode=='fixed':
        r=int(scale)
    else:
        r=1000
        y,err=sample(r)
        if err or span(r)<=.0008:
            return Reading(r,g,tuple(history),err or 'standards')
        if mode=='enum':
            for j in RANGES:
                _,err=sample(j)
                if err:
                    return Reading(j,g,tuple(history),err)
            r=max(RANGES,key=lambda j:min(map(abs,sample(j)[0])))
        else:
            assert mode in ('predict','seq')
            try:
                pilot=osl(standards(f,r),y,*cal[r])
                if not cmath.isfinite(pilot) or pilot==0:
                    raise ValueError
                r=min(RANGES,key=lambda j:abs(math.log(j/(scale*abs(pilot)))))
            except (ZeroDivisionError,ValueError):
                return Reading(r,g,tuple(history),'pilot')
        if mode=='predict' and r!=1000:
            if abs(pilot+r+50)<1e-9:
                return Reading(r,g,tuple(history),'pilot')
            levels=[abs(.08*t/(pilot+r+50)) for t in (pilot,r)]
        else:
            v,err=sample(r)
            if err:
                return Reading(r,g,tuple(history),err)
            levels=[.005*abs(v[j]/thru[1][j]) for j in (0,1)]
        g=select(levels)
    y,err=sample(r,g)
    if err or span(r)<=.0008:
        return Reading(r,g,tuple(history),err or 'standards')
    x=tuple(y[j]*thru[1][j]/thru[g[j]][j] if g[j]!=1 else y[j] for j in (0,1))
    near=min(sep(x,t) for t in cal[r][:2])
    low=min(map(abs,y))/LSB
    result=Reading(r,g,tuple(history),'',x=x,low=low,sep=near)
    if near<=.0008:
        result.reason='near'
    elif low<16:
        result.reason='weak'
    else:
        try:
            result.z=osl(standards(f,r),x,*cal[r])
            result.U=uncertainty(f,r,(x,*cal[r]),thru,g,result.z)
            if not cmath.isfinite(result.z) or not math.isfinite(result.U):
                result.reason='invalid'
            elif result.U>2:
                result.reason='U'
        except ZeroDivisionError:
            result.reason='invalid'
    return result
