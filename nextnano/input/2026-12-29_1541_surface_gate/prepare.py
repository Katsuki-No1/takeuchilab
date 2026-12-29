"""1541, finite three-layer dot. Generate inputs only. No simulation on import."""
from pathlib import Path
import json, hashlib, re, csv, math, itertools
P=Path(__file__).resolve().parent
O=P.parents[1]/'output'/P.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(f):
    return json.loads(f.read_text(encoding="utf8"))
def write(f,d):
    data=json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)
    f.write_text(data+'\n',encoding='utf8')

ref=read(P/'reference.json')
g=ref['cases']['Al10']['geometry']
pitch=g['pitch_nm']
barrier=g['AlGaN_nm']
wl=g['WL_nm']
top=3*pitch+barrier
dia=g['D_nm']
height=g['h_nm']
period=g['lateral_period_nm']
# Eg and the wurtzite material definitions are copied without refitting.
def validate_materials():
    if sha(P/'reference.nnp')!=ref['cases']['Al10']['sha256'] or sha(P/'bulk.nnp')!=ref['bulk']['sha256']:
        raise ValueError('Reference input mismatch')
    if sha(P/'params_snapshot.csv')!=ref['params_sha256']:
        raise ValueError('Material snapshot mismatch')
    with open(P/'params_snapshot.csv',encoding='utf-8-sig') as f:
        selected={r['record_id'] for r in csv.DictReader(f) if r['usage_status'] in
                  ('baseline_reference','requires_conversion','baseline_requires_energy_reference_mapping')}
    if set(ref['record_ids'])!=selected or len(selected)!=110:
        raise ValueError('Material selection changed')
MIN_XY=2.30  # two nominal 1.15 nm steps in the fine input, provisional
MIN_Z=0.90   # two nominal 0.45 nm steps
def check_layer(dots,L=period,minimum=MIN_XY):
    """(x,y,diameter) for one layer, nm. Include each dot's own images."""
    if not dots or not (math.isfinite(L) and L>0 and minimum>=0):
        raise ValueError("Invalid square cell")
    gaps=[]
    for x,y,d in dots:
        if not all(map(math.isfinite,(x,y,d))) or d<=0: raise ValueError('Invalid QD')
        gaps.append(L-d)
    for (x,y,d),(u,v,w) in itertools.combinations(dots,2):
        distance=math.hypot(math.remainder(x-u,L),math.remainder(y-v,L))
        gaps.append(distance-(d+w)*.5)
    if min(gaps)<=0 or min(gaps)<minimum: raise ValueError('Lateral gap below design minimum')
    return min(gaps)

def geometry(d=dia,h=height,L=period,minimum=MIN_XY):
    lateral=check_layer([(0,0,d)],L,minimum)
    vertical=pitch-wl-h
    spacer=vertical-barrier
    if not (h>0 and spacer>=MIN_Z): raise ValueError('Insufficient GaN above QD')
    return dict(lateral_nm=lateral,apex_to_next_base_nm=vertical,apex_to_AlGaN_nm=spacer,
                apex_to_surface_nm=vertical,cap_above_AlGaN_nm=0,period_nm=L,
                minimum_lateral_nm=minimum,minimum_GaN_nm=MIN_Z)
def make(e,h,pin,coarse=True,alpha=1,cycles=30,xy=8,cap=0,exact=False,sheet=0,classical=False):
    geometry()
    if pin is not None and not 0<pin<3.4: raise ValueError('invalid surface scenario')
    if cap<0: raise ValueError('invalid cap')
    edge=top+cap
    raw=(P/'reference.nnp').read_text()
    raw=raw.replace('quantum_poisson { output_log = yes }',
        f'quantum_poisson {{ output_log = yes iterations = {cycles} residual = 0.001 alpha_potential = {alpha} }}')
    if exact: raw=raw.replace("iterations = ", "use_subspace = no iterations = ")
    raw=raw.replace('num_ev = 8 ',f'num_ev = {e} ').replace('kp_6band { num_ev = 16 ',f'kp_6band {{ num_ev = {h} ')
    raw=raw.replace('max_num = 16 ',f'max_num = {max(e,h) if not coarse else 4} ')
    if pin is not None:
        raw=raw.replace('name = back bias = 0 } }',
            f'name = back bias = 0 }} schottky {{ name = top_pin bias = 0 barrier = {pin} }} }}')
        line=('    region { cuboid { x = [-23,23] y = [-23,23] z = ['
              +f'{edge-.20:.10f},{edge:.10f}'+'] } contact { name = top_pin } }')
        raw=raw.replace('\n}\ngrid {','\n'+line+'\n}\ngrid {')
    if coarse:
        # Exact material breakpoints, 2 cells per WL, 3 or more through each dot.
        zz=[-28,-27.5,-8,0]
        for j in range(3):
            base=j*pitch+barrier
            zz.extend([base,base+wl/2,base+wl,base+wl+height,(j+1)*pitch])
        zz+=[top]
        if cap: zz+=[edge]
        zz.insert(-1,edge-.20)
        grid='grid {\n'
        for a in 'xy':
            grid+=f'    {a}grid {{\n'+''.join(f'        line {{ pos = {u} spacing = {46/xy:.10f} }}\n' for u in [-23,0,23])+'    }\n'
        grid+='    zgrid {\n'+''.join(f'        line {{ pos = {z:.10f} spacing = {1.0 if z>=0 else 1.5} }}\n' for z in zz)+'    }\n}\n'
        raw=raw[:raw.index('grid {')]+grid+raw[raw.index('classical {'):]
    else:
        if cap: raise ValueError('alternative cap restricted to diagnostic only')
        raw=raw.replace('        line { pos = 36.3156276671',f'        line {{ pos = {edge-.2:.10f} spacing = 0.32 }}\n        line {{ pos = 36.3156276671')
    if pin and 'contact { name = top_pin }' not in raw: raise ValueError('top contact missing')
    if sheet:
        if pin is not None or sheet<0: raise ValueError('Do not combine sheet and pinning')
        raw=raw.replace('impurities { donor', 'impurities { acceptor { name = surfaceA energy = 2.6 degeneracy = 4 } donor')
        region=('    region { cuboid { x = [-23,23] y = [-23,23] z = ['
                +f'{edge-.20:.10f},{edge:.10f}'+'] } doping { constant { name = surfaceA conc = '
                +f'{sheet/2e-8:.9e}'+' } } }')
        raw=raw.replace('\n}\ngrid {','\n'+region+'\n}\ngrid {')
    if classical:
        raw=re.sub(r'run \{ strain .*', 'run { strain {} poisson {} }', raw)
        raw=raw[:raw.index('quantum {')]+raw[raw.index('database {'):]
    if not classical and list(map(int,re.findall(r'num_ev = (\d+)',raw)))!=[e,h]:
        raise ValueError("Unexpected solver state counts")
    return raw
# Effective surface pinning, not an actual metal electrode or measured trap DOS.
cases={
    'trap32':dict(e=32,h=64,pin=None,sheet=5e12,alpha=0.5,cycles=36),
    'trap40':dict(e=40,h=80,pin=None,sheet=5e12,alpha=0.5,cycles=36),
    'trap50':dict(e=50,h=100,pin=None,sheet=5e12,alpha=0.5,cycles=36),
    'fineTrap40':dict(e=40,h=80,pin=None,sheet=5e12,coarse=False,alpha=0.5,cycles=50),
    'fineTrap50':dict(e=50,h=100,pin=None,sheet=5e12,coarse=False,alpha=0.5,cycles=50),
    'sheet32':dict(e=32,h=32,pin=None,sheet=5e12,alpha=0.5,cycles=30),
    'mix12':dict(e=12,h=24,pin=1.0,alpha=0.5,cycles=30),
    'step16':dict(e=16,h=32,pin=1.0,alpha=0.5,cycles=36),
    'cFree':dict(e=0,h=0,pin=None,classical=True),
    'cPin':dict(e=0,h=0,pin=1.0,classical=True),
    'cHigh':dict(e=0,h=0,pin=1.4,classical=True),
    'cSheet':dict(e=0,h=0,pin=None,sheet=1e12,classical=True),
    'cStrong':dict(e=0,h=0,pin=None,sheet=5e12,classical=True),
    'cCap':dict(e=0,h=0,pin=1.0,cap=3.0,classical=True),
    'mix16':dict(e=32,h=32,pin=1.0,alpha=0.5,cycles=36),
    'mix24':dict(e=24,h=48,pin=1.0,alpha=0.5,cycles=36),
    'mix32':dict(e=32,h=64,pin=1.0,alpha=0.5,cycles=36),
    'mix50':dict(e=50,h=100,pin=1.0,alpha=0.5,cycles=36),
    'exact12':dict(e=12,h=24,pin=1.0,exact=True,cycles=16),
    'pin12': dict(e=12,h=24,pin=1.0),
    'pin24': dict(e=24,h=48,pin=1.0),
    'full32':dict(e=32,h=64,pin=1.0,coarse=False,alpha=0.5,cycles=50),
    'full50':dict(e=50,h=100,pin=1.0,coarse=False,alpha=0.5,cycles=50),
}
def main():
    validate_materials()
    m={'sample':'1541','bulk':ref['bulk'],'reference':'reference.json','cases':{}}
    for name,c in cases.items():
        inp=P/(name+'.nnp')
        data=make(**c).encode()
        if inp.exists() and inp.read_bytes()!=data: raise ValueError('Preserve prior input '+name)
        if not inp.exists(): inp.write_bytes(data)
        m['cases'][name]=dict(c,sha256=sha(inp),geometry=geometry())
        if c.get('cap'):
            m['cases'][name]['geometry']['cap_above_AlGaN_nm']=c['cap']
            m['cases'][name]['geometry']['apex_to_surface_nm']+=c['cap']
    write(P/'variants.json',m)
if __name__=='__main__': main()
