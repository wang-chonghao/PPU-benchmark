"""Run inside the PPU 1.5 SDK image. Requires only Python 3.8+ stdlib."""
import argparse, csv, hashlib, json, math, os, re, statistics, struct, subprocess
from pathlib import Path
from collections import Counter

def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def audit():
    src=Path('build/pasm.txt').read_text()
    res=Path('build/resource.txt').read_text()
    pair=[]
    for b in (0,1):
        name='_Z13layout_gatherILb%dEEvPKhPKjPmj'%b
        p=src.split('Disassembly of section .text.kernel.'+name+':')[1].split('Disassembly of section')[0]
        r=res.split(name+' RESOURCE INFO:')[1].split('RESOURCE INFO:')[0]
        regs=[int(re.search(label+r':\s*(\d+)',r)[1]) for label in ('vreg_number','sreg_number','STACK SIZE')]
        hist=Counter(re.findall(r'\t(vmem\.[^\s]+)\s',p))
        seq=re.findall(r'\tvmem\.ld\.(b32x2|b8)\t.*?\[(0x[0-9a-f]+)\] @vreg',p)
        seq=[(op,int(o,16)) for op,o in seq]
        require(regs[-1]==0 and hist=={'vmem.ld.b32':1,'vmem.ld.b32x2':8,'vmem.ld.b8':8,'vmem.st.b32x2':1},'Unexpected memory operations or stack, inspect build/ files')
        require(len(seq)==16 and set(seq)=={(op,j*w) for j in range(8) for op,w in [('b32x2',32),('b8',4)]},'Unexpected offsets')
        pair.append(dict(regs=regs,memory=hist,order=seq))
    require(pair[0]==pair[1],'Kernels differ in registers or load order')
    return dict(compiler=Path('build/version.txt').read_text(),both=pair[0],source_sha256=hashlib.sha256(Path('gather.cu').read_bytes()).hexdigest())

def summarize(log,samples,meta):
    require('CHECK_OK' in log.splitlines(),'CPU check missing')
    times={}
    for line in log.splitlines():
        if line.startswith('TIME '):
            _,idx,key,t=line.split()
            k=(int(idx),key)
            require(k not in times and math.isfinite(float(t)) and float(t)>0,'Bad sample')
            times[k]=float(t)
    require(len(times)==2*samples,'Unexpected sample count')
    a,s=[[times[i,kind] for i in range(samples)] for kind in ('aos','soa')]
    med=statistics.median
    am,sm=med(a),med(s)
    deltas=[x-y for x,y in zip(a,s)]
    return dict(**meta,aos_us=am,soa_us=sm,saving_pct=100*(1-sm/am),speedup=am/sm,
                paired_delta_us=med(deltas),paired_mad_us=med(abs(d-med(deltas)) for d in deltas),
                soa_wins=sum(d>0 for d in deltas),samples=samples)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--full',action='store_true')
    p.add_argument('--samples',type=int,default=31)
    p.add_argument('--repeat',type=int,default=100)
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--no-build',action='store_true')
    p.add_argument('--mode',choices=['hot','scrub','both'],default='both')
    opt=p.parse_args()
    out=opt.out.resolve()
    os.chdir(Path(__file__).resolve().parent)
    require(opt.samples>=3 and opt.repeat>=1,'Invalid samples/repeat')
    with open('indices.csv',newline='') as f:
        allrows=list(csv.DictReader(f))
    require(len(allrows)==len({r['file'] for r in allrows})==75,'Manifest mismatch')
    for r in allrows:
        buf=Path(r['file']).read_bytes()
        ids=struct.unpack('<%sI'%r['k'],buf)
        require(hashlib.sha256(buf).hexdigest()==r['sha256'] and list(ids)==sorted(set(ids)) and max(ids)<16384,'Bad input '+r['file'])
    if not opt.no_build:
        subprocess.run(['bash','build.sh'],check=True)
    a=audit()
    print('Verified 75 inputs and PASM',a,flush=True)
    if opt.check_only:
        return
    out.mkdir(parents=True,exist_ok=False)
    (out/'audit.json').write_text(json.dumps(a,indent=2))
    for fn in ('resource.txt','pasm.txt','version.txt'):
        (out/fn).write_bytes((Path('build')/fn).read_bytes())
    with (out/'summary.csv').open('w',newline='') as f:
        writer=None
        for r in allrows:
            if not opt.full and (r['k']!='512' or r['sigma'] not in ('uniform','32')):
                continue
            for pools in (1,64):
                for mode in (['hot','scrub'] if opt.mode=='both' else [opt.mode]):
                    meta=dict(k=r['k'],sigma=r['sigma'],seed=r['seed'],pools=pools,mode=mode,repeat=opt.repeat if mode=='hot' else 1,sha256=r['sha256'])
                    args=['./build/gather',r['file'],r['k'],str(pools),str(opt.samples),str(meta['repeat']),mode]
                    path=out/(Path(r['file']).stem+'_%d_%s.log'%(pools,mode))
                    with path.open('w') as g:
                        subprocess.run(args,stdout=g,stderr=subprocess.STDOUT,check=True)
                    result=summarize(path.read_text(),opt.samples,meta)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(result))
                        writer.writeheader()
                    writer.writerow(result);f.flush()
                    print(path.name,'AoS %.5f us   SoA %.5f us   saving %+.2f%%'%(result['aos_us'],result['soa_us'],result['saving_pct']),flush=True)

if __name__=='__main__':
    main()
