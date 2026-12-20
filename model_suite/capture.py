"""Capture PPU dispatch evidence inside the locked container. Separate from timing."""
from pathlib import Path
import argparse,csv,json,os,shutil,subprocess,sys
from catalog import cases,LOCK
from run import contract
from device_artifacts import collect
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--case',action='append')
    p.add_argument('--op',action='append')
    p.add_argument('--from-table',type=Path,help='select all rows without an audited prediction')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--shard',default='0/1')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--min-free-gib',type=int,default=12)
    a=p.parse_args()
    rows={c['id']:c for c in cases()}
    keep=set(rows)
    if a.from_table:
        keep.clear();seen=set()
        with a.from_table.open(encoding='utf-8-sig',newline='') as fp:
            for v in csv.DictReader(fp):
                k=v['case']
                if k in seen or k not in rows or v['case_sha256']!=contract(rows[k],20261218):p.error('stale or duplicate case '+k)
                seen.add(k)
                if not v['gtsim_tile_us'].strip():keep.add(k)
    if a.case:
        if not set(a.case)<=keep:p.error('case missing, filtered or unknown')
        keep.intersection_update(a.case)
    if a.op:keep={k for k in keep if rows[k]['op'] in a.op}
    if not keep or not (a.op or a.case or a.from_table):p.error('pass --case, --op or --from-table model_suite/sdk_pending.csv')
    i,n=map(int,a.shard.split('/'))
    if not 0<=i<n:p.error('use zero-based i/n')
    todo=sorted(keep)[i::n];out=a.out.absolute()
    print('selected',len(todo),'shard',i,n,flush=True)
    if not a.dry_run:
        for cmd in ['acu','hgobjdump']:
            if not shutil.which(cmd):p.error('missing '+cmd)
        out.mkdir(exist_ok=True,parents=True)
        subprocess.run([sys.executable,str(HERE/'run.py'),'check','--device',str(a.device)],check=True)
    rc=0
    for k in todo:
        d=out/k;cache=d/'cache';meta=d/'evidence.json'
        spec=contract(rows[k],20261218)
        cmd=['acu','--clock-control','none','--cache-control','none','--profile-from-start','off','--set=full','--target-processes','all','-o',str(d/'trace'),sys.executable,'-u',str(HERE/'run.py'),'run','--device',str(a.device),'--suite','full','--case',k,'--profile-one','--out',str(d/'run')]
        if a.dry_run:
            print(' '.join(cmd));continue
        if meta.exists():
            last=json.loads(meta.read_bytes())
            if last['case_sha256']!=spec or not last['profile_ok']:raise RuntimeError('inspect and retry with fresh --out for '+k)
            continue
        if shutil.disk_usage(out).free<a.min_free_gib*1024**3:raise RuntimeError('insufficient disk; resume after allocating more space')
        d.mkdir(exist_ok=False)
        env=os.environ.copy()
        for key in ['DG_JIT_CACHE_DIR','SGLANG_DG_CACHE_DIR','SGLANG_JIT_CACHE_DIR','TILELANG_CACHE_DIR','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR']:
            path=cache/key;path.mkdir(parents=True);env[key]=str(path)
        env.update(SAIL_DEEPGEMM_TUNER_VERBOSE='1',DG_JIT_PRINT_COMPILER_COMMAND='1',DG_PRINT_CONFIGS='1',PYTHONDONTWRITEBYTECODE='1')
        print('capture',k,flush=True)
        with (d/'acu.log').open('wb') as fp:code=subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,env=env).returncode
        objs=[]
        for f in sorted(cache.rglob('*')):
            if f.is_symlink() or not f.is_file() or not f.resolve().is_relative_to(cache.resolve()):continue
            if f.stat().st_size<64:continue
            v=collect(f,out/'pasm')
            if v['objects']:
                v['file']=str(f.relative_to(d))
                objs.append(v)
        rep=d/'run'/k/'result.json'
        r=json.loads(rep.read_bytes()) if rep.is_file() else {}
        archive=[v.name for v in d.glob('trace*') if v.is_file() and v.stat().st_size]
        ok=bool(archive and not code and r.get('case_sha256')==spec and r.get('status')=='profile')
        count=sum('kernel.pasm' in z and 'resources.txt' in z for v in objs for z in v['objects'])
        manifest=dict(case=k,case_sha256=spec,image_digest=LOCK['digest'],command=cmd,exit_code=code,profile_ok=ok,reports=archive,artifacts=objs,extracted=count,verified=False,review='match ACU symbols, launch order, count, grid, block, TSM and dynamic branches before DSL review')
        meta.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
        print(k,'ACU report',ok,'candidate images',count,'pending symbol and grid match',flush=True)
        if not ok:rc=1
    return rc
if __name__=='__main__':sys.exit(main())
