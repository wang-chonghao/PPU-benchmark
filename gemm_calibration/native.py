"""Native matrix-copy calibration: plan, collect, analyze. No remote upload or clock changes."""
import argparse,csv,hashlib,json,os,statistics,subprocess,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from supplement import linear_fit
HERE=Path(__file__).resolve().parent
PIN='5876d9b77cc134bf9fe399d72f7b4c6cba707d23'
PROTOCOL='tsm-stream-v3'
SUITES=['smoke','matrix','contention','matrix-saturation','balanced-contention','aiu-depth','all']
def save(path,x):path.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def plan(suite,cus):
    configs=[]
    def add(**kw):
        d=dict(mode=1,warps=8,blocks=1,slots=4,unroll=16,height=64,same=0,mib=1,copies=1,read_batches=1);d.update(kw)
        if d not in configs:configs.append(d)
    if suite=='smoke':
        for mode in range(5):add(mode=mode)
        add(same=1)
    if suite in ('matrix','all'):
        for b in (1,cus,cus*4):
            for w in (1,4,8,16):
                for slots in (1,4,16):
                    for u in (16,64):
                        for same in (0,1):add(blocks=b,warps=w,slots=slots,unroll=u,same=same)
            for mode in (0,2):
                for u in (1,4,16,64):add(blocks=b,mode=mode,unroll=u)
        for u in (1,4):add(unroll=u)
    if suite in ('contention','all'):
        for b in (1,cus,cus*4):
            for h in (16,64,256):
                for mib in (1,64,512):
                    for copies in (1,4,8):
                        if copies*h*64*2>32768:continue
                        for mode in (0,1,3,4):add(blocks=b,height=h,mib=mib,mode=mode,copies=copies)
    if suite in ('matrix-saturation','all'):
        # Keep blocks=1: no unjustified device-total / CU-count conversion.
        for w in (*range(1,17),20,24,28,32):
            for slots in (4,8,16):
                for u in (16,64):add(warps=w,slots=slots,unroll=u)
    if suite in ('balanced-contention','all'):
        for w,slots in ((8,16),(16,16),(24,16)):
            for rb in (1,2,4,8,16):
                for h,copies in ((16,1),(64,1),(64,4)):
                    for mode in (0,1,3,4):add(mode=mode,warps=w,slots=slots,read_batches=rb,height=h,copies=copies)
    if suite in ('aiu-depth','all'):
        for h in (16,64):
            for copies in (1,2,4,8):
                if copies*h*128>32768:continue
                for mib in (1,64,512):
                    for blocks in (1,cus,cus*4):add(mode=3,height=h,copies=copies,mib=mib,blocks=blocks)
    cases=[]
    for cfg in configs:
        cid=hashlib.sha256((PROTOCOL+json.dumps(cfg,sort_keys=True)).encode()).hexdigest()[:12]
        cases.append(dict(id=cid,params=cfg,steps=[32,128,512]))
    return cases

def work(p):
    reads=p['blocks']*p['warps']*512*p['unroll']*p['slots']*p.get('read_batches',1) if p['mode'] in (1,2,4) else 0
    writes=p['blocks']*p['height']*64*2*p.get('copies',1)*p['unroll'] if p['mode'] in (3,4) else 0
    return dict(logical_read_bytes_per_step=reads,aiu_bytes_per_step=writes)

def collect(a):
    a.out.mkdir(parents=True,exist_ok=False)
    manifest=dict(protocol=PROTOCOL,clock_mhz=a.clock_mhz,clock_note=a.clock_note,cu_count=a.cus,visibility=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'native.cu',HERE/'native_common.cuh',Path(__file__)]},cases=[])
    def logged(cmd,name):
        save(a.out/(name+'.command.json'),list(map(str,cmd)))
        with (a.out/(name+'.stdout')).open('w') as out,(a.out/(name+'.stderr')).open('w') as err:
            subprocess.run(list(map(str,cmd)),stdout=out,stderr=err,check=True,timeout=a.timeout)
    try:
        revision=subprocess.check_output(['git','-C',str(a.deepgemm_root),'rev-parse','HEAD'],text=True).strip()
        if revision!=PIN:raise ValueError(f'expected official source {PIN}, got {revision}')
        manifest['deepgemm_commit']=revision
        manifest['submodules']=subprocess.check_output(['git','-C',str(a.deepgemm_root),'submodule','status','--recursive'],text=True)
        manifest['upstream_headers']={str(p.relative_to(a.deepgemm_root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (a.deepgemm_root/'deep_gemm/include/deep_gemm/cute_free/arch').glob('*.cuh')}
        logged([a.compiler,'--version'],'compiler')
        if a.command=='collect':logged(['ppu-smi','-q'],'inventory')
        lib=a.deepgemm_root/'third-party/actlize_v1.0.0/include'
        if not (lib/'cutlass/bfloat16.h').exists():raise ValueError('missing actlize submodule; initialize on external machine before transfer')
        exe=a.out.resolve()/'native'
        keep=a.out.resolve()/'compiler';keep.mkdir()
        logged([a.compiler,'-O3','-std=c++17','-arch='+a.arch,'-x','hg','--keep','--keep-dir',keep,'-I'+str(lib.resolve()),
                '-I'+str((a.deepgemm_root/'deep_gemm/include').resolve()),HERE/'native.cu','-o',exe],'build')
        manifest['binary_sha256']=hashlib.sha256(exe.read_bytes()).hexdigest()
        manifest['build_status']='passed'
        logged(['hgobjdump','--dump-isa',exe],'pasm')
        logged(['hgobjdump','--dump-resource-usage=all',exe],'resources')
        if a.command=='build':return 0
        cases=plan(a.suite,a.cus)
        if a.case:
            unknown=set(a.case)-{c['id'] for c in cases}
            if unknown:raise ValueError('case not in selected suite: '+str(unknown))
            cases=[c for c in cases if c['id'] in a.case]
        save(a.out/'plan.json',cases)
        for case in cases:
            status=dict(**case,status='running');manifest['cases'].append(status);save(a.out/'manifest.json',manifest)
            try:
                for steps in case['steps']:
                    cmd=[exe]
                    for k,v in dict(**case['params'],steps=steps).items():cmd+=['--'+k,str(v)]
                    logged(cmd,case['id']+'-'+str(steps))
                    with (a.out/(case['id']+'-'+str(steps)+'.stdout')).open() as f:rows=list(csv.DictReader(f))
                    if len(rows)!=7 or any(r['check']!='passed' or float(r['us'])<=0 for r in rows):raise ValueError('invalid samples/check')
                if a.acu:
                    prefix=a.out.resolve()/('acu-'+case['id'])
                    logged(['acu','--clock-control','none','--cache-control',a.acu_cache,'--profile-from-start','off','--set=full','--target-processes','all','-o',prefix,*cmd,'--profile','1'],'acu-'+case['id'])
                    logged(['acu','-i',str(prefix)+'.acurep','--page','raw','--csv','--csv-file',str(prefix)+'.csv'],'acu-export-'+case['id'])
                status['status']='passed'
            except (subprocess.SubprocessError,OSError,ValueError) as exc:status.update(status='failed',error=str(exc))
            save(a.out/'manifest.json',manifest)
    except (subprocess.SubprocessError,OSError,ValueError) as exc:
        manifest['fatal_error']=repr(exc);raise
    finally:save(a.out/'manifest.json',manifest)
    return int(any(c['status']!='passed' for c in manifest['cases']))

def analyze(a):
    manifest=json.loads((a.out/'manifest.json').read_text());result=[]
    # Fail closed: old source-level byte counts were invalidated by PASM.
    audit_path=a.out/'pasm-review.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    verified=(manifest.get('protocol') in ('tsm-stream-v2',PROTOCOL) and audit.get('protocol')==manifest.get('protocol')
              and bool(manifest.get('binary_sha256')) and audit.get('binary_sha256')==manifest.get('binary_sha256'))
    for case in manifest['cases']:
        if case['status']!='passed':continue
        points=[];attrs=[]
        for n in case['steps']:
            with (a.out/(case['id']+'-'+str(n)+'.stdout')).open() as f:rows=list(csv.DictReader(f))
            points.append((n,statistics.median(float(r['us']) for r in rows)));attrs+=rows
        slope,intercept,r2=linear_fit(points)
        p=case['params'];counts=work(p)
        approved=verified and case['id'] in audit.get('approved_case_ids',[]) and bool(audit.get('evidence'))
        flags=['effective_throughput_not_automatic_peak']
        if not approved:flags.append('PASM_review_missing_or_stale')
        if manifest.get('protocol') not in ('tsm-stream-v2',PROTOCOL):flags.append('legacy_source_counts_invalidated')
        if r2<.99 or slope<=0:flags.append('fit_rejected')
        if any(int(r['local_bytes'])>0 for r in attrs):flags.append('local_memory_spill_or_stack_requires_review')
        result.append(dict(id=case['id'],params=p,points=points,slope_us=slope,intercept_us=intercept,r2=r2,**counts,
                           pasm_verified=approved,
                           logical_read_B_per_cycle=(counts['logical_read_bytes_per_step']/slope/manifest['clock_mhz'] if slope>0 and approved else None),
                           aiu_B_per_cycle=(counts['aiu_bytes_per_step']/slope/manifest['clock_mhz'] if slope>0 and approved else None),
                           scope='single_CU' if p['blocks']==1 else 'device_total_not_per_CU',flags=flags))
    save(a.out/'analysis.json',result)
    # Explicit matched controls; do not infer physical port topology from ratios alone.
    def key(p,exclude):return tuple(sorted((k,v) for k,v in p.items() if k not in exclude))
    by_mode=defaultdict(dict)
    by_same=defaultdict(dict)
    for r in result:
        by_mode[key(r['params'],{'mode'})][r['params']['mode']]=r
        if r['params']['mode']==1:by_same[key(r['params'],{'same'})][r['params']['same']]=r
    comparisons=[]
    for group in by_mode.values():
        if (all(m in group and group[m]['pasm_verified'] for m in (0,1,3,4))
                and all(group[m]['slope_us']>0 and group[m]['r2']>=.99 for m in (1,3,4))):
            t={m:group[m]['slope_us'] for m in group}
            empty_usable=t[0]>0 and group[0]['r2']>=.99
            ratio=t[1]/t[3] if t[3]>0 else None
            comparisons.append(dict(kind='read_write_contention',cases={m:group[m]['id'] for m in (0,1,3,4)},
                read_over_write=ratio,balance_class=('balanced' if ratio and .8<=ratio<=1.25 else 'read_dominant' if ratio and ratio>1.25 else 'write_dominant'),
                slopes_us=t,mixed_over_max=t[4]/max(t[1],t[3]) if max(t[1],t[3])>0 else None,
                empty_control_usable=empty_usable,
                mixed_over_sum_minus_empty=t[4]/(t[1]+t[3]-t[0]) if empty_usable and t[1]+t[3]>t[0] else None,
                decision='review_PASM_waits_cache_residency_and_empty_fraction_before_assigning_port_model'))
    for group in by_same.values():
        if 0 in group and 1 in group and all(r['pasm_verified'] for r in group.values()):
            comparisons.append(dict(kind='same_vs_distinct',distinct=group[0]['id'],same=group[1]['id'],
                same_over_distinct=group[1]['slope_us']/group[0]['slope_us'] if group[0]['slope_us']>0 else None,
                decision='speed_difference_does_not_by_itself_prove_broadcast'))
    save(a.out/'matched_controls.json',comparisons)
    balance={key:sum(r.get('balance_class')==key for r in comparisons) for key in ('balanced','read_dominant','write_dominant')}
    save(a.out/'balance_coverage.json',dict(counts=balance,has_all_three_regimes=all(balance.values()),
         decision='Review matched cache/traffic/wait conditions; counts alone never prove port independence' if all(balance.values()) else 'Insufficient coverage: do not assign contention policy; extend independent read_batches or copies'))
    print(f'{len(result)} analyzed cases; see analysis.json and docs/GEMM_CALIBRATION.md')

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    for command in ('plan','build','collect'):
        q=sub.add_parser(command);q.add_argument('--suite',choices=SUITES,default='smoke');q.add_argument('--cus',type=int,default=39)
        if command in ('build','collect'):
            q.add_argument('out',type=Path);q.add_argument('--deepgemm-root',type=Path,required=True);q.add_argument('--compiler',default='hgcc');q.add_argument('--arch',default='ppu_15');q.add_argument('--clock-mhz',type=float,required=command=='collect');q.add_argument('--clock-note',required=command=='collect');q.add_argument('--timeout',type=int,default=1200);q.add_argument('--case',action='append');q.add_argument('--acu',action='store_true');q.add_argument('--acu-cache',default='none',choices=['none','all'])
    q=sub.add_parser('analyze');q.add_argument('out',type=Path)
    a=p.parse_args()
    if a.command=='plan':print(json.dumps(plan(a.suite,a.cus),indent=2))
    elif a.command in ('build','collect'):
        if a.cus<=0 or (a.command=='collect' and a.clock_mhz<=0):p.error('positive CU count and measured frequency required')
        sys.exit(collect(a))
    else:analyze(a)
if __name__=='__main__':main()
