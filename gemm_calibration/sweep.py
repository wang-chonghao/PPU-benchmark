"""Run all same-contract GEMMs; keep compile/check failures, never substitute a backend."""
import argparse,json,subprocess,sys,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--shape',nargs=3,type=int,default=[4096]*3)
    p.add_argument('--clock-mhz',type=float,required=True);p.add_argument('--clock-note',required=True)
    p.add_argument('--deepgemm-root',type=Path,required=True);p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--cases',nargs='+')
    p.add_argument('--suite',choices=['original','routing'],default='original')
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16');p.add_argument('--cu-count',type=int,default=39)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[]
    cases=a.cases or (['tl-k16s2','tl-k16s4','tl-k16s8','tl-k32s2','tl-k32s4','tl-k64s2'] if a.suite=='routing' else ['dg-auto','tl-base128','tl-k32s4','tl-k16s8','tl-k64s2'])
    if a.suite=='routing' and 'dg-auto' in cases:p.error('routing suite requires TileLang cases')
    runs=[(case,off) for case in cases for off in ([False,True] if a.suite=='routing' else [False])]
    for case,off in runs:
        label=case+('-aiu-off' if off else '-aiu-on' if a.suite=='routing' else '')
        dest=a.out/label
        cmd=[sys.executable,str(HERE/'gemm.py'),case,str(dest),'--shape',*map(str,a.shape),'--dtype',a.dtype,
             '--clock-mhz',str(a.clock_mhz),'--clock-note',a.clock_note,'--cu-count',str(a.cu_count),'--deepgemm-root',str(a.deepgemm_root)]
        if off:cmd.append('--aiu-off')
        (a.out/(label+'.command.json')).write_text(json.dumps(cmd,indent=2))
        try:
            with (a.out/(label+'.log')).open('w') as f:code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
            record=json.loads((dest/'result.json').read_text()) if (dest/'result.json').exists() else dict(status='failed',error='no result.json')
            if code:record['status']='failed'
        except subprocess.TimeoutExpired:record=dict(status='timeout',error='compile or execution timed out')
        row=dict(case=case,aiu_enabled=not off,status=record['status'],hot_us=record.get('hot',{}).get('median_us'),hot_mfu=record.get('hot',{}).get('mfu'),
                 after_scrub_us=record.get('after_scrub',{}).get('median_us'),after_scrub_mfu=record.get('after_scrub',{}).get('mfu'),error=record.get('error',''))
        rows.append(row)
        (a.out/'summary.json').write_text(json.dumps(rows,indent=2))
        with (a.out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(json.dumps(row),flush=True)
    return int(any(r['status']!='passed' for r in rows))
if __name__=='__main__':sys.exit(main())
