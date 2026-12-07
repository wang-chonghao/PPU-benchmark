"""Run all same-contract GEMMs; keep compile/check failures, never substitute a backend."""
import argparse,json,subprocess,sys,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--shape',nargs=3,type=int,default=[4096]*3)
    p.add_argument('--clock-mhz',type=float,required=True);p.add_argument('--clock-note',required=True)
    p.add_argument('--deepgemm-root',type=Path,required=True);p.add_argument('--timeout',type=int,default=3600)
    p.add_argument('--cases',nargs='+',default=['dg-auto','tl-base128','tl-k32s4','tl-k16s8','tl-k64s2'])
    p.add_argument('--dtype',choices=['bfloat16','float16'],default='bfloat16');p.add_argument('--cu-count',type=int,default=39)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[]
    for case in a.cases:
        dest=a.out/case
        cmd=[sys.executable,str(HERE/'gemm.py'),case,str(dest),'--shape',*map(str,a.shape),'--dtype',a.dtype,
             '--clock-mhz',str(a.clock_mhz),'--clock-note',a.clock_note,'--cu-count',str(a.cu_count),'--deepgemm-root',str(a.deepgemm_root)]
        (a.out/(case+'.command.json')).write_text(json.dumps(cmd,indent=2))
        try:
            with (a.out/(case+'.log')).open('w') as f:code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
            record=json.loads((dest/'result.json').read_text()) if (dest/'result.json').exists() else dict(status='failed',error='no result.json')
            if code:record['status']='failed'
        except subprocess.TimeoutExpired:record=dict(status='timeout',error='compile or execution timed out')
        row=dict(case=case,status=record['status'],hot_us=record.get('hot',{}).get('median_us'),hot_mfu=record.get('hot',{}).get('mfu'),
                 after_scrub_us=record.get('after_scrub',{}).get('median_us'),after_scrub_mfu=record.get('after_scrub',{}).get('mfu'),error=record.get('error',''))
        rows.append(row)
        (a.out/'summary.json').write_text(json.dumps(rows,indent=2))
        with (a.out/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
        print(json.dumps(row),flush=True)
    return int(any(r['status']!='passed' for r in rows))
if __name__=='__main__':sys.exit(main())
