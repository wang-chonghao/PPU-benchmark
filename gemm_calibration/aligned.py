"""Offline build and audit of explicit register-prefetch GEMM (no card needed)."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(pasm):
    # Final hgobjdump text, not source-level instruction estimates.
    functions = re.split(r'(?m)^Disassembly of section \.text\.kernel\.', pasm)[1:]
    result=[]
    for section in functions:
        name=section.splitlines()[0].strip().rstrip(':')
        if 'aligned_gemm' not in name:
            continue
        lines=[line for line in section.splitlines() if re.search(r'\b(?:tsm\.ld\.swzl|v\.mma\.)',line)]
        tokens=['read' if 'tsm.ld.swzl' in x else 'mma' for x in lines]
        result.append(dict(name=name,matrix_reads=tokens.count('read'),mma=tokens.count('mma'),
                           matrix_reads_before_first_mma=tokens[:tokens.index('mma')].count('read'),
                           instruction_order=tokens))
    if len(result)!=2 or any(x['matrix_reads']!=32 or x['mma']!=64 for x in result):
        raise ValueError('Unexpected final PASM structure; manually review before using counts')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tilelang',type=Path,required=True,help='source tree containing src/tl_templates/ppu and 3rdparty/actlize/include')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for dtype in ('fp16','bf16'):
        dest=a.out/dtype; dest.mkdir()
        binary=dest/'gemm'
        command=['hgcc','-O3','-std=c++20','-arch=ppu_15','-x','hg','-lineinfo','--keep','--keep-dir',str(dest),
                 '-DPPU_DEFAULT',f'-DALIGNED_BF16={int(dtype=="bf16")}',
                 '-I'+str(a.tilelang/'src'),'-I'+str(a.tilelang/'3rdparty/actlize/include'),
                 str(HERE/'aligned_gemm.cu'),'-o',str(binary)]
        with (dest/'compile.log').open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
        for option,name in (('--dump-isa','kernel.pasm'),('--dump-resource-usage=all','resources.txt')):
            text=subprocess.check_output(['hgobjdump',option,str(binary)],text=True)
            (dest/name).write_text(text,encoding='utf-8')
        records.append(dict(dtype=dtype,command=command,binary_sha256=sha(binary),
                            functions=audit((dest/'kernel.pasm').read_text()),
                            resources=(dest/'resources.txt').read_text()))
    report=dict(source_sha256=sha(HERE/'aligned_gemm.cu'),compiler=subprocess.check_output(['hgcc','--version'],text=True),
                records=records,hardware_execution='not performed by build/audit',
                required_manual_checks=['register producer/consumer ordering','no spill','runtime numerical tests before timing'])
    (a.out/'audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':main()
