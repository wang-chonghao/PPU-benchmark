"""Inventory retained SDK assembly. Does not replace control/data-flow review.

Usage: python gemm_calibration/audit_pasm.py BUILD_DIR
The build must retain compiler/*.s. No device is queried or executed.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path


def inspect(text):
    rows=[]
    for section in re.split(r'(?=^\s*\.section\s+\.text\.kernel\.)',text,flags=re.M)[1:]:
        header=section.splitlines()[0]
        match=re.search(r'_Z5probeILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE\w*',header)
        if not match or not re.search(r'^BB\d+_\d+:',section,re.M):continue
        u,slots,height,mode=map(int,match.groups())
        lines=section.splitlines()
        loads=[i for i,l in enumerate(lines) if re.match(r'\s*tsm\.ld\.swzl\.',l)]
        labels={m.group(1):i for i,l in enumerate(lines) if (m:=re.match(r'(BB\d+_\d+):',l))}
        backedges=[]
        for i,line in enumerate(lines):
            if re.match(r'\s*(?:s|simt)\.(?:r?cbr)',line):
                targets=re.findall(r'BB\d+_\d+',line)
                for target in targets:
                    if target in labels and labels[target]<i:backedges.append((labels[target],i))
        loops=[(a,b) for a,b in backedges if loads and all(a<=i<=b for i in loads)]
        body=min(loops,key=lambda ab:ab[1]-ab[0]) if loops else None
        first_wait=None
        if loads:
            first_wait=next((i for i in range(loads[0],len(lines)) if re.match(r'\s*s.wait\s+tsmcnt',lines[i])),len(lines))
        retained=(len(loads)==slots and body is not None) if mode in (1,4) else len(loads)==0
        rows.append(dict(kernel=match.group(0),repeat=u,slots=slots,height=height,mode=mode,
            static_matrix_loads=len(loads),expected_matrix_loads_per_batch=slots if mode in (1,4) else 0,
            all_matrix_loads_in_backedge=body is not None,
            matrix_loads_before_first_tsm_wait=sum(i<first_wait for i in loads) if loads else 0,
            inventory_passed=retained,
            status='COUNT_INVENTORY_ONLY_MANUAL_REVIEW_REQUIRED',
            review=['loop executes steps * repeat batches', 'each load executes once per batch on tested branch',
                    'runtime addresses distinct within warp; same flag changes only cross-warp addresses',
                    'loaded registers feed checksum; no spill', 'AIU copies loop and wait ordering',
                    'scalar-mode four loads per fragment; final copy validation outside measured loop']))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('build',type=Path);a=p.parse_args()
    files=sorted((a.build/'compiler').glob('*.s'))
    if not files:raise SystemExit('No retained compiler/*.s; rebuild with current native.py')
    kernels=[]
    for file in files:kernels.extend(inspect(file.read_text()))
    if not kernels:raise SystemExit('Unrecognized SDK assembly; manual audit required')
    manifest=json.loads((a.build/'manifest.json').read_text())
    binary_counts={}
    disassembly=a.build/'pasm.stdout'
    if not disassembly.exists():raise SystemExit('Missing final-binary disassembly')
    for section in disassembly.read_text().split('Disassembly of section .text.kernel.')[1:]:
        binary_counts[section.split(':')[0]]=len(re.findall(r'\btsm\.ld\.swzl\.',section))
    for row in kernels:
        row['final_binary_matrix_loads']=binary_counts.get(row['kernel'])
        row['inventory_passed'] &= row['final_binary_matrix_loads']==row['static_matrix_loads']
    result=dict(protocol=manifest.get('protocol'),binary_sha256=manifest['binary_sha256'],
                assembly_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},kernels=kernels)
    (a.build/'pasm-inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'{len(kernels)} kernel inventories; {sum(not r["inventory_passed"] for r in kernels)} count failures')
    print('This is NOT a calibration approval. Follow docs/TSM_STREAM_V2.md before making pasm-review.json.')
    if any(not r['inventory_passed'] for r in kernels):raise SystemExit(1)


if __name__=='__main__':main()
