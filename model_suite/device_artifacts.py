"""Read-only inspection of SDK ELF containers and HG binary objects. No device required."""
from pathlib import Path
import mmap, struct, hashlib, subprocess, json, sys
def images(f):
    if not f.stat().st_size:return
    with f.open('rb') as fd,mmap.mmap(fd.fileno(),0,access=mmap.ACCESS_READ) as m:
        off=0
        while True:
            pos=m.find(b'\x7fELF\x02\x01',off)
            if pos<0:return
            off=pos+6
            if len(m)-pos<64:continue
            _,typ,arch,ver,entry,ph,sh,flags,hs,pe,np,se,ns,ni=struct.unpack_from('<16sHHIQQQIHHHHHH',m,pos)
            if not (hs==64 and se==64 and 0<ni<ns and sh+64*ns<=len(m)-pos and arch==270):continue
            sec=[struct.unpack_from('<IIQQQQIIQQ',m,pos+sh+64*i) for i in range(ns)]
            a=pos+sec[ni][4];b=a+sec[ni][5]
            end=max([sh+64*ns,ph+pe*np]+[s[4]+s[5] for s in sec if s[1]!=8])
            if b>len(m) or pos+end>len(m):continue
            names=[m[a+s[0]:m.find(b'\0',a+s[0],b)].decode(errors='replace') for s in sec if a+s[0]<b and m.find(b'\0',a+s[0],b)>=0]
            code=[k for k in names if k.startswith('.text.') or 'kernel.' in k]
            yield dict(offset=pos,size=end,flags=hex(flags),machine=arch,sections=code,labels=names[:5]),m[pos:pos+end]
def collect(f,out,disassemble=True):
    items=[]
    for item,data in images(f):
        h=hashlib.sha256(data).hexdigest()
        item.update(sha256=h)
        if disassemble and item['flags']=='0x3011':
            sub=out/h
            sub.mkdir(parents=True,exist_ok=True)
            obj=sub/'object.hgbin'
            if not obj.exists():obj.write_bytes(data)
            for mode,target in [('--dump-isa','kernel.pasm'),('--dump-resource-usage=all','resources.txt')]:
                dest=sub/target
                if not dest.is_file() or dest.stat().st_size==0:
                    proc=subprocess.run(['hgobjdump',mode,str(obj)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                    if proc.returncode or not proc.stdout:
                        item[target+'_error']=proc.stderr.decode(errors='replace')[:500]
                        continue
                    dest.write_bytes(proc.stdout)
                item[target]=hashlib.sha256(dest.read_bytes()).hexdigest()
        items.append(item)
    return dict(file=f.name,objects=items)
if __name__=='__main__':
    for file in sys.argv[1:]:
        print(json.dumps(collect(Path(file),None,False)))
