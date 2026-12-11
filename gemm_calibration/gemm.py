"""Same-contract official DeepGEMM and TileLang realizations of GTSim schedules."""
import argparse,hashlib,importlib.metadata,json,math,os,statistics,subprocess,sys,time
from pathlib import Path
if __name__ == '__main__' and not __package__:
    import aiu_l2
else:
    from gemm_calibration import aiu_l2
HERE=Path(__file__).resolve().parent
PIN='5876d9b77cc134bf9fe399d72f7b4c6cba707d23'
CASES={
 **{case:aiu_l2.CONFIG for case in aiu_l2.CASES},
 'tl-base128':dict(tile=[128,128,32],stages=3,threads=128),
 'tl-k32s4':dict(tile=[256,256,32],stages=4,threads=512),
 'tl-k16s8':dict(tile=[256,256,16],stages=8,threads=512),
 'tl-k64s2':dict(tile=[256,256,64],stages=2,threads=512),
 'tl-k16s2':dict(tile=[256,256,16],stages=2,threads=512),
 'tl-k16s4':dict(tile=[256,256,16],stages=4,threads=512),
 'tl-k32s2':dict(tile=[256,256,32],stages=2,threads=512),
 'dg-auto':dict(backend='official_native_cpp_auto'),
}
def save(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rates(m,n,k,us,peak):
    if min(m,n,k,us,peak)<=0:raise ValueError('positive dimensions, timing and peak required')
    tflops=2*m*n*k/us/1e6
    return dict(tflops=tflops,mfu=tflops/peak)

def tile_definition(m,n,k,dtype,cfg):
    import tilelang
    import tilelang.ppu.language as T
    bm,bn,bk=cfg['tile'];stages=cfg['stages'];threads=cfg['threads']
    if m%bm or n%bn or k%bk:raise ValueError('this benchmark requires exact tile divisibility')
    @T.prim_func
    def kernel(A:T.Tensor((m,k),dtype),B:T.Tensor((k,n),dtype),C:T.Tensor((m,n),'float32')):
        with T.Kernel(n//bn,m//bm,threads=threads) as (bx,by):
            a=T.alloc_shared((bm,bk),dtype)
            b=T.alloc_shared((bk,bn),dtype)
            c=T.alloc_fragment((bm,bn),'float32')
            T.clear(c)
            for ki in T.Pipelined(k//bk,num_stages=stages):
                T.copy(A[by*bm,ki*bk],a)
                T.copy(B[ki*bk,bx*bn],b)
                T.gemm(a,b,c)
            T.copy(c,C[by*bm,bx*bn])
    return kernel

def tile_kernel(m,n,k,dtype,cfg,aiu):
    import tilelang
    kernel=tile_definition(m,n,k,dtype,cfg)
    compiled=tilelang.compile(kernel,target={'kind':'ppu','arch':'ppu_15'},execution_backend='tvm_ffi',
                              pass_configs={'tl.disable_aiu_lower':not aiu,'tl.disable_ldmat_swzl':False})
    return kernel,compiled

def main():
    p=argparse.ArgumentParser();p.add_argument('case',choices=CASES);p.add_argument('out',type=Path)
    p.add_argument('--shape',nargs=3,type=int,default=[4096]*3);p.add_argument('--dtype',choices=['float16','bfloat16'],default='bfloat16')
    p.add_argument('--threads',type=int);p.add_argument('--aiu-off',action='store_true');p.add_argument('--profile-one',action='store_true')
    p.add_argument('--clock-mhz',type=float,required=True);p.add_argument('--clock-note',required=True);p.add_argument('--cu-count',type=int,default=39)
    p.add_argument('--fp16-flops-per-cu-cycle',type=float,default=8192)
    p.add_argument('--deepgemm-root',type=Path);p.add_argument('--samples',type=int,default=7);p.add_argument('--repeats',type=int,default=20)
    a=p.parse_args()
    if a.case in aiu_l2.CASES:
        if a.shape != [4096]*3 or a.dtype != 'float16' or a.threads or a.aiu_off:
            p.error('AIU pair requires --dtype float16, 4096^3, default threads and AIU enabled')
    if min(*a.shape,a.clock_mhz,a.cu_count,a.samples,a.repeats,a.fp16_flops_per_cu_cycle)<=0:p.error('positive sizes, frequency, peak and repetitions required')
    a.out.mkdir(parents=True,exist_ok=False)
    os.environ['TILELANG_CACHE_DIR']=str(a.out.resolve()/'tilelang-cache');os.environ['TILELANG_DISABLE_CACHE']='1'
    record=dict(case=a.case,shape=a.shape,dtype=a.dtype,output_dtype='float32',clock_mhz=a.clock_mhz,clock_note=a.clock_note,
                environment={k:v for k,v in os.environ.items() if k.startswith('DG_') or k=='SAIL_DEEPGEMM_LUT_PATH'},cu_count=a.cu_count,flops_per_cu_cycle=a.fp16_flops_per_cu_cycle,status='started',source_sha256=sha(Path(__file__)),visibility=os.environ.get('CUDA_VISIBLE_DEVICES'))
    try:
        import torch
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32=False
        prop=torch.cuda.get_device_properties(0)
        if prop.multi_processor_count!=a.cu_count:raise ValueError('runtime CU count differs from MFU denominator; pass --cu-count explicitly')
        record.update(device=str(prop),torch=str(torch.__version__),capability=list(torch.cuda.get_device_capability(0)))
        with (a.out/'ppu-smi.txt').open('w') as f:subprocess.run(['ppu-smi','-q'],stdout=f,stderr=subprocess.STDOUT,check=True)
        m,n,k=a.shape;dtype=getattr(torch,a.dtype);cfg=dict(CASES[a.case])
        if a.threads:cfg['threads']=a.threads
        record['configuration']=cfg
        if a.case=='dg-auto':
            if a.dtype!='bfloat16' or a.aiu_off or a.threads:p.error('dg-auto requires BF16 and unchanged official auto configuration')
            if not a.deepgemm_root:raise ValueError('--deepgemm-root is required to audit the installed official build')
            rev=subprocess.check_output(['git','-C',str(a.deepgemm_root),'rev-parse','HEAD'],text=True).strip()
            if rev!=PIN:raise ValueError(f'expected DeepGEMM commit {PIN}, got {rev}')
            import deep_gemm
            record.update(deepgemm_commit=rev,deepgemm_module=deep_gemm.__file__,deepgemm_module_sha256=sha(Path(deep_gemm.__file__)))
            binaries=list(Path(deep_gemm.__file__).parent.rglob('*.so'))
            record['deepgemm_binaries']={str(x):sha(x) for x in binaries}
            # The installation must have been built from the recorded checkout; see manual.
            launch_backend=lambda x,y,z:deep_gemm.bf16_gemm_nt(x,y,z)
        else:
            if a.case in aiu_l2.CASES:
                prim,compiled=aiu_l2.compile_case(tile_kernel,a.case,a.out,record)
            else:
                prim,compiled=tile_kernel(m,n,k,a.dtype,cfg,not a.aiu_off)
            import tilelang
            from tilelang import tvm
            record['tilelang']=dict(version=str(getattr(tilelang,'__version__','unknown')),module=tilelang.__file__)
            (a.out/'input.tir').write_text(prim.script(),encoding='utf-8')
            (a.out/'kernel.ppu.cc').write_text(compiled.get_kernel_source(),encoding='utf-8')
            art=compiled.artifact
            if art is None or art.device_mod is None:raise RuntimeError('missing device IR artifact; cannot pair this result with GTSim')
            (a.out/'device.json').write_text(tvm.ir.save_json(art.device_mod),encoding='utf-8')
            (a.out/'device.tir').write_text(art.device_mod.script(),encoding='utf-8')
            record['artifacts']={name:sha(a.out/name) for name in ['input.tir','kernel.ppu.cc','device.json','device.tir']}
            launch_backend=compiled
        # Shared mathematical inputs, although official NT and DSL NN use different B storage layouts.
        gen=torch.Generator().manual_seed(20261207)
        ha=torch.randint(-2,3,(m,k),generator=gen).to(dtype)
        hb=torch.randint(-2,3,(k,n),generator=gen).to(dtype)
        out=torch.full((m,n),float('nan'),device='cuda',dtype=torch.float32)
        def operands(x,y):return x.cuda(),(y.T.contiguous() if a.case=='dg-auto' else y).cuda()
        aa,bb=operands(ha,hb)
        launch_backend(aa,bb,out);torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu(),ha.float()@hb.float(),rtol=0,atol=0)
        record['integer_check']='all_elements_exact'
        # Validate actual quantized inputs against CPU FP32, not the original pre-cast values.
        ha=(torch.randn((m,k),generator=gen)/math.sqrt(k)).to(dtype)
        hb=torch.randn((k,n),generator=gen).to(dtype)
        aa,bb=operands(ha,hb);out.fill_(float('nan'))
        launch_backend(aa,bb,out);torch.cuda.synchronize()
        ref=ha.float()@hb.float();actual=out.cpu()
        record['random_max_abs']=float((actual-ref).abs().max())
        torch.testing.assert_close(actual,ref,rtol=1e-3,atol=1e-3)
        record['random_check']=dict(status='passed',rtol=1e-3,atol=1e-3,elements=m*n)
        def launch():launch_backend(aa,bb,out)
        for _ in range(20):launch()
        torch.cuda.synchronize()
        if a.profile_one:
            api=torch.cuda.cudart();torch.cuda.check_error(api.cudaProfilerStart());launch();torch.cuda.synchronize();torch.cuda.check_error(api.cudaProfilerStop())
            record.update(status='profiled',profiled_calls=1);return
        def measure(repeats):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):launch()
            end.record();end.synchronize();return start.elapsed_time(end)*1000/repeats
        hot=[measure(a.repeats) for _ in range(a.samples)]
        scrub=torch.empty(512<<20,device='cuda',dtype=torch.uint8)
        cold=[]
        for s in range(a.samples):
            scrub.fill_(s);torch.cuda.synchronize();cold.append(measure(1))
        peak=a.cu_count*a.clock_mhz*1e6*a.fp16_flops_per_cu_cycle/1e12
        record.update(status='passed',peak_tflops=peak,peak_source='8192 FLOP/CU/cycle assumption times actual requested CU count/frequency; override supported',
                      hot_us=hot,after_scrub_us=cold,scrub_bytes=scrub.numel(),hot_launches_per_sample=a.repeats,
                      hot=dict(median_us=statistics.median(hot),**rates(m,n,k,statistics.median(hot),peak)),
                      after_scrub=dict(median_us=statistics.median(cold),**rates(m,n,k,statistics.median(cold),peak)))
    except BaseException as exc:
        record.update(status='failed',error=repr(exc));raise
    finally:save(a.out/'result.json',record)
if __name__=='__main__':main()
