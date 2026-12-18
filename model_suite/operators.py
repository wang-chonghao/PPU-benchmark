"""Call the pinned image directly. All reference work and packing stay outside events."""
import importlib

import torch

from catalog import indices

BF, FP, I32 = torch.bfloat16, torch.float32, torch.int32
E4 = torch.float8_e4m3fn
LEVELS = (0., .5, 1., 1.5, 2., 3., 4., 6.)


def dispatch(case, x, api):
    p, op = case["params"], case["op"]
    if op in ("bf16", "fp8", "mx4"):
        out = torch.empty(case["outputs"][0], device=x["x"].device, dtype=BF)
        args = (x["x"], x["weight"], out)
        if op != "bf16":
            args = ((x["x"], x["x_scale"]), (x["weight"], x["weight_scale"]))
            args += (out,(1,128,128)) if op == "fp8" else (None, out, x["expert_ids"], x["rows"])

        def call():
            api(*args)
            return (out,)
        return call
    if op in ("rms", "gemma"):
        layer = api(x["x"].shape[-1], eps=p["eps"]).to(x["x"]).eval()
        layer.weight.copy_(x["weight"])
        if op == "gemma":
            layer.refresh_gemma_weight()
        return lambda: (layer(x["x"]),)
    if op in ("silu", "situ"):
        layer = api(**p).to(x["x"].device).eval()
        return lambda: (layer(x["x"]),)
    if op == "clamp":
        return lambda: (api(x["x"], p["limit"]),)
    if op == "quant4":
        return lambda: api(x["x"], axis=1)
    if op == "quant8":
        return lambda: api(x["x"], block_size=128)
    if op == "sink":
        return lambda: api(x["mixes"], x["scale"], x["base"], p["r"], p["iters"], p["eps"])
    if op == "pre":
        return lambda: api(x["x"], x["fn"], x["scale"], x["base"], p["r"],
                           p["rms"], p["eps"], p["iters"])[:3]
    if op == "post":
        return lambda: (api(x["x"], x["residual"], x["post"], x["comb"], p["r"]),)
    if op == "sparse":
        return lambda: (api(x["q"], x["kv"], x["indices"], p["scale"], d_v=x["q"].shape[-1],
                            attn_sink=x["sink"], topk_length=x["lengths"])[0],)
    if op == "gqa":
        def attend():
            result = api(x["q"], x["k"], x["v"], x["cu_q"], x["cu_k"],
                         max_seqlen_q=len(x["q"]), max_seqlen_k=len(x["k"]),
                         softmax_scale=p["scale"], causal=True)
            return (result[0] if isinstance(result, (list, tuple)) else result,)
        return attend
    raise ValueError(op)


def make_inputs(case, device, seed):
    op, p, shapes = case["op"], case["params"], case["inputs"]
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand(name, dtype=BF):
        return torch.randn(shapes[name], dtype=dtype, generator=gen, device=device)*0.25

    def ints(values):
        return torch.tensor(values, device=device, dtype=I32)

    if op == "mx4":
        # Same preprocessing as _GroupedNopadWarmupExecutor_fp4. Logical K, 2 values per byte.
        import deep_gemm
        x = dict(expert_ids=ints([0]*p["m"]), rows=ints([p["m"]]))
        for name in ("x", "weight"):
            size = shapes[name]
            x[name] = torch.randint(0, 256, size, device=device, generator=gen, dtype=torch.uint8)
            raw = torch.full((*size[:-1], p["k"]//32), 124, dtype=torch.uint8, device=device)
            x[name+"_scale"] = deep_gemm.preprocess_mxfp4_scales(raw)
        return x
    if op == "fp8":
        return {k: rand(k).to(E4) if k in ("weight","x") else
                torch.exp2(torch.randint(-2,1,shapes[k],device=device,generator=gen).float()) for k in shapes}
    if op == "sparse":
        rows = indices(case)
        length = shapes["indices"][-1]
        return dict(q=rand("q"), kv=rand("kv"), sink=rand("sink", FP),
                    indices=ints([r+[-1]*(length-len(r)) for r in rows]).unsqueeze(1),
                    lengths=ints([len(r) for r in rows]))
    if op == "gqa":
        return dict(q=rand("q"), k=rand("k"), v=rand("v"),
                    cu_q=ints([0,shapes["q"][0]]), cu_k=ints([0,shapes["k"][0]]))
    floats = {"base", "scale", "post", "comb", "mixes", "fn"}
    x = {k: rand(k, FP if k in floats else BF) for k in shapes}
    if op == "pre":
        x["fn"].div_(x["fn"].shape[-1]**.5)
    if op == "rms":
        x["weight"].add_(1)
    return x


def prepare(case, device, seed):
    module, name = case["entry"].split(":")
    api = getattr(importlib.import_module(module), name)
    x = make_inputs(case, device, seed)
    for key, shape in case["inputs"].items():
        if list(x[key].shape) != shape:
            raise RuntimeError(f"{key}: expected {shape}, got {list(x[key].shape)}")
    return x, dispatch(case, x, api)


def unpack(packed):
    lut = torch.tensor(LEVELS)
    n = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    return lut[(n & 7).long()] * (1 - 2 * (n >> 3).float())


def sample(n):
    return sorted({0, n//3, n//2, n-1})


def mix_reference(m, x, p):
    r, eps = p["r"], p["eps"]
    bias, s = x["base"], x["scale"]
    a = torch.sigmoid(m[..., :r]*s[0]+bias[:r])+eps
    b = 2*torch.sigmoid(m[..., r:2*r]*s[1]+bias[r:2*r])
    c = (m[..., 2*r:]*s[2]+bias[2*r:]).unflatten(-1,(r,r)).softmax(-1)+eps
    c = c/(c.sum(-2,keepdim=True)+eps)
    for _ in range(p["iters"]-1):
        for dim in (-1,-2):
            c = c/(c.sum(dim,keepdim=True)+eps)
    return a,b,c


def reference(case, data):
    """Independent FP32 checks. Large GEMMs sample rows & columns, attention samples query rows."""
    p, op = case["params"], case["op"]
    if op in ("mx4","bf16","fp8"):
        rows, cols = sample(p["m"]), sample(p["n"])
        def subset(t, ids):
            return torch.stack([t[i].cpu() for i in ids])
        a = subset(data["x"], rows)
        w = subset(data["weight"][0] if op=="mx4" else data["weight"], cols)
        if op == "mx4":
            a,w = unpack(a)*.125,unpack(w)*.125
        elif op == "fp8":
            a = a.float()*subset(data["x_scale"],rows).repeat_interleave(128,dim=-1)
            ws = subset(data["weight_scale"],[j//128 for j in cols])
            w = w.float()*ws.repeat_interleave(128,dim=-1)
        return (a.float() @ w.float().T,), (rows,cols)
    if op in ("gqa","sparse"):
        rows = sample(len(data["q"]))
        q = data["q"].cpu().float()
        result = []
        if op=="sparse":
            kv = data["kv"][:,0].cpu().float()
            sink = data["sink"].cpu().float()
            ids = indices(case)
        else:
            k,v = [data[key].cpu().float() for key in ("k","v")]
        for i in rows:
            if op=="sparse":
                a = kv[ids[i]]
                scores = q[i] @ a.T * p["scale"]
                probs = torch.cat([scores,sink[:,None]],dim=1).softmax(-1)[:,:-1]
                result.append(probs @ a)
            else:
                end = len(k)-len(q)+i+1
                qr = q[i].view(k.shape[1],-1,q.shape[2])
                scores = qr @ k[:end].permute(1,2,0) * p["scale"]
                result.append((scores.softmax(-1) @ v[:end].transpose(0,1)).reshape_as(q[i]))
        return (torch.stack(result),), (rows,None)
    x = {k:v.cpu().float() for k,v in data.items()}
    a = x.get("x")
    if op in ("rms","gemma"):
        result = (a*torch.rsqrt(a.square().mean(-1,True)+p["eps"])*(x["weight"]+int(op=="gemma")),)
    elif op in ("silu","clamp","situ"):
        gate,up = a.chunk(2,-1)
        if op=="situ":
            gate = p["beta"]*torch.tanh(gate/p["beta"])*gate.sigmoid()
            up = p["linear_beta"]*torch.tanh(up/p["linear_beta"])
        else:
            gate = torch.nn.functional.silu(gate)
            if op=="clamp":
                gate, up = gate.clamp(max=p["limit"]), up.clamp(-p["limit"],p["limit"])
        result = (gate*up,)
    elif op == "sink":
        result = mix_reference(x["mixes"],x,p)
    elif op == "pre":
        scale = torch.rsqrt(a.square().mean(-1,True)+p["rms"])
        pre,post,comb = mix_reference((a @ x["fn"].T)*scale,x,p)
        result = ((pre.unsqueeze(-1)*a.unflatten(-1,(p["r"],-1))).sum(1),comb.flatten(1),post)
    elif op == "post":
        res = x["residual"].unflatten(-1,(p["r"],-1))
        out = x["comb"].unflatten(-1,(p["r"],p["r"])).transpose(1,2) @ res
        result = ((a[:,None]*x["post"][:,:,None]+out).flatten(1),)
    elif op in ("quant4","quant8"):
        groups = a.unflatten(-1,(-1,p["group"]))
        peak = groups.abs().amax(-1)
        if op=="quant8":
            scale = peak.clamp_min(1e-4)/448
            result = ((groups/scale.unsqueeze(-1)).clamp(-448,448).flatten(1).to(E4).float(),scale)
        else:
            power = torch.ceil(torch.log2(peak.clamp_min(1e-10)/6))
            f = (groups/torch.exp2(power).unsqueeze(-1)).flatten(1)
            lut = torch.tensor(LEVELS)
            lo = torch.bucketize(f.abs(), (lut[1:]+lut[:-1])/2)
            for i in (1,3,5):
                lo[f.abs()==(LEVELS[i]+LEVELS[i+1])/2] = i+1
            result = (lut[lo]*f.sign(),power+127)
    else:
        raise ValueError(op)
    return result, None


def validate(case, outputs, expected):
    refs, selection = expected
    op = case["op"]
    dtypes = {"quant8":(E4,FP), "quant4":(torch.uint8,torch.uint16),
              "sink":(FP,FP,FP), "pre":(BF,FP,FP)}.get(op,(BF,))
    if len(outputs)!=len(refs) or len(outputs)!=len(case["outputs"]):
        raise ValueError("wrong output count")
    errors = []
    for i,(t,ref,shape,dtype) in enumerate(zip(outputs,refs,case["outputs"],dtypes)):
        if list(t.shape)!=shape or t.dtype!=dtype:
            raise ValueError(f"wrong output {i}: {list(t.shape)} {t.dtype}, expected {shape} {dtype}")
        if t.is_floating_point() and not torch.isfinite(t.float()).all().item():
            raise ValueError("non-finite output")
        if selection:
            rows, cols = selection
            t = torch.stack([t[j].cpu() for j in rows])
            if cols is not None:
                t = t[:,cols]
        t = t.cpu()
        if op=="quant4":
            t = unpack(t) if i==0 else t.contiguous().view(torch.uint8)
        actual = t.float()
        atol,rtol = (0.,0.) if op=="quant4" else (1e-6,.001) if op=="quant8" and i else (
            (1e-5,.14) if op=="quant8" else (.02,.04) if op in ("bf16","fp8","mx4","pre") else (.003,.025))
        torch.testing.assert_close(actual,ref,atol=atol,rtol=rtol)
        errors.append(float((actual-ref).abs().max()))
    return dict(max_abs_error=errors, sampled=selection, scope="primary outputs")
