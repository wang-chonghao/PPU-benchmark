"""Single-rank model operator contracts. Pure Python; no SDK imports."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "sources.json").read_bytes())
MODELS = LOCK["models"]
DEEP = ("v4", "v41")
DG = "srt/layers/deep_gemm_wrapper/entrypoint.py"
HC = "kernels/ops/layernorm/mhc.py"
LN = "srt/layers/layernorm.py"
ACT = "srt/layers/activation.py"
PPU = "srt/hardware_backend/sail/attention/"
SYMBOL = {
    "bf16": (DG, "gemm_nt_bf16bf16bf16"),
    "fp8": (DG, "gemm_nt_f8f8bf16"),
    "mx4": (DG, "grouped_gemm_nt_f4f4bf16_nopad"),
    "quant4": ("srt/layers/quantization/ppu_mxfp4_utils.py", "downcast_to_mxfp4"),
    "quant8": ("kernels/ops/quantization/act_quant_tilelang.py", "act_quant"),
    "rms": (LN, "RMSNorm"), "gemma": (LN, "GemmaRMSNorm"),
    "silu": (ACT, "SiluAndMul"), "situ": (ACT, "SituAndMul"),
    "clamp": ("srt/layers/moe/moe_runner/ppu_deepgemm_moe.py", "_swiglu_silu_clamp_mul"),
    "pre": (HC, "hc_pre"), "post": (HC, "hc_post"), "sink": (HC, "hc_split_sinkhorn"),
    "sparse": (PPU+"flash_mla.py", "flash_mla_sparse_fwd"),
    "gqa": (PPU+"flash_attention.py", "flash_attn_varlen_func"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def cases():
    result = []
    for model, spec in MODELS.items():
        c = spec["dims"]
        h, heads = c["hidden_size"], c["num_attention_heads"]
        d = c.get("head_dim")
        rank = c.get("q_lora_rank")
        moe = c.get("moe_intermediate_size")
        inner = c.get("intermediate_size", moe)
        expert = c.get("routed_expert_hidden_size", h)
        norm = "gemma" if model == "qwen" else "rms"

        def add(op, name, scenario, inputs, outputs, **params):
            path, fn = SYMBOL[op]
            result.append(dict(id=f"{model}__{name}__{op}__{scenario}", model=model,
                               role=name, scenario=scenario, tp=1, op=op,
                               entry="sglang."+path[:-3].replace("/", ".")+":"+fn,
                               model_source=spec["source"], source_sha256=LOCK["files"][path],
                               config_sha256=spec["sha256"], image_digest=LOCK["digest"],
                               inputs=inputs, outputs=outputs, params=params))

        for t in (1, 32, 256, 1024):
            ts = f"t{t}"

            def linear(name, k, n, route=False):
                # One operator per call. Alternative precisions are separate cases.
                for op in (("bf16", "mx4") if route else
                           ("bf16",) if model == "glm" else ("bf16", "fp8")):
                    shapes = {"x":[t,k], "weight":[n,k]}
                    if op == "fp8":
                        shapes.update(x_scale=[t,k//128], weight_scale=[(n+127)//128,k//128])
                    if op == "mx4":
                        shapes = dict(x=[t,k//2], weight=[1,n,k//2], x_scale=[t,k//64],
                                      weight_scale=[1,n,k//64], expert_ids=[t], rows=[1])
                    add(op, name, f"expert_m{t}" if route else ts, shapes, [[t,n]],
                        m=t, n=n, k=k, scope="one_expert" if route else "projection")

            def rms(name, rows, width):
                add(norm, name, ts, dict(x=[rows,width],weight=[width]), [[rows,width]],
                    eps=c["rms_norm_eps"])

            rms("input_norm", t, h)
            if model in DEEP:
                linear("q_a", h, rank)
                linear("kv", h, d)
                linear("qkv_a_fused", h, rank+d)
                linear("q_b", rank, heads*d)
                linear("o_b", c["o_groups"]*c["o_lora_rank"], h)
                linear("index_q", rank, c["index_n_heads"]*c["index_head_dim"])
                rms("q_norm", t, rank)
                rms("kv_norm", t, d)
                r = c["hc_mult"]
                mix = r*(r+2)
                params = dict(r=r, iters=c["hc_sinkhorn_iters"], eps=c["hc_eps"])
                add("sink", "hc", ts, dict(mixes=[1,t,mix], scale=[3], base=[mix]),
                    [[1,t,r],[1,t,r],[1,t,r,r]], **params)
                add("pre", "hc", ts, dict(x=[t,r*h], fn=[mix,r*h], scale=[3], base=[mix]),
                    [[t,h],[t,r*r],[t,r]], rms=c["rms_norm_eps"], **params)
                add("post", "hc", ts, dict(x=[t,h], residual=[t,r*h], post=[t,r], comb=[t,r*r]),
                    [[t,r*h]], r=r)
                if t >= 32:
                    add("quant8", "hidden", ts, dict(x=[t,h]), [[t,h],[t,h//128]], group=128)
            elif model in ("qwen", "glm"):
                gate = int(c.get("attn_output_gate", False))
                linear("qkv", h, (heads*(1+gate)+2*c["num_key_value_heads"])*d)
                linear("o_proj", heads*d, h)
                if model == "qwen":
                    rms("q_norm", t*heads, d)
                    rms("k_norm", t*c["num_key_value_heads"], d)
                    kd = c["linear_key_head_dim"] * c["linear_num_key_heads"]
                    vd = c["linear_value_head_dim"] * c["linear_num_value_heads"]
                    linear("gdn_in_qkvz", h, 2*(kd+vd))
                    linear("gdn_in_ba", h, 2*c["linear_num_value_heads"])
                    linear("gdn_out", vd, h)
            else:
                kv = c["kv_lora_rank"]
                vd = heads*c["v_head_dim"]
                linear("mla_qkv_a", h, rank+kv+c["qk_rope_head_dim"])
                linear("mla_q_b", rank, heads*(c["qk_nope_head_dim"]+c["qk_rope_head_dim"]))
                if c["mla_use_output_gate"]:
                    linear("mla_gate", h, vd)
                linear("mla_o", vd, h)
                rms("mla_q_norm", t, rank)
                rms("mla_kv_norm", t, kv)
                kd = c["linear_attn_config"]["num_heads"]*c["linear_attn_config"]["head_dim"]
                linear("kda_qkvg", h, 4*kd)
                linear("kda_out", kd, h)
                linear("latent_in", h, expert)
                linear("latent_out", expert, h)
                if c["latent_moe_use_norm"]:
                    rms("latent_norm", t, expert)
            if moe:
                linear("expert_gate_up", expert, 2*moe, True)
                linear("expert_down", moe, expert, True)
                add("quant4", "expert_input", f"expert_m{t}", dict(x=[t,expert]),
                    [[t,expert//2],[t,expert//64]], group=32)
            if model in ("glm", "kimi"):
                linear("dense_gate_up", h, inner*2)
                linear("dense_down", inner, h)
            else:
                width = c.get("shared_expert_intermediate_size", moe)
                linear("shared_gate_up", h, width*2)
                linear("shared_down", width, h)
            act = "situ" if model == "kimi" else "clamp" if model in DEEP else "silu"
            opts = dict(beta=c["activation_situ_beta"], linear_beta=c["activation_situ_linear_beta"]) if (
                act=="situ") else dict(limit=c["swiglu_limit"]) if act=="clamp" else {}
            width = moe or inner
            add(act, "ffn", f"expert_m{t}" if moe else ts, dict(x=[t,2*width]), [[t,width]], **opts)

        if model in ("glm","qwen"):
            for q,kv in ((1,8192),(128,128),(1024,1024),(256,8192)):
                kh = c["num_key_value_heads"]
                add("gqa","attention",f"q{q}_kv{kv}",
                    dict(q=[q,heads,d],k=[kv,kh,d],v=[kv,kh,d],cu_q=[2],cu_k=[2]),
                    [[q,heads,d]], batch=1, causal=True, scale=d**-0.5)
        if model in DEEP:
            for q in (128, 1024):
                for ratio in sorted(set(c["compress_ratios"])):
                    # Last q positions of an 8192-token context. Explicit, compact test pool.
                    ctx, window = 8192, c["sliding_window"]
                    top = min(c["index_topk"], ctx//ratio) if ratio else 0
                    pool = ctx + (ctx//ratio if ratio else 0)
                    add("sparse","attention",f"q{q}_kv{ctx}_r{ratio}",
                        dict(q=[q,heads,d],kv=[pool,1,d],indices=[q,1,window+top],
                             sink=[heads],lengths=[q]), [[q,heads,d]], ratio=ratio,
                        window=window, top=top, context=ctx, scale=d**-0.5)
    return result


def indices(case):
    p = case["params"]
    end, r = p["context"], p["ratio"]
    rows = []
    for pos in range(end-case["inputs"]["q"][0]+1, end+1):
        row = list(range(pos-p["window"], pos))
        if r:
            row.extend(end+i for i in range(max(0,pos//r-p["top"]), pos//r))
        rows.append(row)
    return rows


def write_table(path):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["case","checkpoint","TP","role","scenario","entry","input_shapes","output_shapes",
                         "parameters","dtype_contract","model_file"])
        for c in cases():
            writer.writerow([c["id"], MODELS[c["model"]]["repo"], 1, c["role"], c["scenario"],
                             c["entry"], json.dumps(c["inputs"]), json.dumps(c["outputs"]),
                             json.dumps(c["params"]), LOCK["dtypes"][c["op"]], c["model_source"]])


if __name__ == "__main__":
    write_table(HERE/"shapes.csv")
