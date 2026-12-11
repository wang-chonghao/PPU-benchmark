"""Paired AIU cache policies for the fixed 4096^3 TileLang GEMM (PPU 1.5)."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from unittest.mock import patch

CONFIG = dict(tile=[256, 256, 128], stages=2, threads=512)
CASES = {"tl-l2-kp1": 1, "tl-bypass-kp6": 6}


def change_policy(ir, kp):
    # SDK 2.2: final two i32 operands encode cache policy and prefetch.
    if kp not in (1, 6):
        raise ValueError("expected kp1 or kp6")
    calls = [line for line in ir.splitlines() if "call void @llvm.ppu.vmem.aiu.ld.tsm.tile(" in line]
    if len(calls) != 4 or any("i32 1, i32 1)" not in line for line in calls):
        raise ValueError("expected four kp1/pref128 AIU sites (A/B prologue + steady state)")
    return re.sub(r"(?m)(call void @llvm\.ppu\.vmem\.aiu\.ld\.tsm\.tile\([^\n]*)i32 1, i32 1\)",
                  rf"\g<1>i32 {kp}, i32 1)", ir)


def instructions(dump):
    # Compare machine instructions including register operands, ignoring raw encoding.
    return re.findall(r"(?m)^\s*[0-9a-f]+:[ \t]+(?:[0-9a-f]{2}[ \t]+)+([^\n]+)", dump)


def build_pair(code, folder, compiler, options):
    folder = Path(folder).resolve()
    folder.mkdir(exist_ok=False)
    sdk_bin = Path(shutil.which(str(compiler)) or str(compiler)).absolute().parent

    def run(tool, *args):
        return subprocess.run([str(sdk_bin / tool), *args], cwd=folder, check=True,
                              stdout=subprocess.PIPE, text=True).stdout

    (folder / "kernel.hg").write_text(code)
    run("hgcc", "-x", "hg", "-hgbin", "-O3", "-lineinfo", "-arch=ppu_15", "--keep",
        "-std=c++20", *options, "-o", "original.hgbin", "kernel.hg")
    bc, = folder.glob("*-ppu-opt-ppu0015.bc")
    ld, = folder.glob("*.out.ld.lk")
    ir = run("llvm-dis", bc.name, "-o", "-")
    reference = None
    hashes = {}
    for kp in (1, 6):
        name = f"kp{kp}"
        (folder / (name + ".ll")).write_text(change_policy(ir, kp))
        run("llc", name + ".ll", "-march=ppu", "-mcpu=ppu0015", "--fmad=true",
            "-ppu-simt-branch=true", "-filetype=obj", "-o", name + ".o")
        run("lld", "-flavor", "gnu", "-allow-inputs-empty", "--emit-ppu-relocs",
            "-o", name + ".hgbin", name + ".o", "-T", ld.name, "--build-id=sha1")
        dump = run("llvm-objdump", "-d", "--mcpu=ppu0015", name + ".hgbin")
        (folder / (name + ".pasm")).write_text(dump)
        ops = instructions(dump)
        loads = [op for op in ops if "vmem.aiu.ld" in op]
        if len(loads) != 4 or any(f".{name}.pref128" not in op for op in loads):
            raise RuntimeError(f"unexpected AIU policy in {name}: {loads}")
        if not any("v.mma.f32.f16" in op for op in ops) or "<unknown>" in dump:
            raise RuntimeError("missing FP16 MMA or incomplete disassembly")
        if kp == 1:
            reference = ops
            stock = instructions(run("llvm-objdump", "-d", "--mcpu=ppu0015", "original.hgbin"))
        elif [op.replace(".kp6.", ".kp1.") if "vmem.aiu.ld" in op else op for op in ops] != reference:
            raise RuntimeError("instructions differ beyond the four AIU policy fields")
        hashes[name] = hashlib.sha256((folder / (name + ".hgbin")).read_bytes()).hexdigest()
    audit = dict(instructions=len(reference), aiu_sites=4, hgbin_sha256=hashes,
                 source_sha256=hashlib.sha256(code.encode()).hexdigest(),
                 normalized_pasm_sha256=hashlib.sha256("\n".join(reference).encode()).hexdigest(),
                 original_matches_kp1=(stock == reference), only_aiu_policy_changed=True)
    (folder / "audit.json").write_text(json.dumps(audit, indent=2))
    return audit


def compile_case(tile_kernel, case, out, record):
    from tilelang.contrib import hgcc
    folder = out / "aiu"
    kp = CASES[case]

    def compile_ppu(code, target=None, options=None, verbose=False):
        templates = hgcc.TILELANG_TEMPLATE_PATH or Path(hgcc.__file__).resolve().parents[2] / "src"
        if not hgcc.ACTLIZE_INCLUDE_DIR:
            raise RuntimeError("this pair requires the native PPU ACTLIZE headers")
        flags = ["-I" + str(templates), "-I" + str(hgcc.ACTLIZE_INCLUDE_DIR), "-DPPU_DEFAULT"]
        record["pair_audit"] = build_pair(code, folder, hgcc.get_hgcc_compiler(), flags + list(options or []))
        record["selected_policy"] = f"kp{kp}"
        return (folder / f"kp{kp}.hgbin").read_bytes()

    with patch.object(hgcc, "compile_ppu", compile_ppu):
        result = tile_kernel(4096, 4096, 4096, "float16", CONFIG, True)
    if "pair_audit" not in record:
        raise RuntimeError("TileLang skipped the audited compiler callback; check cache/backend")
    return result
