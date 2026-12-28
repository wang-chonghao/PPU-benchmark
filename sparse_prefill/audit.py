"""Gate the actual shared library, not a separately compiled device-only kernel."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import sys

# Digest of disassembled 64-bit instruction words including trailing padding.
EXPECTED = "47ec78f9253a427eeb381550d8f90dc945932d4af12dbe7203ce42c8dc473e59"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(folder):
    report = (folder / "onebank.res").read_text()
    asm = (folder / "onebank.pasm").read_text()
    def field(name):
        values = re.findall(re.escape(name) + r":\s*(\d+)", report)
        if len(values) != 1:
            raise ValueError(f"expected one {name}, got {values}")
        return int(values[0])
    words = re.findall(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2} ){7}[0-9a-f]{2})", asm, re.M)
    digest = hashlib.sha256(bytes.fromhex("".join(words))).hexdigest()
    ops = Counter(line.split("\t")[1] for line in asm.splitlines()
                  if re.match(r"^\s*[0-9a-f]+:", line) and "\t" in line)
    stats = dict(vreg=field("vreg_number"), stack=field("STACK SIZE"),
                 private=asm.count("%tid"), machine_sha256=digest,
                 so_sha256=sha(folder/"onebank.so"),
                 matrix=sum(n for k,n in ops.items() if k.startswith(("v.mm.", "v.mma."))),
                 swzl=sum(n for k,n in ops.items() if k.startswith("tsm.ld.swzl.")),
                 copies=sum(n for k,n in ops.items() if k.startswith("vmem.ld.tsm.zfill.")),
                 commits=ops["vmem.acp.commit.grp"])
    expected = dict(vreg=192, stack=0, private=0, matrix=256, swzl=240, copies=80,
                    commits=5, machine_sha256=EXPECTED)
    stats["mismatches"] = [k for k,v in expected.items() if stats[k] != v]
    return stats


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stats = inspect(root)
    text = json.dumps(stats, indent=2)
    print(text)
    (root / "audit.json").write_text(text + "\n")
    if stats["mismatches"]:
        sys.exit("Do not compare this binary. Check SDK version and build.log.")
