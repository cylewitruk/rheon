"""Build the Vulkan 1.3 stages with glslang and SPIRV-Tools supporting SPV_KHR_fma."""

from pathlib import Path
from itertools import product
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
source = root / "experts.comp"
temp = Path(sys.argv[1])

for grouped, stage in product((False, True), ("prep", "input", "act", "down")):
    prefix = "grouped-" if grouped else ""
    binary = temp / f"{prefix}{stage}.spv"
    subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3",
                    f"-D{stage.upper()}=1", f"-DGROUPED={int(grouped)}", "-o", binary, source], check=True)
    asm = subprocess.check_output(["spirv-dis", binary], text=True)

    # Outside explicit FMA, preserve the rounding point of every arithmetic operation.
    precise = set(re.findall(r"OpDecorate (%\w+) NoContraction", asm))
    arithmetic = set(re.findall(r"(%\w+) = OpF(?:Add|Sub|Mul|Div|Rem|Mod) ", asm))
    if arithmetic - precise:
        raise ValueError(f"{prefix}{stage} permits contraction of {sorted(arithmetic - precise)}")

    # GLSL.std.450 Fma alone allows an unfused multiply and add.
    controls = ("DenormPreserve", "RoundingModeRTE", "SignedZeroInfNanPreserve")
    caps = "".join(f"OpCapability {mode}\n" for mode in controls)
    modes = "".join(f"OpExecutionMode %main {mode} 32\n" for mode in controls)
    asm, count = re.subn(r"OpExtInst (%\w+) %\w+ Fma ", r"OpFmaKHR \1 ", asm)
    if bool(count) != (stage in ("input", "down")) or " Fma " in asm:
        raise ValueError(f"{prefix}{stage} has unexpected fused arithmetic")
    if count:
        caps += 'OpCapability FMAKHR\nOpExtension "SPV_KHR_fma"\n'
    module = re.search(r"%\w+ = OpExtInstImport|OpMemoryModel", asm)
    entry = re.search(r"OpExecutionMode(?:Id)? %main LocalSize", asm)
    if not module or not entry:
        raise ValueError(f"unrecognized module or entry point for {prefix}{stage}")
    asm = asm[:entry.start()] + modes + asm[entry.start():]
    # Capabilities precede extensions, which precede imports.
    first = re.search(r"OpExtension |%\w+ = OpExtInstImport|OpMemoryModel", asm)
    asm = asm[:first.start()] + caps + asm[first.start():]
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", "-o", binary, "-"],
                   input=asm, text=True, check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", binary], check=True)
