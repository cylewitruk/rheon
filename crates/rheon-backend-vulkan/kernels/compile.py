"""Build the Vulkan 1.3 stages with glslang and SPIRV-Tools supporting SPV_KHR_fma."""

from pathlib import Path
from itertools import product
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
temp = Path(sys.argv[1])

def compile_module(source, name, defines, fused):
    """Validate arithmetic and the final Vulkan module for one entry point."""
    binary = temp / f"{name}.spv"
    subprocess.run(["glslangValidator", "-V", "--target-env", "vulkan1.3",
                    *defines, "-o", binary, root / source], check=True)
    asm = subprocess.check_output(["spirv-dis", binary], text=True)

    # Sharing GLSL helpers should leave the original expert modules byte-identical.
    asm = re.sub(r'^ *OpSourceExtension "GL_GOOGLE_(cpp_style_line|include)_directive"\n', "", asm, flags=re.M)

    # Outside explicit FMA, preserve the rounding point of every arithmetic operation.
    precise = set(re.findall(r"OpDecorate (%\w+) NoContraction", asm))
    arithmetic = set(re.findall(r"(%\w+) = OpF(?:Add|Sub|Mul|Div|Rem|Mod) ", asm))
    if arithmetic - precise:
        raise ValueError(f"{name} permits contraction of {sorted(arithmetic - precise)}")

    # GLSL.std.450 Fma alone allows an unfused multiply and add.
    controls = ("DenormPreserve", "RoundingModeRTE", "SignedZeroInfNanPreserve")
    caps = "".join(f"OpCapability {mode}\n" for mode in controls)
    modes = "".join(f"OpExecutionMode %main {mode} 32\n" for mode in controls)
    asm, count = re.subn(r"OpExtInst (%\w+) %\w+ Fma ", r"OpFmaKHR \1 ", asm)
    if bool(count) != fused or " Fma " in asm:
        raise ValueError(f"{name} has unexpected fused arithmetic")
    if count:
        caps += 'OpCapability FMAKHR\nOpExtension "SPV_KHR_fma"\n'
    module = re.search(r"%\w+ = OpExtInstImport|OpMemoryModel", asm)
    entry = re.search(r"OpExecutionMode(?:Id)? %main LocalSize", asm)
    if not module or not entry:
        raise ValueError(f"unrecognized module or entry point for {name}")
    asm = asm[:entry.start()] + modes + asm[entry.start():]
    # Capabilities precede extensions, which precede imports.
    first = re.search(r"OpExtension |%\w+ = OpExtInstImport|OpMemoryModel", asm)
    asm = asm[:first.start()] + caps + asm[first.start():]
    subprocess.run(["spirv-as", "--target-env", "vulkan1.3", "-o", binary, "-"],
                   input=asm, text=True, check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", binary], check=True)

for grouped, stage in product((False, True), ("prep", "input", "act", "down")):
    prefix = "grouped-" if grouped else ""
    compile_module("experts.comp", prefix + stage,
                   [f"-D{stage.upper()}=1", f"-DGROUPED={int(grouped)}"],
                   stage in ("input", "down"))

for name in ("copy", "base", "streams", "index", "ssm", "attn", "route", "training", "attention_back"):
    compile_module(name + ".comp", name, [], name in ("base", "streams", "training"))

compile_module("matrix.comp", "matrix", [], True)
