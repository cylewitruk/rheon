"""Compile the backend translation unit with NVRTC and report ptxas resources."""

import argparse
import ctypes as c
import subprocess
import sys
from pathlib import Path

compiler = Path("/compiler")


def check(result):
    """Surface the numerical NVRTC error even if no program log exists."""
    if result:
        raise RuntimeError(f"NVRTC returned {result}")


def compile_ptx(nvrtc, source, flags):
    """Create a fresh program per pass and retain compilation diagnostics."""
    program = c.c_void_p()
    check(nvrtc.nvrtcCreateProgram(c.byref(program), source, b"kernels.cu", 0, None, None))
    try:
        options = (c.c_char_p * len(flags))(*flags)
        result = nvrtc.nvrtcCompileProgram(program, len(flags), options)
        size = c.c_size_t()
        check(nvrtc.nvrtcGetProgramLogSize(program, c.byref(size)))
        log = c.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetProgramLog(program, log))
        if log.value:
            print(log.value.decode(), file=sys.stderr)
        check(result)
        check(nvrtc.nvrtcGetPTXSize(program, c.byref(size)))
        ptx = c.create_string_buffer(size.value)
        check(nvrtc.nvrtcGetPTX(program, ptx))
        return ptx.value
    finally:
        error = nvrtc.nvrtcDestroyProgram(c.byref(program))
        if sys.exception() is None:
            check(error)
        elif error:
            print(f"nvrtcDestroyProgram also failed with {error}", file=sys.stderr)


def main() -> None:
    """Compile the supplied translation unit twice for one GPU architecture."""
    parser = argparse.ArgumentParser(prog="native.py", description=__doc__)
    parser.add_argument("arch", metavar="ARCH", help="target GPU architecture, e.g. sm_89")
    arch = parser.parse_args().arch

    nvrtc = c.CDLL("libnvrtc.so.12")
    source = (compiler / "kernels.cu").read_bytes()
    flags = (compiler / f"{arch}.flags").read_bytes().splitlines()
    for run in (1, 2):
        ptx = Path(f"{run}.ptx")
        ptx.write_bytes(compile_ptx(nvrtc, source, flags))
        result = subprocess.run(
            [compiler / "ptxas", "-v", "--warn-on-spills", f"-arch={arch}", ptx, "-o", f"{run}.cubin"],
            capture_output=True,
            text=True,
            check=False,
        )
        report = result.stdout + result.stderr
        Path(f"{run}.resources").write_text(report)
        if result.returncode:
            sys.exit(report)
        entries = report.count("Compiling entry function")
        if not entries or entries != ptx.read_bytes().count(b".entry "):
            sys.exit(f"{arch}: PTX and assembler entry counts disagree")
        print(arch, run, entries, "entries")
        if run == 1:
            for line in report.splitlines():
                if "warning" in line:
                    print(line, file=sys.stderr)


if __name__ == "__main__":
    main()
