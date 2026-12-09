#!/usr/bin/env python
"""Install spconv on Blackwell GPUs (RTX 50 series, sm_120) without a CUDA Toolkit.

The trick: official spconv has no cu128 wheel and its cu126 kernels stop at sm_90.
PyTorch cu128 however ships NVRTC 12.8, which *can* compile compute_120.  spconv
compiles unknown architectures at runtime, so the official cu126 wheel works on
sm_120 -- it just JIT-compiles kernels on first use.

Usage:
    python install.py                 # install into the current environment
    python install.py --env dl        # locate a conda environment by name
    python install.py --python PATH   # use an explicit interpreter
    python install.py --dry-run       # only run the compatibility checks

Exit codes: 0 = success, 1 = failure, 2 = environment not supported.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

SPCONV_VERSION = "2.3.8"
CUMM_VERSION = "0.8.2"
DEFAULT_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"

# Official PyPI wheels (cp39 / win_amd64) used when pip cannot reach an index.
WHEELS = [
    {
        "file": f"spconv_cu126-{SPCONV_VERSION}-cp39-cp39-win_amd64.whl",
        "url": (
            "https://files.pythonhosted.org/packages/49/aa/"
            "274971a07f566226abc04c5cf74f7768e355d434eb9480aeb2038f32f546/"
            f"spconv_cu126-{SPCONV_VERSION}-cp39-cp39-win_amd64.whl"
        ),
        "sha256": "88c377e32e5d1bb1edc5fcdc8eac9bc97145dcf9ea6051aa9b919c21bd54959d",
    },
    {
        "file": f"cumm_cu126-{CUMM_VERSION}-cp39-cp39-win_amd64.whl",
        "url": (
            "https://files.pythonhosted.org/packages/72/26/"
            "6239570e2e3c91bc18540888220bcc289e33b47c70ab7799f738700fe0cf/"
            f"cumm_cu126-{CUMM_VERSION}-cp39-cp39-win_amd64.whl"
        ),
        "sha256": "61a187c19234bc72925d1a697914273bf2128da044f5e5b92a951186ae98e236",
    },
]

HERE = os.path.dirname(os.path.abspath(__file__))


def step(text):
    print(f"\n==> {text}", flush=True)


def ok(text):
    print(f"    OK  {text}", flush=True)


def warn(text):
    print(f"    !!  {text}", flush=True)


def run(cmd, **kwargs):
    """Run a command, return (returncode, stdout, stderr)."""
    proc = subprocess.run(cmd, capture_output=True, text=True, **kwargs)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def find_python(args):
    if args.python:
        return os.path.abspath(args.python)
    if not args.env:
        return sys.executable
    try:
        code, out, err = run(["conda", "env", "list", "--json"])
    except FileNotFoundError:
        raise SystemExit("conda not found on PATH; pass --python or --env with an explicit path")
    if code != 0:
        raise SystemExit(f"conda env list failed: {err}")
    envs = json.loads(out).get("envs", [])
    for path in envs:
        if os.path.basename(path) == args.env:
            return os.path.join(path, "python.exe" if os.name == "nt" else "bin/python")
    raise SystemExit(f"conda environment '{args.env}' not found. Available: {', '.join(envs)}")


def probe(python):
    script = r"""
import json, sys
try:
    import torch
except Exception as exc:
    print(json.dumps({"error": "torch import failed: %s" % exc}))
    sys.exit(0)
info = {"python": sys.version.split()[0], "torch": torch.__version__,
        "cuda": torch.version.cuda, "available": torch.cuda.is_available()}
if info["available"]:
    info["gpu"] = torch.cuda.get_device_name(0)
    info["cap"] = list(torch.cuda.get_device_capability(0))
print(json.dumps(info))
"""
    code, out, err = run([python, "-c", script])
    if code != 0 or not out:
        raise SystemExit(f"could not import torch in {python}: {err or out}")
    info = json.loads(out.splitlines()[-1])
    if info.get("error"):
        raise SystemExit(info["error"])
    return info


def ssl_ok(python):
    code, _, _ = run([python, "-c", "import ssl; ssl.create_default_context()"])
    return code == 0


def site_packages(python):
    code, out, _ = run([python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"])
    if code != 0:
        raise SystemExit("could not locate site-packages")
    return out.splitlines()[-1]


def patch_ssl(python):
    target_dir = site_packages(python)
    target = os.path.join(target_dir, "sitecustomize.py")
    source = os.path.join(HERE, "scripts", "sitecustomize.py")
    if not os.path.exists(source):
        raise SystemExit(f"missing {source}")
    if os.path.exists(target):
        with open(target, encoding="utf-8", errors="ignore") as fh:
            if "OpenSSL 3.5" in fh.read():
                ok(f"already patched: {target}")
                return
        backup = target + ".bak"
        os.replace(target, backup)
        warn(f"existing sitecustomize.py backed up to {backup}")
    with open(source, encoding="utf-8") as src, open(target, "w", encoding="utf-8") as dst:
        dst.write(src.read())
    if not ssl_ok(python):
        raise SystemExit("HTTPS is still broken after installing sitecustomize.py")
    ok(f"patched {target}")


def pip(python, *args):
    cmd = [python, "-m", "pip", *args, "--disable-pip-version-check"]
    print("    $ " + " ".join(cmd[1:]), flush=True)
    return subprocess.call(cmd)


def download_wheels(directory):
    files = []
    for wheel in WHEELS:
        dest = os.path.join(directory, wheel["file"])
        print(f"    downloading {wheel['file']}", flush=True)
        urllib.request.urlretrieve(wheel["url"], dest)
        digest = hashlib.sha256(open(dest, "rb").read()).hexdigest()
        if digest != wheel["sha256"]:
            raise SystemExit(f"checksum mismatch for {wheel['file']}: {digest}")
        files.append(dest)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", help="conda environment name")
    parser.add_argument("--python", help="explicit path to python.exe")
    parser.add_argument("--index-url", default=DEFAULT_INDEX, help=f"package index (default: {DEFAULT_INDEX})")
    parser.add_argument("--skip-tests", action="store_true", help="install only, do not run the tests")
    parser.add_argument("--dry-run", action="store_true", help="run the compatibility checks and stop")
    parser.add_argument("--force", action="store_true", help="continue even if torch/GPU look unsupported")
    args = parser.parse_args()

    step("Locating Python")
    python = find_python(args)
    if not os.path.exists(python):
        raise SystemExit(f"python not found: {python}")
    ok(python)

    step("Checking PyTorch / GPU")
    info = probe(python)
    ok(f"python {info['python']} / torch {info['torch']} / cuda {info['cuda']}")
    if not info["available"]:
        raise SystemExit("CUDA is not available in this environment")
    major, minor = info["cap"]
    ok(f"{info['gpu']} (compute {major}.{minor})")

    cuda = tuple(int(x) for x in (info["cuda"] or "0.0").split(".")[:2])
    if cuda < (12, 8):
        message = f"torch is built for CUDA {info['cuda']}; sm_120 needs a CUDA 12.8+ build (cu128)"
        if not args.force:
            print(f"\n{message}.\nReinstall torch with --index-url https://download.pytorch.org/whl/cu128, or pass --force.")
            return 2
        warn(message)
    if major < 12:
        warn(f"this GPU is not Blackwell (sm_{major}{minor}); the cu126 wheel already ships its kernels")

    step("Checking HTTPS support for pip")
    if ssl_ok(python):
        ok("HTTPS works")
    else:
        warn("ssl.create_default_context() is broken (Python 3.9 + OpenSSL 3.5 DER bug); applying the patch")
        patch_ssl(python)

    if args.dry_run:
        step("Dry run: checks passed, nothing installed")
        return 0

    step("Uninstalling conflicting packages")
    pip(python, "uninstall", "-y", "cumm", "cumm-cu126", "spconv-cu126")
    ok("done")

    step(f"Installing spconv-cu126 {SPCONV_VERSION} + cumm-cu126 {CUMM_VERSION}")
    installed = pip(
        python, "install", "--no-deps", "--index-url", args.index_url,
        f"spconv-cu126=={SPCONV_VERSION}", f"cumm-cu126=={CUMM_VERSION}",
    ) == 0

    if not installed:
        warn(f"pip could not use '{args.index_url}'; falling back to direct wheel download")
        with tempfile.TemporaryDirectory(prefix="spconv-wheels-") as tmp:
            files = download_wheels(tmp)
            if pip(python, "install", "--no-deps", *files) != 0:
                raise SystemExit("wheel installation failed")
    ok("installed")

    step("Verifying")
    code, out, _ = run([python, "-c", "import spconv, cumm; print(spconv.__version__, cumm.__version__)"])
    if code != 0:
        raise SystemExit("import failed")
    ok(f"spconv {out.split()[0]} / cumm {out.split()[1]}")

    if not args.skip_tests:
        smoke = os.path.join(HERE, "tests", "smoke_test.py")
        if subprocess.call([python, smoke]) != 0:
            raise SystemExit("smoke test failed")

    print("\nDone. Run tests/extended_test.py for the full correctness check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
