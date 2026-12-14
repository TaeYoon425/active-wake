"""Run the current sources on a new Colab VM without forwarding GitHub credentials."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
# This code runs on the VM. Place results beside the upload (Jupyter root varies).
REMOTE = '''
import json, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"
name = "__UPLOAD__"
source = next(p / name for p in (Path("/content"), Path.cwd(), Path("/")) if (p / name).is_file())
job = Path(tempfile.mkdtemp(prefix="active-wake-"))
with zipfile.ZipFile(source) as z:
    z.extractall(job)
spec = json.loads((job / "spec.json").read_text())
print("Uploaded code unpacked. Starting tests and experiment.", flush=True)
def launch(*args):
    proc = subprocess.Popen([sys.executable, "-u", *args], cwd=job, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait():
        raise RuntimeError("Remote command failed: " + args[0])
launch("-m", "unittest", "discover", "-s", "tests")
launch("-m", "__MODULE__", *spec, "--out", "result", "--cache", "data")
shutil.make_archive(str(source.parent / "__RESULT__"), "zip", job / "result")
print("Experiment archived.", flush=True)
'''


def bundle(path, args):
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        for folder in ("wake", "tests"):
            for file in sorted((ROOT / folder).glob("*.py")):
                if file.is_symlink():
                    raise ValueError(f"Unexpected symlink {file}")
                z.write(file, file.relative_to(ROOT))
        for name in ("channel.cpp", "unsteady.cpp"):
            z.write(ROOT / "wake" / name, "wake/" + name)
        z.write(ROOT / "scripts" / "paired.py", "scripts/paired.py")
        z.write(ROOT / "requirements.txt", "requirements.txt")
        z.writestr("spec.json", json.dumps(args))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--paired", action="store_true", help="Repeat the matched CFD timings")
    suite.add_argument("--v2", action="store_true", help="Run the phase and CFD benchmark on CPU")
    suite.add_argument("--cylinder", action="store_true", help="Run local refinement on CPU")
    suite.add_argument("--generalize", action="store_true", help="Evaluate the moving front on new inlets")
    suite.add_argument("--online", action="store_true", help="Test training-inclusive next-state prediction")
    suite.add_argument("--sweep", action="store_true", help="Compare Reynolds numbers and inlet profiles")
    p.add_argument("--gpu", choices=["T4", "L4", "A100"])
    p.add_argument("--output", type=Path, required=True, help="New local result directory")
    p.add_argument("experiment", nargs=argparse.REMAINDER, help="Use -- before experiment options")
    args = p.parse_args()
    if (args.v2 or args.paired or args.cylinder or args.sweep or args.online or args.generalize) and args.gpu:
        p.error("The CFD performance comparison uses CPU only.")
    spec = args.experiment
    if spec[:1] == ["--"]:
        spec = spec[1:]
    if any(x.split("=")[0] in ("--out", "--cache") for x in spec):
        p.error("Use --output for local results. The VM manages its own directories.")
    if args.output.exists():
        p.error(f"Refusing to overwrite {args.output}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    name = "wake-" + uuid.uuid4().hex[:10]
    upload, result = name + ".zip", name + "-result"
    env = os.environ.copy()
    # Some python.org macOS builds lack a CA file in their OpenSSL directory.
    # Point websocket-client at a trusted bundle without disabling verification.
    ca = env.get("SSL_CERT_FILE") or "/etc/ssl/cert.pem"
    if Path(ca).is_file():
        env.setdefault("WEBSOCKET_CLIENT_CA_BUNDLE", ca)

    def cli(command, *options):
        subprocess.run(["colab", command, "-s", name, *options], check=True, env=env)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bundle(root / upload, spec)
        script = root / "run_remote.py"
        module = "wake.benchmark" if args.v2 else "wake.run"
        if args.paired:
            module = "scripts.paired"
        if args.cylinder:
            module = "wake.cylinder_bench"
        if args.sweep:
            module = "wake.sweep"
        if args.online:
            module = "wake.study"
        if args.generalize:
            module = "wake.generalize"
        script.write_text(REMOTE.replace("__UPLOAD__", upload).replace("__RESULT__", result)
                          .replace("__MODULE__", module))
        cli("new", *(["--gpu", args.gpu] if args.gpu else []))
        try:
            try:
                cli("upload", str(root / upload), upload)
            except subprocess.CalledProcessError:
                # Some new runtimes can execute cells before the contents API
                # accepts an upload. Carry the same small, source-only ZIP.
                print("Retrying the source transfer inside the runtime.", flush=True)
                data = base64.b64encode((root/upload).read_bytes()).decode("ascii")
                prefix = ("from pathlib import Path\nimport base64\n"
                          f"Path({upload!r}).write_bytes(base64.b64decode({data!r}))\n")
                script.write_text(prefix + script.read_text())
            cli("exec", "--timeout", "7200" if args.sweep or args.online or args.generalize else "3000" if args.cylinder else "420", "-f", str(script))
            dest = root / "result.zip"
            cli("download", result + ".zip", str(dest))
            with ZipFile(dest) as z:
                required = {"summary.csv", "manifest.json", "tradeoff.png", "predictions.csv"}
                if args.v2:
                    required = {"summary.csv", "manifest.json", "comparison.png", "flow.csv",
                                "phase.npz", "observations.csv", "noise.csv", "errors.csv", "times.csv"}
                if args.paired:
                    required = {"paired_summary.csv", "pairs.csv", "system.json"}
                if args.cylinder:
                    required = {"summary.csv", "times.csv", "manifest.json", "decisions.csv",
                                "world.npz", "fixed.npz", "reactive.npz", "raw.npz"}
                if args.sweep or args.online or args.generalize:
                    required = {"summary.csv","scores.csv","times.csv","samples.csv",
                                "masks.csv","manifest.json"}
                if args.online or args.generalize:
                    required.add("forecast.csv")
                if args.generalize:
                    options = argparse.ArgumentParser(add_help=False)
                    options.add_argument("--group")
                    options.add_argument("--repeats", type=int)
                    remote, _ = options.parse_known_args(spec)
                    if remote.repeats == 0 or (remote.repeats is None and remote.group != "timed"):
                        required.discard("times.csv")
                if not required.issubset(z.namelist()) or z.testzip():
                    raise ValueError("Incomplete results")
                if any(Path(f).is_absolute() or ".." in Path(f).parts for f in z.namelist()):
                    raise ValueError("Unexpected result path")
                args.output.mkdir()
                z.extractall(args.output)
            print(f"Saved results in {args.output}", flush=True)
        finally:
            cli("stop")


if __name__ == "__main__":
    main()
