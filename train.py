"""Run the original v1 definitions in the included, reviewed notebook."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "v1.ipynb"


def definitions():
    env = {"__name__": "quadrify_v1"}
    cells = json.loads(SOURCE.read_text(encoding="utf8"))["cells"]
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(1, 6):
            exec(compile("".join(cells[i]["source"]), f"v1.ipynb:{i}", "exec"), env)
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", choices=["alibi", "quadrify", "rope", "rope_only"], required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--out", type=Path, default=Path("runs"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    env = definitions()
    torch = env["torch"]
    method = args.method
    if method == "rope_only":
        class RotaryOnly(env["BracketLM"]):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.pos = None  # keep rotary Q/K and the original shared initialization
        env["BracketLM"] = RotaryOnly
    for seed in args.seeds:
        dst = args.out / f"{method}-{seed}.json"
        if dst.exists():
            raise FileExistsError(dst)
        start = time.monotonic()
        print("Starting", method, seed, flush=True)
        result = env["run_one"](256, "rope" if method == "rope_only" else method, "cross_serial", seed)
        result.update(method=method, torch=str(torch.__version__), numpy=env["np"].__version__,
                      python=sys.version.split()[0], device=env["DEVICE"], threads=torch.get_num_threads(),
                      source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                      elapsed_seconds=round(time.monotonic()-start, 2))
        with dst.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(result, flush=True)


if __name__ == "__main__":
    main()
