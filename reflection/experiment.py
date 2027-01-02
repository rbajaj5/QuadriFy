"""Paired cross-serial comparison using the original reviewed v1 cells.

Run from the project root: python reflection/experiment.py --out runs/reflection
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train import SOURCE, definitions

V1_SHA = "546e86203f20d9676eb57720b98bf8fdc836d13df316e80d3ecfd5c3aec4b562"
ARMS = ("alibi", "rope_only", "quadrify", "half", "folded", "oriented")
SEEDS = (42, 123, 456)
WIDTH = 256
A = (1, 1, -1, -1)
B = (1, -1, 1, -1)


def digest(items):
    h = hashlib.sha256()
    for x in items:
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_env(device='cpu'):
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Check your PyTorch build and driver.')
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != V1_SHA:
        raise ValueError("v1 notebook has changed. Review it before running.")
    e = definitions()
    e["DEVICE"] = device
    return e


def overlay(method, length, device):
    # Query i sees positions 0,...,i including BOS. Never read a future key.
    t = torch.arange(length, dtype=torch.float32, device=device)
    i, j = t[:, None], t[None, :]
    z = ((2*j-i)/i.clamp_min(1)).masked_fill(j > i, 0)
    a = z.new_tensor(A)[:, None, None]
    b = z.new_tensor(B if method == "oriented" else A)[:, None, None]
    return a*torch.relu(z) + b*torch.relu(-z)


def extra_bias(e, method, length, device):
    base = e["poly_bias"](length, 4, 0.5, device)
    return base if method == "half" else base + overlay(method, length, device)


def build(e, method, width=WIDTH):
    if method not in ARMS:
        raise ValueError(method)
    if method in ("half", "folded", "oriented"):
        class HalfPower(e["BracketLM"]):
            def forward(self, x):
                h = self.tok(x)
                bias = extra_bias(e, method, x.size(1), x.device)
                for block in self.blocks:
                    h = block(h, bias)
                return self.head(self.ln(h))
        cls = HalfPower
    else:
        cls = e["BracketLM"]
    # Everyone takes the same RNG path. The v1 "rope" constructor would
    # create an absolute embedding and alter initialization of shared weights.
    mode = "quadrify" if method == "quadrify" else "alibi"
    model = cls(e["VOCAB_SIZE"], width, 4, 2, mode, 0.1)
    if method == "rope_only":
        model.poly_exp = None
        model.pt = "rope"
        for block in model.blocks:
            block.attn.pt = "rope"
            block.attn.rope = e["RotaryEmbedding"](width//4)
    return model


def prepare(e, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return [e["make_dataset"](n, d, "cross_serial")
            for n, d in ((8000, 5), (1000, 5), (2000, 10))]


@torch.no_grad()
def score(model, dataset):
    x, y = dataset
    model.eval()
    device = next(model.parameters()).device
    p = torch.cat([model(x[i:i+256].to(device)).argmax(-1).cpu() for i in range(0, len(x), 256)])
    mask = y != -100
    pred, truth = (a[mask].reshape(len(x), -1) for a in (p, y))
    correct = pred == truth
    return dict(correct=int(correct.sum()), targets=truth.numel(),
                exact_sequences=int(correct.all(1).sum()),
                by_position=correct.sum(0).tolist(),
                predictions=base64.b64encode(pred.numpy().astype("uint8").tobytes()).decode("ascii"))


def run(e, method, seed, out):
    t0 = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{method}-{seed}"
    path = out / (tag+".json")
    log = out / (tag+".jsonl")
    if path.exists() or log.exists():
        raise FileExistsError(tag)
    print("start", tag, flush=True)
    train, valid, test = prepare(e, seed)
    model = build(e, method).to(e["DEVICE"])
    def rng_digest():
        states = [torch.get_rng_state()]
        if e["DEVICE"] == "cuda":
            states.append(torch.cuda.get_rng_state())
        return digest(states)

    result = dict(method=method, seed=seed, width=WIDTH, params=model.nparams(),
                  init_sha=digest(model.parameters()), rng_sha=rng_digest(),
                  splits=[digest(s) for s in [train, valid, test]], v1_sha=V1_SHA,
                  script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  python=sys.version.split()[0], numpy=np.__version__, torch=str(torch.__version__),
                  threads=torch.get_num_threads(), device=e["DEVICE"])
    if e["DEVICE"] == "cuda":
        result.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 20)
    best = -1
    epochs = []
    with log.open("x") as fp:
        for epoch in range(1, 21):
            loss = e["train_epoch"](model, *train, opt)
            sched.step()
            va = e["evaluate"](model, *valid)
            row = dict(epoch=epoch, train_loss=loss, val_correct=round(5000*va),
                       lr_after=opt.param_groups[0]["lr"], rng_sha=rng_digest())
            epochs.append(row)
            print(json.dumps(row), file=fp, flush=True)
            if va > best:
                best, result["chosen_epoch"] = va, epoch
                state = {k:v.detach().clone() for k,v in model.state_dict().items()}
            print(tag, epoch, round(loss,6), va, round(time.monotonic()-t0,2), flush=True)
    # Only now consult depth 10. Neither test score enters model selection.
    result["epochs"] = epochs
    result["last"] = score(model, test)
    model.load_state_dict(state)
    result["best"] = score(model, test)
    result["checkpoint_sha"] = digest(model.parameters())
    result["elapsed_s"] = round(time.monotonic()-t0, 3)
    with path.open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print("done", tag, result["chosen_epoch"], result["best"]["correct"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--out", type=Path, default=ROOT/"runs"/"reflection")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--methods", choices=ARMS, nargs="+", default=ARMS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--jobs", nargs="+", help="optional explicit jobs like half:42 oriented:42")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    e = make_env(args.device)
    jobs = [(m,s) for s in args.seeds for m in args.methods]
    if args.jobs:
        jobs = [(m, int(s)) for m,s in (pair.split(":") for pair in args.jobs)]
    for method, seed in jobs:
        run(e, method, seed, args.out)


if __name__ == "__main__":
    main()
