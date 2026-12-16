"""Train a policy on the Push-T demonstrations.

python -m pusht_diffusion.train --data data/pusht/pusht_cchi_v7_replay.zarr --out runs/diffusion_seed0
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .data import WindowDataset
from .model import EMA
from .policy import METHODS, Policy
from .rollout import evaluate


def lr_scale(step: int, warmup: int, total: int) -> float:
    """Linear warm-up, then cosine decay to zero."""
    if step < warmup:
        return step / max(1, warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def train(args) -> list[dict]:
    torch.manual_seed(args.seed)
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = WindowDataset(args.data, episodes=args.demos, device=device)
    policy = Policy(args.method, widths=args.widths, device=device)
    policy.set_normalizers(data.obs_norm, data.act_norm)
    model = policy.model
    params = sum(p.numel() for p in model.parameters())
    steps_per_epoch = len(data) // args.batch_size
    total = steps_per_epoch * args.epochs
    print(f"{args.method} seed {args.seed}: {params / 1e6:.1f}M parameters, {len(data)} windows, {total} steps",
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=args.weight_decay,
                            fused=device.startswith("cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_scale(s, args.warmup, total))
    ema = EMA(model)
    amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    eval_policy = Policy(args.method, widths=args.widths, device=device)
    eval_policy.set_normalizers(data.obs_norm, data.act_norm)
    eval_policy.model.eval()

    log, start, trained = [], time.time(), 0.0
    for epoch in range(1, args.epochs + 1):
        tick, running = time.time(), 0.0
        for obs, act in data.epoch(args.batch_size):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = policy.loss(obs, act)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                sched.step()
            ema.update(model)
            running += loss.detach()
        mean_loss = float(running) / steps_per_epoch
        trained += time.time() - tick
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            eval_policy.model.load_state_dict(ema.shadow)
            gen = torch.Generator(device).manual_seed(epoch)
            scores = evaluate(eval_policy, args.episodes, generator=gen)
            row = dict(epoch=epoch, loss=mean_loss, score=float(scores.mean()), solved=float((scores >= 1).mean()),
                       train_minutes=trained / 60, minutes=(time.time() - start) / 60)
            log.append(row)
            print(f"epoch {epoch:5d}  loss {mean_loss:.5f}  score {row['score']:.3f}  solved {row['solved']:.2f}  "
                  f"{row['minutes']:.1f} min", flush=True)
            (out / "log.json").write_text(json.dumps({"args": vars(args), "parameters": params, "log": log}, indent=1))
            half = {k: v.half() for k, v in ema.shadow.items()}
            torch.save(policy.state_dict(half), out / "policy.pt")
    return log


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--method", choices=METHODS, default="diffusion")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=850)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--widths", type=int, nargs="+", default=[256, 512, 1024])
    p.add_argument("--demos", type=int, default=None, help="use only the first demonstrations")
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
