"""Deterministic streaming Stim training and evaluation utilities."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .circuits import CircuitSpec, build_circuit, extract_layout, sample_batch


def select_fast_device(model: nn.Module, sample_x: np.ndarray) -> torch.device:
    """Benchmark CPU vs MPS on actual sequence shape and pick whichever runs faster."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        return torch.device("cpu")

    # Quick 6-step micro-benchmark because short 8-step RNN loops can be faster on M4 CPU Accelerate than MPS launch overhead
    x_cpu = torch.from_numpy(sample_x[:256])
    m_cpu = copy.deepcopy(model).to("cpu")
    t0 = time.perf_counter()
    for _ in range(6):
        out = m_cpu(x_cpu)
        out.sum().backward()
    cpu_dt = time.perf_counter() - t0

    try:
        mps_dev = torch.device("mps")
        x_mps = x_cpu.to(mps_dev)
        m_mps = copy.deepcopy(model).to(mps_dev)
        # warmup
        out = m_mps(x_mps)
        out.sum().backward()
        torch.mps.synchronize()
        t1 = time.perf_counter()
        for _ in range(6):
            out = m_mps(x_mps)
            out.sum().backward()
        torch.mps.synchronize()
        mps_dt = time.perf_counter() - t1
        return mps_dev if mps_dt < 0.85 * cpu_dt else torch.device("cpu")
    except RuntimeError:
        return torch.device("cpu")


@dataclass
class TrainResult:
    best_val_bce: float
    best_val_ler: float
    best_step: int
    total_steps: int
    wall_seconds: float
    device_used: str


@torch.no_grad()
def predict_logits_and_states(
    model: nn.Module,
    x_seq: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
    target_slices: list[int] | None = None,
    k_loops: int | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    model.eval()
    n_shots = x_seq.shape[0]
    logits_out = np.empty(n_shots, dtype=np.float32)
    states_out: dict[int, np.ndarray] = {}
    if target_slices:
        for t in target_slices:
            states_out[t] = np.empty((n_shots, model.state_dim), dtype=np.float32)

    for start in range(0, n_shots, batch_size):
        end = min(start + batch_size, n_shots)
        xb = torch.from_numpy(x_seq[start:end]).to(device)
        if k_loops is not None and getattr(model, "arch_name", "") in ("looped_tf", "gated_looped_tf"):
            lb, st_list = model.forward_with_states(xb, k_loops=k_loops)
        else:
            lb, st_list = model.forward_with_states(xb)
        logits_out[start:end] = lb.detach().cpu().numpy().astype(np.float32)
        if target_slices:
            for t in target_slices:
                states_out[t][start:end] = st_list[t].detach().cpu().numpy().astype(np.float32)

    return logits_out, states_out


def train_streaming_decoder(
    model: nn.Module,
    specs: list[CircuitSpec],
    val_x: np.ndarray,
    val_y: np.ndarray,
    train_seed: int,
    num_steps: int = 2000,
    batch_size: int = 512,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    eval_every: int = 200,
    random_k_loops: tuple[int, ...] | None = None,
    device_pref: str = "auto",
) -> TrainResult:
    """Train decoder strictly on streaming fresh Stim shots with binary final logical labels."""
    torch.manual_seed(int(train_seed))
    np.random.seed(int(train_seed) % (2**31 - 1))

    circuits_and_layouts = []
    for sp in specs:
        c = build_circuit(sp)
        lay = extract_layout(c)
        circuits_and_layouts.append((c, lay))

    if device_pref == "auto":
        device = select_fast_device(model, val_x)
    else:
        device = torch.device(device_pref)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=num_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )

    rng = np.random.default_rng(int(train_seed))
    best_state = copy.deepcopy(model.state_dict())
    best_val_bce = float("inf")
    best_val_ler = 1.0
    best_step = 0
    t_start = time.perf_counter()

    for step in range(1, num_steps + 1):
        model.train()
        c_idx = int(rng.integers(0, len(circuits_and_layouts)))
        c_cur, lay_cur = circuits_and_layouts[c_idx]
        step_seed = int(train_seed) * 100_000 + step
        _, yb, xb, _ = sample_batch(c_cur, lay_cur, batch_size, seed=step_seed)

        xt = torch.from_numpy(xb).to(device)
        yt = torch.from_numpy(yb).to(device)

        optimizer.zero_grad(set_to_none=True)
        if random_k_loops and getattr(model, "arch_name", "") in ("looped_tf", "gated_looped_tf"):
            k_cur = int(rng.choice(random_k_loops))
            logits = model(xt, k_loops=k_cur)
        else:
            logits = model(xt)
        loss = F.binary_cross_entropy_with_logits(logits, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % eval_every == 0 or step == num_steps:
            val_logits, _ = predict_logits_and_states(model, val_x, device=device)
            val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits.astype(np.float64), -30.0, 30.0)))
            eps = 1e-12
            val_bce = float(
                -np.mean(val_y * np.log(val_probs + eps) + (1.0 - val_y) * np.log(1.0 - val_probs + eps))
            )
            val_ler = float(np.mean((val_logits >= 0.0).astype(np.float32) != val_y))
            if val_bce < best_val_bce:
                best_val_bce = val_bce
                best_val_ler = val_ler
                best_step = step
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(
        best_val_bce=best_val_bce,
        best_val_ler=best_val_ler,
        best_step=best_step,
        total_steps=num_steps,
        wall_seconds=time.perf_counter() - t_start,
        device_used=str(device),
    )
