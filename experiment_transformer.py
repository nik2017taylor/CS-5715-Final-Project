"""Transformer encoder over daily channels plus a context token, and its training loop."""

import copy
import time
from collections import deque

import numpy as np

from experiment_data import pad_daily_channels
from torch_runtime import DEVICE, n_params, nn, set_seed, sync, torch


class SinusoidalPositions(nn.Module):
    """Fixed sine/cosine position encodings from Vaswani et al. (2017), section 3.5."""

    def __init__(self, d_model, max_len):
        super().__init__()
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TransformerV2(nn.Module):
    """Pre-norm Transformer encoder with a context token.

    Tokens are the last L days of raw daily channels, each projected to d_model and
    given a sinusoidal position. One extra context token, projected from today's
    summary features, is appended; after the encoder, the context token's output gives
    the prediction.
    """

    def __init__(self, n_daily, n_ctx, d_model, n_heads, n_layers, dropout, seq_len):
        super().__init__()
        self.tok = nn.Linear(n_daily, d_model)
        self.pos = SinusoidalPositions(d_model, seq_len)
        if n_ctx > 0:
            self.ctx = nn.Linear(n_ctx, d_model)
            self.cls = None
        else:
            self.ctx = None
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        try:
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        except TypeError:
            self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x_daily, x_ctx=None):
        z = self.pos(self.tok(x_daily))
        if self.ctx is not None:
            c = self.ctx(x_ctx).unsqueeze(1)
        else:
            c = self.cls.expand(z.size(0), -1, -1)
        z = self.drop(torch.cat([z, c], dim=1))
        z = self.norm(self.encoder(z))
        return self.head(z[:, -1]).squeeze(-1)


def average_state(states: list[dict]) -> dict:
    """Element-wise mean of several state dicts (checkpoint averaging)."""
    return {k: torch.stack([s[k].float() for s in states]).mean(0).to(states[-1][k].dtype)
            for k in states[-1]}


def train_transformer(
    data: dict,
    y: np.ndarray,
    train_idx: np.ndarray,
    eval_sets: list[np.ndarray],
    cfg: dict,
    epochs: int,
    seed: int,
    record_every_epoch: bool = True,
    *,
    train_stride: int,
    label_smoothing: float,
    warmup_epochs: int,
    ckpt_average: int,
    use_context_token: bool,
) -> tuple[list[list[np.ndarray]], dict]:
    """Fits the Transformer on mini-batches of windows ending on each training day.

    Each epoch trains on every ``train_stride``-th training day (random offset), with
    label smoothing, linear warmup then inverse-square-root learning-rate decay, and
    gradient clipping. Predictions use the average of the last ``ckpt_average`` epochs'
    weights.

    Args:
        data: ``{'X': scaled summary features, 'Xd': scaled daily channels}``.
        y: Labels for every row (only rows in ``train_idx`` are used for fitting).
        train_idx: Training rows.
        eval_sets: Row indices to predict, one array per evaluation set.
        cfg: ``seq_len``, ``d_model``, ``n_heads``, ``n_layers``, ``dropout``, ``lr``,
            ``weight_decay`` and ``batch_size``.
        epochs: Passes over the (strided) training data.
        seed: Seed for every random generator.
        record_every_epoch: Record predictions after every epoch, or only the last.

    Returns:
        Logits per recorded epoch and evaluation set, and fit statistics.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    Xd, Xc = data["Xd"], data["X"]
    L = int(cfg["seq_len"])
    n_ctx = Xc.shape[1] if use_context_token else 0
    Xpad = torch.tensor(pad_daily_channels(Xd, L), device=DEVICE)
    Xc_t = torch.tensor(Xc.astype(np.float32), device=DEVICE)
    offsets = torch.arange(L, device=DEVICE)
    y_smooth = torch.tensor(np.nan_to_num(y) * (1 - label_smoothing) + 0.5 * label_smoothing,
                            dtype=torch.float32, device=DEVICE)

    def batch(idx_t):
        return Xpad[idx_t[:, None] + offsets], (Xc_t[idx_t] if n_ctx else None)

    model = TransformerV2(Xd.shape[1], n_ctx, int(cfg["d_model"]), int(cfg["n_heads"]),
                          int(cfg["n_layers"]), float(cfg["dropout"]), L).to(DEVICE)
    eval_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    bs = int(cfg["batch_size"])
    steps_per_epoch = int(np.ceil(len(train_idx) / train_stride / bs))
    warmup = max(1, warmup_epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min((step + 1) / warmup, (warmup / (step + 1)) ** 0.5))
    loss_fn = nn.BCEWithLogitsLoss()
    eval_t = [torch.tensor(e, dtype=torch.long, device=DEVICE) for e in eval_sets]
    recent = deque(maxlen=ckpt_average)
    history = []
    train_s = eval_s = 0.0
    steps = samples = 0
    for ep in range(epochs):
        sync()
        t0 = time.perf_counter()
        model.train()
        sub = train_idx[rng.integers(train_stride)::train_stride]
        samples += len(sub)
        perm = torch.tensor(rng.permutation(sub), dtype=torch.long, device=DEVICE)
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            xd, xc = batch(b)
            loss = loss_fn(model(xd, xc), y_smooth[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            steps += 1
        recent.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        sync()
        train_s += time.perf_counter() - t0
        if record_every_epoch or ep == epochs - 1:
            t0 = time.perf_counter()
            eval_model.load_state_dict(average_state(list(recent)))
            eval_model.eval()
            out = []
            with torch.no_grad():
                for e in eval_t:
                    z = [eval_model(*batch(e[s:s + 1024])).cpu().numpy() for s in range(0, len(e), 1024)]
                    out.append(np.concatenate(z))
            history.append(out)
            eval_s += time.perf_counter() - t0
    fit_stats = dict(train_seconds=train_s, eval_seconds=eval_s, epochs=epochs, steps=steps,
                     samples=samples, parameters=n_params(model))
    return history, fit_stats
