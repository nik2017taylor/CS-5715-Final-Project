"""Stateful LSTM (the paper's model) and truncated recurrent training."""

import time

import numpy as np

from torch_runtime import DEVICE, n_params, nn, set_seed, sync, torch


class StatefulLSTM(nn.Module):
    """Input -> LSTM -> Dropout -> Dense(1); the sigmoid is applied in the loss."""

    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        out, state = self.lstm(x, state)
        return self.head(self.drop(out)).squeeze(-1), state


def train_lstm(
    data: dict,
    y: np.ndarray,
    train_idx: np.ndarray,
    eval_sets: list[np.ndarray],
    cfg: dict,
    epochs: int,
    seed: int,
    record_every_epoch: bool = True,
) -> tuple[list[list[np.ndarray]], dict]:
    """Fits a stateful LSTM with truncated backpropagation through time.

    The whole history is one sequence with one time step per trading day; the hidden
    state is carried across the training period and gradients are cut every
    ``cfg['tbptt']`` days. For prediction a fresh state runs from the first day forward,
    so the prediction at day t uses inputs up to t only.

    Args:
        data: ``{'X': scaled summary features}`` in chronological row order.
        y: Labels for every row (only rows in ``train_idx`` are used for fitting).
        train_idx: Training rows; must be 0, 1, ..., k.
        eval_sets: Row indices to predict, one array per evaluation set.
        cfg: ``hidden``, ``dropout``, ``lr`` and ``tbptt``.
        epochs: Passes over the training data.
        seed: Seed for every random generator.
        record_every_epoch: Record predictions after every epoch, or only the last.

    Returns:
        Logits per recorded epoch and evaluation set, and fit statistics (timings,
        epochs, optimiser steps, samples processed, parameters).
    """
    Xs = data["X"]
    assert train_idx[0] == 0 and np.all(np.diff(train_idx) == 1)
    set_seed(seed)
    train_end = int(train_idx[-1]) + 1
    eval_end = int(max(e.max() for e in eval_sets)) + 1
    X_t = torch.tensor(Xs[:eval_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
    y_t = torch.tensor(y[:train_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
    model = StatefulLSTM(Xs.shape[1], int(cfg["hidden"]), float(cfg["dropout"])).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]))
    loss_fn = nn.BCEWithLogitsLoss()
    T = int(cfg["tbptt"])
    history = []
    train_s = eval_s = 0.0
    steps = 0
    for ep in range(epochs):
        sync()
        t0 = time.perf_counter()
        model.train()
        state = None
        for s in range(0, train_end, T):
            e = min(s + T, train_end)
            logits, state = model(X_t[:, s:e], state)
            loss = loss_fn(logits, y_t[:, s:e])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            state = tuple(h.detach() for h in state)
        sync()
        train_s += time.perf_counter() - t0
        if record_every_epoch or ep == epochs - 1:
            t0 = time.perf_counter()
            model.eval()
            with torch.no_grad():
                logits, _ = model(X_t)
                z = logits[0].cpu().numpy()
            history.append([z[idx] for idx in eval_sets])
            eval_s += time.perf_counter() - t0
    fit_stats = dict(train_seconds=train_s, eval_seconds=eval_s, epochs=epochs, steps=steps,
                     samples=epochs * train_end, parameters=n_params(model))
    return history, fit_stats
