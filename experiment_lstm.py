"""Stateful LSTM architecture and truncated recurrent training."""

import numpy as np
from torch import nn

from torch_runtime import DEVICE, set_seed, torch


class StatefulLSTM(nn.Module):
    """Input -> LSTM -> Dense(1) with sigmoid (applied in the loss)."""

    def __init__(self, n_features, hidden, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, state=None):
        out, state = self.lstm(x, state)
        return self.head(self.drop(out)).squeeze(-1), state

def train_lstm(
    scaled_features: np.ndarray,
    labels: np.ndarray,
    training_indices: np.ndarray,
    evaluation_sets: list[np.ndarray],
    config: dict,
    epochs: int,
    seed: int,
    record_every_epoch: bool = True,
) -> list[list[np.ndarray]]:
    """Fits a stateful LSTM with truncated backpropagation through time.

    Args:
        scaled_features: Scaled features in chronological row order.
        labels: Binary labels, including the development and test periods when applicable.
        training_indices: Row indices available for fitting.
        evaluation_sets: Evaluation row indices grouped by evaluation set.
        config: Neural architecture and optimizer settings.
        epochs: Number of passes over the training data.
        seed: Seed used to initialize random generators.
        record_every_epoch: Whether to record evaluation predictions after every epoch or only at the end.

    Returns:
        Predictions grouped by recorded epoch and evaluation set.

    Notes:
        Advances seeded global RNGs. Carries recurrent state across chunks while detaching gradients at chunk boundaries.
    """
    assert training_indices[0] == 0 and np.all(np.diff(training_indices) == 1)
    set_seed(seed)
    training_end = int(training_indices[-1]) + 1
    evaluation_end = int(max(indices.max() for indices in evaluation_sets)) + 1
    feature_tensor = torch.tensor(scaled_features[:evaluation_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
    label_tensor = torch.tensor(labels[:training_end], dtype=torch.float32, device=DEVICE).unsqueeze(0)
    model = StatefulLSTM(scaled_features.shape[1], config["hidden"], config["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    loss_function = nn.BCEWithLogitsLoss()
    chunk_length = config["tbptt"]
    prediction_history = []
    for epoch in range(epochs):
        model.train()
        state = None
        for chunk_start in range(0, training_end, chunk_length):
            chunk_end = min(chunk_start + chunk_length, training_end)
            logits, state = model(feature_tensor[:, chunk_start:chunk_end], state)
            loss = loss_function(logits, label_tensor[:, chunk_start:chunk_end])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = tuple(state_tensor.detach() for state_tensor in state)
        if not record_every_epoch and epoch < epochs - 1:
            continue
        model.eval()
        with torch.no_grad():
            logits, _ = model(feature_tensor)
            probabilities = torch.sigmoid(logits)[0].cpu().numpy()
        prediction_history.append([probabilities[indices] for indices in evaluation_sets])
    return prediction_history
