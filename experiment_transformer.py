"""Transformer encoder architecture and trailing-window training."""

import numpy as np
from torch import nn

from torch_runtime import DEVICE, set_seed, torch


class TransformerClassifier(nn.Module):
    """
    Each sample is the last L days of the 69 features. Linear projection +
    learned positional embedding -> pre-norm Transformer encoder -> pooled
    representation (most recent day concatenated with the mean over the window)
    -> Dense(1).
    """

    def __init__(self, n_features, seq_len, d_model, n_heads, n_layers, dropout):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.in_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model,
                                           dropout=dropout, batch_first=True, norm_first=True)
        try:
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        except TypeError:                                   # older PyTorch
            self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d_model, 1))

    def forward(self, x):
        z = self.in_drop(self.inp(x) + self.pos)
        z = self.norm(self.encoder(z))
        pooled = torch.cat([z[:, -1], z.mean(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)

def _index_batches(indices, batch_size):
    for start in range(0, len(indices), batch_size):
        yield indices[start:start + batch_size]


def _fit_transformer_epoch(model, optimizer, loss_function, shuffled_indices,
                           batch_size, feature_windows, labels):
    model.train()
    for batch_indices in _index_batches(shuffled_indices, batch_size):
        logits = model(feature_windows(batch_indices))
        loss = loss_function(logits, labels[batch_indices])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


@torch.no_grad()
def _predict_transformer(model, evaluation_indices, feature_windows, batch_size):
    model.eval()
    predictions_by_set = []
    for indices in evaluation_indices:
        probabilities_by_batch = []
        for batch in _index_batches(indices, batch_size):
            logits = model(feature_windows(batch))
            probabilities_by_batch.append(torch.sigmoid(logits).cpu().numpy())
        predictions_by_set.append(np.concatenate(probabilities_by_batch))
    return predictions_by_set


def train_transformer(
    scaled_features: np.ndarray,
    target_labels: np.ndarray,
    train_indices: np.ndarray,
    evaluation_sets: list[np.ndarray],
    config: dict,
    epochs: int,
    seed: int,
    record_every_epoch: bool = True,
) -> list[list[np.ndarray]]:
    """Fit a Transformer and return probabilities by epoch and evaluation set.

    Each feature window ends on its forecast date. With
    `record_every_epoch=False`, the history contains only the final epoch.
    This function resets the Python, NumPy, and PyTorch random seeds.
    """
    set_seed(seed)
    window_length = config["seq_len"]
    feature_count = scaled_features.shape[1]

    # A zero represents a training-set feature mean after standardization.
    padding = np.zeros((window_length - 1, feature_count), dtype=np.float32)
    padded_features = np.vstack([padding, scaled_features.astype(np.float32)])
    feature_tensor = torch.tensor(padded_features, device=DEVICE)
    window_offsets = torch.arange(window_length, device=DEVICE)
    labels = torch.tensor(np.nan_to_num(target_labels), dtype=torch.float32, device=DEVICE)

    def feature_windows(forecast_indices):
        window_indices = forecast_indices[:, None] + window_offsets
        return feature_tensor[window_indices]

    model = TransformerClassifier(
        feature_count, window_length, config["d_model"], config["n_heads"],
        config["n_layers"], config["dropout"],
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
    )
    loss_function = nn.BCEWithLogitsLoss()
    training_indices = torch.tensor(train_indices, dtype=torch.long, device=DEVICE)
    evaluation_indices = [
        torch.tensor(indices, dtype=torch.long, device=DEVICE) for indices in evaluation_sets
    ]
    training_batch_size = config["batch_size"]
    evaluation_batch_size = 1024
    shuffle_generator = torch.Generator(device="cpu").manual_seed(seed)
    prediction_history = []

    for epoch in range(epochs):
        shuffle_order = torch.randperm(len(training_indices), generator=shuffle_generator)
        shuffled_indices = training_indices[shuffle_order.to(DEVICE)]
        _fit_transformer_epoch(
            model, optimizer, loss_function, shuffled_indices,
            training_batch_size, feature_windows, labels,
        )
        if not record_every_epoch and epoch < epochs - 1:
            continue
        predictions = _predict_transformer(
            model, evaluation_indices, feature_windows, evaluation_batch_size,
        )
        prediction_history.append(predictions)

    return prediction_history
