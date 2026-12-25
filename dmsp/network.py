"""A plain neural network that sees one minute at a time: SAITS without the sequence."""
import time

import numpy as np
import torch
from torch import nn

from . import config as C

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MinuteNetwork:
    """Three hidden layers. With 25 inputs it has about 140,000 weights, a similar size to SAITS."""

    def __init__(self, n_inputs, mean, std, y_mean, y_std, width=256):
        self.mean, self.std, self.y_mean, self.y_std = mean, std, y_mean, y_std
        layers = []
        for n in (n_inputs, width, width):
            layers += [nn.Linear(n, width), nn.ReLU(), nn.Dropout(0.1)]
        self.net = nn.Sequential(*layers, nn.Linear(width, 1)).to(DEVICE)

    def scale(self, X):
        return torch.from_numpy((X - self.mean) / self.std).to(DEVICE)

    @torch.no_grad()
    def predict(self, X, batch=100_000):
        """Predicted log flux for each row of X (float32, unscaled)."""
        self.net.eval()
        out = [self.net(self.scale(X[i:i + batch])).cpu().numpy().ravel() for i in range(0, len(X), batch)]
        return np.concatenate(out) * self.y_std + self.y_mean


def train_network(name, X, y, X_val, y_val, seed=C.SEED, epochs=40, patience=6, batch=1024):
    """Train on squared error and keep the epoch with the lowest validation RMSE.

    Loads the model from Drive instead if this experiment has already finished.
    """
    X, y = np.asarray(X, "float32"), np.asarray(y, "float32")
    torch.manual_seed(seed)
    # Column by column in float64: float32 sums over a million rows lose precision.
    mean = np.array([X[:, j].astype("float64").mean() for j in range(X.shape[1])], "float32")
    std = np.array([X[:, j].astype("float64").std() for j in range(X.shape[1])], "float32") + 1e-8
    model = MinuteNetwork(X.shape[1], mean, std, float(y.astype("float64").mean()), float(y.astype("float64").std()))
    recipe = {"n_inputs": X.shape[1], "n_train": len(X), "seed": seed, "epochs": epochs, "patience": patience,
              "batch": batch}
    path = C.MODELS_DIR / "network_runs" / f"{name.replace(' ', '_')}_seed{seed}.pt"
    label = f"{name}, seed {seed}"
    if path.exists():
        saved = torch.load(path, map_location=DEVICE, weights_only=True)
        if saved["recipe"] == recipe:
            model.net.load_state_dict(saved["weights"])
            print(f"{label}: loaded from Drive (validation RMSE {saved['val_rmse']:.4f})")
            return model
        print(f"{label}: settings changed, training again")

    inputs = model.scale(X)
    target = torch.from_numpy((y - model.y_mean) / model.y_std).to(DEVICE)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=1e-3)
    generator = torch.Generator(DEVICE).manual_seed(seed)
    best, best_epoch, best_weights, started = np.inf, 0, None, time.time()
    for epoch in range(1, epochs + 1):
        model.net.train()
        for index in torch.randperm(len(inputs), device=DEVICE, generator=generator).split(batch):
            loss = nn.functional.mse_loss(model.net(inputs[index])[:, 0], target[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        rmse = float(np.sqrt(np.mean((model.predict(X_val) - y_val) ** 2)))
        if rmse < best:
            best, best_epoch = rmse, epoch
            best_weights = {k: v.detach().clone() for k, v in model.net.state_dict().items()}
        print(f"\r{label}: epoch {epoch}, validation RMSE {rmse:.4f} (best {best:.4f})   ", end="")
        if epoch - best_epoch >= patience:
            break
    if best_weights is None:
        raise RuntimeError(f"{label}: validation error was never a number")
    model.net.load_state_dict(best_weights)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"recipe": recipe, "weights": best_weights, "val_rmse": best}, path)
    print(f"\n   finished in {(time.time() - started) / 60:.1f} min, best epoch {best_epoch}")
    return model
