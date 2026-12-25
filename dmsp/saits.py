"""Train SAITS with control over what is hidden and which loss is used, and resume after disconnects.

The network is PyPOTS' SAITS, unchanged. The training loop is ours because PyPOTS always hides
random single values from every feature, while this project is scored on runs of missing flux.
"""
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from pypots.imputation import SAITS
from pypots.nn.modules.loss import MAE, MSE
from pypots.utils.logging import logger

from . import config as C
from .windows import Scaler

logger.disabled = True      # PyPOTS warns that it does not save models; train() saves them instead
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass(frozen=True)
class Settings:
    """One SAITS experiment. `features` must start with the target."""
    name: str
    features: tuple
    hide: str = "gaps"            # "points": PyPOTS default; "gaps": runs of flux; "tail": the last minutes;
                                  # "all": all flux, so SAITS never sees any
    loss: str = "mse"             # "mse" matches RMSE scoring; "mae" is the PyPOTS default
    hide_in_tail: tuple = ()      # with hide="tail": other features to hide there as well
    max_hidden: int = 30          # longest run of hidden flux, in minutes
    d_model: int = 64
    n_layers: int = 2


class TrainedSAITS:
    def __init__(self, settings, seq_len, scaler, seed):
        self.settings, self.seq_len, self.scaler, self.seed = settings, seq_len, scaler, seed
        d = settings.d_model
        loss = {"mse": MSE, "mae": MAE}[settings.loss]
        torch.manual_seed(seed)
        self.net = SAITS(n_steps=seq_len, n_features=len(settings.features), n_layers=settings.n_layers,
                         d_model=d, n_heads=4, d_k=d // 4, d_v=d // 4, d_ffn=2 * d, dropout=0.1,
                         training_loss=loss, device=DEVICE, verbose=False).model

    @torch.no_grad()
    def predict(self, X, batch=1024):
        """Predicted log flux for every minute. X is unscaled, with NaN wherever a value is unknown."""
        self.net.eval()
        scaled, out = torch.from_numpy(self.scaler.transform(X)), []
        for x in scaled.split(batch):
            x = x.to(DEVICE)
            known = torch.isfinite(x).float()
            result = self.net({"X": torch.nan_to_num(x), "missing_mask": known})
            out.append(result["reconstruction"][..., 0].cpu().numpy())
        return self.scaler.inverse_target(np.concatenate(out))


def _choose_hidden(known, s, generator):
    """Pick the values to hide in one training batch. Returns (score these, hide these)."""
    n, steps, n_features = known.shape
    device = known.device
    if s.hide == "points":
        chosen = (torch.rand(known.shape, device=device, generator=generator) < 0.2) & known
        return chosen, chosen
    if s.hide == "all":
        chosen = torch.zeros_like(known)
        chosen[..., 0] = known[..., 0]
        return chosen, chosen
    length = torch.randint(5, s.max_hidden + 1, (n,), device=device, generator=generator)
    if s.hide == "tail":
        start = steps - length
    else:
        start = (torch.rand(n, device=device, generator=generator) * (steps - length + 1)).long()
    t = torch.arange(steps, device=device)
    run = (t >= start[:, None]) & (t < (start + length)[:, None])
    score = torch.zeros_like(known)
    score[..., 0] = run & known[..., 0]
    hidden = score.clone()
    if s.hide == "tail":
        for name in s.hide_in_tail:
            hidden[..., s.features.index(name)] = run & known[..., s.features.index(name)]
    return score, hidden


def train(settings, X_train, validation, seed=C.SEED, epochs=40, patience=6, batch=128, retrain=False,
          only_load=False):
    """Train one model, or load it from Drive if the same experiment has already finished.

    `validation` is a list of (hidden X, mask, true flux) tuples. The epoch with the lowest
    RMSE, averaged over them, is kept. Returns (model, info). With `only_load`, a missing model is
    an error instead of the start of a long training run.
    """
    seq_len = X_train.shape[1]
    model = TrainedSAITS(settings, seq_len, Scaler().fit(X_train), seed)
    recipe = {**asdict(settings), "seq_len": seq_len, "seed": seed, "epochs": epochs, "patience": patience,
              "batch": batch, "n_train": len(X_train)}
    recipe = {k: list(v) if isinstance(v, tuple) else v for k, v in recipe.items()}
    path = C.MODELS_DIR / "saits_runs" / f"{settings.name.replace(' ', '_')}_{seq_len}min_seed{seed}.pt"
    label = f"{settings.name}, seed {seed}"

    if path.exists() and not retrain:
        saved = torch.load(path, map_location=DEVICE, weights_only=True)
        if saved["recipe"] == recipe:
            model.net.load_state_dict(saved["weights"])
            print(f"{label}: loaded from Drive (validation RMSE {saved['info']['val_rmse']:.4f})")
            return model, saved["info"]
        print(f"{label}: settings changed, training again")

    if only_load:
        raise FileNotFoundError(f"No finished model for '{label}' with these settings in {path.parent}. "
                                "Run the notebook that trains it first, with the same EPOCHS and PATIENCE.")

    X = torch.from_numpy(model.scaler.transform(X_train)).to(DEVICE)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=1e-3)
    generator = torch.Generator(DEVICE).manual_seed(seed)
    best, best_weights, best_epoch, started = np.inf, None, 0, time.time()
    for epoch in range(1, epochs + 1):
        model.net.train()
        for index in torch.randperm(len(X), device=DEVICE, generator=generator).split(batch):
            x = X[index]
            known = torch.isfinite(x)
            score, hidden = _choose_hidden(known, settings, generator)
            x = torch.nan_to_num(x)
            visible = (known & ~hidden).float()
            loss = model.net({"X": x * visible, "missing_mask": visible, "X_ori": x,
                              "indicating_mask": score.float()}, calc_criterion=True)["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        errors = [np.sqrt(np.mean((model.predict(x)[m] - y[m]) ** 2)) for x, m, y in validation]
        rmse = float(np.mean(errors))
        if rmse < best:
            best, best_epoch = rmse, epoch
            best_weights = {k: v.detach().clone() for k, v in model.net.state_dict().items()}
        print(f"\r{label}: epoch {epoch}, validation RMSE {rmse:.4f} (best {best:.4f})   ", end="")
        if epoch - best_epoch >= patience:
            break
    if best_weights is None:
        raise RuntimeError(f"{label}: validation error was never a number")
    model.net.load_state_dict(best_weights)
    info = {"val_rmse": best, "best_epoch": best_epoch, "minutes": round((time.time() - started) / 60, 1)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"recipe": recipe, "weights": best_weights, "info": info}, path)
    print(f"\n   finished in {info['minutes']} min, best epoch {best_epoch}")
    return model, info
