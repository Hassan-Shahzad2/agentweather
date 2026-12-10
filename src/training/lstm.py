"""Deep learning family: an LSTM that reads the last 72 hours and outputs all 24 horizons.

One network per target keeps the interface the same as the other models. Inputs are a compact
set of hourly columns (the six metrics and their main drivers plus time encodings), scaled with
training statistics. Seeds are fixed, so a re-run gives the same model on the same machine.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.training.data import HORIZONS, Dataset

INPUTS = ["aqi_us", "temp_c", "precip_mm", "humidity_pct", "uv_index", "wind_speed_ms",
          "wind_dir_sin", "wind_dir_cos", "pm2_5", "pm10", "dew_point_c", "pressure_hpa",
          "cloud_cover_pct", "wind_gust_ms", "is_day", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
SEED = 42


class LSTM:
    name, family = "lstm", "deep_learning"

    def __init__(self, window: int = 72, hidden: int = 48, epochs: int = 12, batch: int = 256,
                 lr: float = 2e-3, stride: int = 2, patience: int = 3):
        self.window, self.hidden, self.epochs, self.batch = window, hidden, epochs, batch
        self.lr, self.stride, self.patience = lr, stride, patience

    # ----- data -----
    def _inputs(self, ds: Dataset) -> np.ndarray:
        cols = [c for c in INPUTS if c in ds.frame]
        self.cols = getattr(self, "cols", cols)
        X = ds.frame[self.cols].to_numpy(dtype=np.float32)
        X = (X - self.x_mean) / self.x_std
        return np.nan_to_num(X, nan=0.0)

    def _windows(self, X: np.ndarray, pos: np.ndarray) -> np.ndarray:
        idx = pos[:, None] + np.arange(-self.window + 1, 1)[None, :]
        return X[np.clip(idx, 0, None)]

    def _net(self, n_in):
        import torch

        class Net(torch.nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = torch.nn.LSTM(n_in, self.hidden, batch_first=True)
                s.head = torch.nn.Sequential(torch.nn.Linear(self.hidden + n_in, 64), torch.nn.ReLU(),
                                             torch.nn.Linear(64, len(HORIZONS)))

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(torch.cat([out[:, -1], x[:, -1]], dim=1))

        return Net()

    # ----- training -----
    def fit(self, ds: Dataset, target: str, rows: pd.Index):
        import torch

        torch.manual_seed(SEED)
        np.random.seed(SEED)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.classifier = target == "rain_occurred"
        self.cols = [c for c in INPUTS if c in ds.frame]
        tr = ds.frame.loc[rows, self.cols].to_numpy(dtype=np.float32)
        self.x_mean, self.x_std = np.nanmean(tr, axis=0), np.nanstd(tr, axis=0)
        self.x_std[~(self.x_std > 0)] = 1.0
        X = self._inputs(ds)
        Y = ds.labels[target].to_numpy(dtype=np.float32)
        M = ds.usable[target].to_numpy()
        pos = ds.frame.index.get_indexer(rows)
        pos = pos[(pos >= self.window - 1) & M[pos].any(axis=1)][:: self.stride]
        if self.classifier:
            self.y_mean, self.y_std = 0.0, 1.0
        else:
            self.y_mean = float(np.nanmean(Y[pos][M[pos]]))
            self.y_std = float(np.nanstd(Y[pos][M[pos]])) or 1.0
        Yn = np.nan_to_num((Y - self.y_mean) / self.y_std)
        cut = int(len(pos) * 0.9)                                   # last 10 %: early stopping
        train_pos, check_pos = pos[:cut], pos[cut:]
        self.net = self._net(len(self.cols))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = (torch.nn.BCEWithLogitsLoss(reduction="none") if self.classifier
                   else torch.nn.SmoothL1Loss(reduction="none"))

        def batches(p, shuffle):
            order = np.random.permutation(len(p)) if shuffle else np.arange(len(p))
            for i in range(0, len(p), self.batch):
                b = p[order[i:i + self.batch]]
                yield (torch.from_numpy(self._windows(X, b)), torch.from_numpy(Yn[b]),
                       torch.from_numpy(M[b].astype(np.float32)))

        best, best_state, wait = np.inf, None, 0
        self.history = []
        for epoch in range(self.epochs):
            self.net.train()
            for xb, yb, mb in batches(train_pos, True):
                opt.zero_grad()
                loss = (loss_fn(self.net(xb), yb) * mb).sum() / mb.sum().clamp(min=1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
            self.net.eval()
            with torch.no_grad():
                tot = sum(float((loss_fn(self.net(xb), yb) * mb).sum()) for xb, yb, mb in batches(check_pos, False))
                cnt = sum(float(mb.sum()) for _, _, mb in batches(check_pos, False))
            val = tot / max(cnt, 1)
            self.history.append(val)
            if val < best - 1e-4:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.epochs_run = len(self.history)
        return self

    def predict(self, ds: Dataset, target: str, rows: pd.Index) -> np.ndarray:
        import torch

        X = self._inputs(ds)
        pos = ds.frame.index.get_indexer(rows)
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(pos), 2048):
                z = self.net(torch.from_numpy(self._windows(X, pos[i:i + 2048]))).numpy()
                out.append(1 / (1 + np.exp(-z)) if self.classifier else z * self.y_std + self.y_mean)
        return np.vstack(out) if out else np.empty((0, len(HORIZONS)))

    # torch modules do not pickle well across versions: store the weights instead
    def __getstate__(self):
        state = self.__dict__.copy()
        if "net" in state:
            state["net_state"] = {k: v.cpu().numpy() for k, v in self.net.state_dict().items()}
            del state["net"]
        return state

    def __setstate__(self, state):
        import torch

        weights = state.pop("net_state", None)
        self.__dict__.update(state)
        if weights is not None:
            self.net = self._net(len(self.cols))
            self.net.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
