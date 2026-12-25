"""Run the published PrecipNet network (McGranaghan et al.) without Keras, as in notebook 04."""
import json
import os
import pickle
import subprocess

import h5py
import numpy as np

FOLDER = os.environ.get("PRECIPNET_DIR", "/content/precipNet")


class PrecipNet:
    """Fair to score only on F16 in 2010: every other satellite and year was in its training data."""

    def __init__(self, folder=FOLDER):
        if not os.path.exists(folder):
            subprocess.run(["git", "clone", "-q", "https://github.com/rmcgranaghan/precipNet.git", folder], check=True)
        with open(f"{folder}/ml_model/inputfeature_labels.txt") as f:
            self.features = f.read().split()
        with open(f"{folder}/ml_model/input_data_scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)      # saved with an old scikit-learn, so expect a version warning
        self.layers = []
        with h5py.File(f"{folder}/ml_model/ml_model.h5") as f:
            for layer in json.loads(f.attrs["model_config"])["config"]["layers"]:
                if layer["class_name"] == "Dropout":      # only active during training
                    continue
                assert layer["class_name"] == "Dense", layer["class_name"]
                assert layer["config"]["activation"] in ("relu", "linear"), layer["config"]["activation"]
                group = f["model_weights"][layer["config"]["name"]]
                names = [w.decode() if isinstance(w, bytes) else w for w in group.attrs["weight_names"]]
                weights = {n.split("/")[-1].split(":")[0]: group[n][()] for n in names}
                self.layers.append((weights["kernel"], weights["bias"], layer["config"]["activation"]))

    def predict(self, df, chunk=50_000):
        """Predicted log10 flux for every row of `df`, which must hold all of `self.features`."""
        X, out = self.scaler.transform(df[self.features].to_numpy("float64")).astype("float32"), []
        for i in range(0, len(X), chunk):
            a = X[i:i + chunk]
            for kernel, bias, activation in self.layers:
                a = a @ kernel + bias
                if activation == "relu":
                    a = np.maximum(a, 0)
            out.append(a.ravel())
        return np.concatenate(out)
