"""Train and save the stand-in models: ``python -m ai_waf.train``.

NSL-KDD has no HTTP payloads, so as the research doc specifies it is used only to
calibrate the score distribution: its attack share sets the operating point (the prior)
of the models. When the dataset is absent the share of the HTTP training set is used.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from benchmarks.workloads import DATA_DIR, training_set

from .model import WEIGHTS_FILE, LogisticModel, MLPModel, Standardizer, extract_features


def nsl_kdd_attack_share() -> float | None:
    path = DATA_DIR / "nslkdd" / "KDDTrain+.txt"
    if not path.exists():
        return None
    total = attacks = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\n").split(",")
            if len(fields) >= 42:
                total += 1
                attacks += fields[41] != "normal"
    return attacks / total if total else None


def features_of(requests) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([
        extract_features(r.method, r.path, r.body, r.endpoint_rate, r.principal_rate, not r.claims)
        for r in requests
    ])
    y = np.array([1.0 if r.malicious else 0.0 for r in requests])
    return x, y


def main(count: int = 6000, seed: int = 376, out: Path = WEIGHTS_FILE) -> dict:
    x, y = features_of(training_set(count, seed))
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    scaled = Standardizer(mean, std).apply(x)
    logistic = LogisticModel.fit(scaled, y)
    mlp = MLPModel.fit(scaled, y)

    share = nsl_kdd_attack_share()
    train_share = float(y.mean())
    # Shift the log-odds so the models operate at the calibration prior.
    shift = 0.0
    if share is not None:
        logit = lambda p: math.log(p / (1 - p))  # noqa: E731
        shift = logit(share) - logit(train_share)
        logistic.bias += shift
        mlp.b2 += shift

    data = {
        "features": list(__import__("ai_waf.model", fromlist=["FEATURES"]).FEATURES),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "models": {"logistic": logistic.to_json(), "mlp": mlp.to_json()},
        "calibration": {
            "training_attack_share": train_share,
            "nsl_kdd_attack_share": share,
            "log_odds_shift": shift,
        },
        "training": {"count": count, "seed": seed},
    }
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    report = {
        name: {
            "accuracy": float(((model.predict(scaled) >= 0.5) == (y == 1)).mean()),
        }
        for name, model in (("logistic", logistic), ("mlp", mlp))
    }
    print(json.dumps({"calibration": data["calibration"], "training_fit": report}, indent=1))
    return data


if __name__ == "__main__":
    main()
    sys.exit(0)
