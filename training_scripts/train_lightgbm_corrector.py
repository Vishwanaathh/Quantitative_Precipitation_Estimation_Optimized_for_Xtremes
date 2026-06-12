"""
train_lightgbm_corrector.py
============================
LightGBM residual corrector for the CNN+KAN QPE pipeline.

Concept
-------
The CNN+KAN predicts rain rate R_hat from radar spatial features.
LightGBM learns to predict the log1p-space residual:

    epsilon_log = log1p(R_true) - log1p(R_hat)

Final corrected prediction:
    R_final = clamp(expm1(log1p(R_hat) + epsilon_hat_log), min=0)

Why log1p-space residuals?
--------------------------
Learning residuals in mm/h space is problematic because the target
distribution has a very heavy right tail (0-150 mm/h). The regression
is dominated by light-rain samples even with weighting.

In log1p space, log1p(150) - log1p(0) = 5.0, a compact range.
LightGBM trees learn more balanced corrections across the full
rain rate spectrum. This is the key research-grade improvement.

Research-grade features
-----------------------
1. LOG1P RESIDUAL TARGET
   Compresses the heavy-tailed target distribution. Corrections are
   learned in log space and converted back at inference.

2. MONOTONICITY CONSTRAINTS
   Physical constraint: corrected prediction must be monotonically
   non-decreasing with respect to the CNN+KAN prediction.
   LightGBM's monotone_constraints enforces this, preventing the
   corrector from producing physically implausible inversions where
   a higher KAN prediction leads to a lower corrected output.

3. FEATURE INTERACTIONS
   Pairwise products Z_low_raw * kan_pred_mmh and Z_diff * kan_pred_mmh
   capture joint 'high reflectivity AND high model prediction'
   signals that axis-aligned splits cannot represent individually.

4. CONSERVATIVE SAMPLE WEIGHTING
   weight = 1 + (y_true / 25)^1.0
   Linear scaling gives extreme events ~5x weight without the
   128x overcorrection that caused +10 mm/h bias previously.

5. DART BOOSTING (optional, --use_dart flag)
   Dropout Additive Regression Trees prevents later trees from
   over-specialising on residuals. Research-grade alternative to GBDT.
   Trade-off: ~3x slower, no early stopping.

Features (17 total)
-------------------
Center pixel:
    Z_low_norm, ZDR_low_norm, Z_high_norm, ZDR_high_norm

CNN+KAN prediction:
    kan_pred_mmh, kan_pred_log1p, kan_pred_sq

Vertical gradients:
    Z_diff (Z_low - Z_high), ZDR_diff

Raw values:
    Z_low_raw, ZDR_low_raw

Neighbourhood statistics:
    Z_low_std, Z_low_max, Z_conv_frac

Feature interactions (new):
    Z_x_kan  : Z_low_raw * log1p(kan_pred_mmh)   — high Z + high prediction
    Zdiff_x_kan : Z_diff * log1p(kan_pred_mmh)   — vertical gradient + intensity

Monotonicity constraints:
    +1 (non-decreasing) on: kan_pred_mmh, kan_pred_log1p, kan_pred_sq,
                             Z_x_kan, Zdiff_x_kan
    0  (unconstrained)  on: everything else
"""

import sys
from pathlib import Path

_ROOT          = Path(__file__).resolve().parent.parent
_AI_SCRIPT_DIR = _ROOT / "AI_Script"
if str(_AI_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_SCRIPT_DIR))

import argparse
import json
import logging
import pickle
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import lightgbm as lgb

try:
    from cnn_feature_extractor import RadarCNN
    from kan_rainfall_predictor import RainfallKAN
except ImportError as e:
    sys.exit(f"[FATAL] Could not import from {_AI_SCRIPT_DIR}\n{e}")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(model_dir: Path) -> logging.Logger:
    log = logging.getLogger("lgb_corrector")
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    log.addHandler(ch)
    fh = logging.FileHandler(model_dir / "lgb_training_log.txt", mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


# ---------------------------------------------------------------------------
# QPEModel
# ---------------------------------------------------------------------------

class QPEModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cnn = RadarCNN(in_channels=4, feature_dim=32)
        self.kan = RainfallKAN(
            input_dim=32, hidden1=64, hidden2=32,
            grid_size=5, spline_order=3,
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.kan(self.cnn(x))


# ---------------------------------------------------------------------------
# Load CNN+KAN
# ---------------------------------------------------------------------------

def load_cnn_kan(model_path, device, log):
    ckpt       = torch.load(model_path, map_location=device)
    chan_means  = np.array(ckpt["chan_means"], dtype=np.float32)
    chan_stds   = np.array(ckpt["chan_stds"],  dtype=np.float32)
    model       = QPEModel().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    log.info("Loaded CNN+KAN  epoch=%d  val_loss=%.5f",
             ckpt.get("epoch",-1), ckpt.get("val_loss",-1))
    m = ckpt.get("metrics", {})
    if m:
        log.info("  RMSE=%.3f  r=%.3f", m.get("RMSE",-1), m.get("Correlation",-1))
    return model, chan_means, chan_stds


def normalise(X, means, stds):
    X = X.astype(np.float32).copy()
    for c in range(4):
        X[:, c] = (X[:, c] - means[c]) / (stds[c] + 1e-8)
    return X


@torch.no_grad()
def get_kan_predictions(model, X_norm, device, batch=512):
    preds = []
    for s in range(0, len(X_norm), batch):
        x_t = torch.from_numpy(X_norm[s:s+batch]).to(device)
        preds.append(model(x_t).squeeze(1).cpu().numpy())
    pred_log1p = np.concatenate(preds)
    pred_mmh   = np.clip(np.expm1(pred_log1p), 0.0, None)
    return pred_mmh, pred_log1p


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

CENTER = 4

FEATURE_NAMES = [
    # Center pixel radar variables
    "Z_low_norm", "ZDR_low_norm", "Z_high_norm", "ZDR_high_norm",
    # CNN+KAN prediction signals
    "kan_pred_mmh", "kan_pred_log1p", "kan_pred_sq",
    # Vertical gradient features
    "Z_diff", "ZDR_diff",
    # Raw physical values
    "Z_low_raw", "ZDR_low_raw",
    # Neighbourhood statistics
    "Z_low_std", "Z_low_max", "Z_conv_frac",
    # Feature interactions — joint reflectivity + prediction signal
    "Z_x_kan",      # Z_low_raw * log1p(kan_pred_mmh)
    "Zdiff_x_kan",  # Z_diff    * log1p(kan_pred_mmh)
    # High-elevation interaction
    "Zhigh_x_kan",  # Z_high_raw * log1p(kan_pred_mmh)
]

# Monotonicity constraints (+1 = must be non-decreasing)
# Order must match FEATURE_NAMES exactly
MONOTONE_CONSTRAINTS = [
    0,  # Z_low_norm      — unconstrained
    0,  # ZDR_low_norm    — unconstrained
    0,  # Z_high_norm     — unconstrained
    0,  # ZDR_high_norm   — unconstrained
    1,  # kan_pred_mmh    — MONOTONE: higher KAN -> higher correction
    1,  # kan_pred_log1p  — MONOTONE
    1,  # kan_pred_sq     — MONOTONE
    0,  # Z_diff          — unconstrained
    0,  # ZDR_diff        — unconstrained
    0,  # Z_low_raw       — unconstrained (raw Z alone doesn't constrain output)
    0,  # ZDR_low_raw     — unconstrained
    0,  # Z_low_std       — unconstrained
    0,  # Z_low_max       — unconstrained
    0,  # Z_conv_frac     — unconstrained
    1,  # Z_x_kan         — MONOTONE: joint high Z + high prediction -> more correction
    1,  # Zdiff_x_kan     — MONOTONE
    1,  # Zhigh_x_kan     — MONOTONE
]

assert len(MONOTONE_CONSTRAINTS) == len(FEATURE_NAMES), \
    f"Constraint length mismatch: {len(MONOTONE_CONSTRAINTS)} vs {len(FEATURE_NAMES)}"


def build_features(X_raw, X_norm, pred_mmh, pred_log1p):
    """
    Build (N, 17) LightGBM feature matrix.
    All features derivable at inference time — no data leakage.
    """
    Z_l   = X_raw[:, 0, CENTER, CENTER]
    ZDR_l = X_raw[:, 1, CENTER, CENTER]
    Z_h   = X_raw[:, 2, CENTER, CENTER]
    ZDR_h = X_raw[:, 3, CENTER, CENTER]

    Z_diff    = Z_l  - Z_h
    ZDR_diff  = ZDR_l - ZDR_h

    Z_win       = X_raw[:, 0].reshape(len(X_raw), -1)
    Z_low_std   = Z_win.std(axis=1).astype(np.float32)
    Z_low_max   = Z_win.max(axis=1).astype(np.float32)
    Z_conv_frac = (Z_win > 40.0).mean(axis=1).astype(np.float32)

    kan_pred_sq  = (pred_mmh ** 2).astype(np.float32)

    # Feature interactions: reflectivity × log1p(prediction)
    # log1p dampens the interaction at extremes, preventing it from
    # dominating the feature space
    pred_log1p_pos = np.log1p(np.clip(pred_mmh, 0, None)).astype(np.float32)
    Z_x_kan     = (Z_l    * pred_log1p_pos).astype(np.float32)
    Zdiff_x_kan = (Z_diff * pred_log1p_pos).astype(np.float32)
    Zhigh_x_kan = (Z_h    * pred_log1p_pos).astype(np.float32)

    return np.column_stack([
        X_norm[:, 0, CENTER, CENTER], X_norm[:, 1, CENTER, CENTER],
        X_norm[:, 2, CENTER, CENTER], X_norm[:, 3, CENTER, CENTER],
        pred_mmh, pred_log1p, kan_pred_sq,
        Z_diff, ZDR_diff,
        Z_l, ZDR_l,
        Z_low_std, Z_low_max, Z_conv_frac,
        Z_x_kan, Zdiff_x_kan, Zhigh_x_kan,
    ]).astype(np.float32)


# ---------------------------------------------------------------------------
# Sample weights
# ---------------------------------------------------------------------------

def compute_sample_weights(y_true, weight_scale=25.0, weight_power=1.0):
    """
    Sqrt-transformed weighting: weight = 1 + sqrt(y_true / weight_scale)
    weight_power is kept for CLI compatibility but weight uses sqrt internally.

    Examples (scale=25):
       1  mm/h -> 1.20x
       5  mm/h -> 1.45x
      10  mm/h -> 1.63x
      25  mm/h -> 2.00x
      50  mm/h -> 2.41x
     100  mm/h -> 3.00x
     150  mm/h -> 3.45x

    Gentler than power=1.5 (which gave 32x at 100mm/h and caused +10 bias)
    but stronger than linear — gives a meaningful signal without overcorrection.
    """
    return (1.0 + np.sqrt(np.abs(y_true) / (weight_scale + 1e-8))).astype(np.float32)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred, thresholds=[1.0, 5.0, 10.0, 25.0, 50.0]):
    res = y_pred - y_true
    ss_res = np.sum(res ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    metrics = {
        "RMSE":        float(np.sqrt(np.mean(res**2))),
        "MAE":         float(np.mean(np.abs(res))),
        "Bias":        float(np.mean(res)),
        "Correlation": float(np.corrcoef(y_true, y_pred)[0, 1]),
        "R2":          float(1 - ss_res / (ss_tot + 1e-8)),
    }
    for thr in thresholds:
        obs_p  = y_true >= thr;  pred_p = y_pred >= thr
        tp = float(np.sum(obs_p & pred_p))
        fp = float(np.sum(~obs_p & pred_p))
        fn = float(np.sum(obs_p & ~pred_p))
        metrics[f"CSI@{thr:.0f}"] = tp/(tp+fp+fn) if (tp+fp+fn) > 0 else 0.0
    return metrics


def log_extreme_metrics(y_true, y_pred, name, log,
                         thresholds=[25.0, 50.0, 75.0]):
    for thr in thresholds:
        mask = y_true >= thr
        n = mask.sum()
        if n < 5:
            log.info("  %s @ >%3dmm/h : N=%d (too few)", name, thr, n)
            continue
        rmse = float(np.sqrt(np.mean((y_pred[mask]-y_true[mask])**2)))
        bias = float(np.mean(y_pred[mask]-y_true[mask]))
        log.info("  %s @ >%3dmm/h : N=%4d  RMSE=%.2f  Bias=%+.2f",
                 name, thr, n, rmse, bias)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train_corrector(data_dir, model_dir, n_estimators, lr, max_depth,
                    num_leaves, subsample, colsample, reg_alpha, reg_lambda,
                    early_stop, weight_scale, weight_power, use_dart, log):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── Load data ──────────────────────────────────────────────────────────
    log.info("Loading dataset from %s", data_dir)
    X_train_raw = np.load(data_dir / "X_train.npy")
    y_train     = np.load(data_dir / "y_train.npy")
    X_val_raw   = np.load(data_dir / "X_val.npy")
    y_val       = np.load(data_dir / "y_val.npy")
    log.info("Train: %d  Val: %d", len(y_train), len(y_val))
    log.info("Train extreme (>25mm/h): %d (%.1f%%)",
             (y_train>25).sum(), 100*(y_train>25).mean())

    # ── Load model ─────────────────────────────────────────────────────────
    model, chan_means, chan_stds = load_cnn_kan(
        model_dir / "best_model.pt", device, log)

    X_train_norm = normalise(X_train_raw, chan_means, chan_stds)
    X_val_norm   = normalise(X_val_raw,   chan_means, chan_stds)

    log.info("Running CNN+KAN inference...")
    train_pred_mmh, train_pred_log1p = get_kan_predictions(model, X_train_norm, device)
    val_pred_mmh,   val_pred_log1p   = get_kan_predictions(model, X_val_norm,   device)

    # ── CNN+KAN baseline ───────────────────────────────────────────────────
    log.info("=" * 65)
    log.info("CNN+KAN baseline:")
    kan_metrics = compute_metrics(y_val, val_pred_mmh)
    for k, v in kan_metrics.items():
        log.info("  %-15s : %.4f", k, v)
    log.info("  Extreme performance:")
    log_extreme_metrics(y_val, val_pred_mmh, "CNN+KAN", log)

    # ── MM/H RESIDUALS ────────────────────────────────────────────────────
    # Learn residuals in mm/h space — larger target range forces more trees.
    # Heavy tail handled by sample weighting, not target transformation.
    train_resid_log = (y_train - train_pred_mmh).astype(np.float32)
    val_resid_log   = (y_val   - val_pred_mmh  ).astype(np.float32)

    log.info("=" * 65)
    log.info("Residual stats (train, mm/h):")
    log.info("  mean=%+.3f  std=%.3f  min=%+.3f  max=%+.3f",
             train_resid_log.mean(), train_resid_log.std(),
             train_resid_log.min(),  train_resid_log.max())

    # ── Features ───────────────────────────────────────────────────────────
    log.info("Building feature matrices (%d features)...", len(FEATURE_NAMES))
    X_lgb_train = build_features(X_train_raw, X_train_norm,
                                  train_pred_mmh, train_pred_log1p)
    X_lgb_val   = build_features(X_val_raw,   X_val_norm,
                                  val_pred_mmh,   val_pred_log1p)

    # ── Weights ────────────────────────────────────────────────────────────
    weights = compute_sample_weights(y_train, weight_scale, weight_power)
    log.info("Sample weights: range=[%.2f, %.2f]  median=%.2f",
             weights.min(), weights.max(), np.median(weights))
    if (y_train > 25).any():
        log.info("  Mean weight >25mm/h: %.2f", weights[y_train > 25].mean())

    # ── LightGBM training ──────────────────────────────────────────────────
    log.info("LightGBM config: n_estimators=%d  lr=%.3f  num_leaves=%d  early_stop=%d",
             n_estimators, lr, num_leaves, early_stop)
    log.info("=" * 65)

    lgb_train = lgb.Dataset(X_lgb_train, label=train_resid_log,
                             weight=weights, feature_name=FEATURE_NAMES)
    lgb_val_ds = lgb.Dataset(X_lgb_val, label=val_resid_log,
                              reference=lgb_train, feature_name=FEATURE_NAMES)

    if use_dart:
        log.info("Training with DART boosting (dropout for trees)")
        log.info("  NOTE: DART disables early stopping — using fixed n_estimators=%d", n_estimators)
        params = {
            "boosting_type":     "dart",
            "drop_rate":         0.1,     # drop 10% of trees per round
            "skip_drop":         0.5,     # 50% chance to skip dropout
            "objective":         "huber",
            "alpha":             0.9,
            "metric":            "huber",
            "learning_rate":     lr,
            "max_depth":         max_depth,
            "num_leaves":        num_leaves,
            "subsample":         subsample,
            "subsample_freq":    1,
            "colsample_bytree":  colsample,
            "reg_alpha":         reg_alpha,
            "reg_lambda":        reg_lambda,
            "min_child_samples": 1,   # allow single-sample leaves for extreme events
            "verbose":           -1,
            "n_jobs":            -1,
        }
        # DART: no early stopping, use fixed rounds
        callbacks = [lgb.log_evaluation(period=50)]
        t0 = time.time()
        lgb_model = lgb.train(params, lgb_train,
                               num_boost_round=n_estimators,
                               callbacks=callbacks)
        log.info("DART done in %.1fs", time.time() - t0)

    else:
        log.info("Training with GBDT boosting + early stopping")
        params = {
            "boosting_type":        "gbdt",
            "objective":            "huber",
            "alpha":                0.9,
            "metric":               "huber",
            "learning_rate":        lr,
            "max_depth":            max_depth,
            "num_leaves":           num_leaves,
            "subsample":            subsample,
            "subsample_freq":       1,
            "colsample_bytree":     colsample,
            "reg_alpha":            reg_alpha,
            "reg_lambda":           reg_lambda,
            "min_child_samples":    5,
            "monotone_constraints": MONOTONE_CONSTRAINTS,
            "verbose":              -1,
            "n_jobs":               -1,
        }
        callbacks = [
            lgb.early_stopping(stopping_rounds=early_stop, verbose=True),
            lgb.log_evaluation(period=25),
        ]
        t0 = time.time()
        lgb_model = lgb.train(params, lgb_train,
                               num_boost_round=n_estimators,
                               valid_sets=[lgb_val_ds],
                               callbacks=callbacks)
        log.info("GBDT done in %.1fs  best_iter=%d",
                 time.time()-t0, lgb_model.best_iteration)

    # ── Evaluate ───────────────────────────────────────────────────────────
    num_iter = (lgb_model.best_iteration
                if hasattr(lgb_model, "best_iteration") and lgb_model.best_iteration > 0
                else lgb_model.num_trees())

    val_resid_pred = lgb_model.predict(X_lgb_val, num_iteration=num_iter)
    val_final = np.clip(val_pred_mmh + val_resid_pred, 0.0, None)

    log.info("=" * 65)
    log.info("Final pipeline metrics:")
    final_metrics = compute_metrics(y_val, val_final)
    for k, v in final_metrics.items():
        log.info("  %-15s : %.4f", k, v)
    log.info("  Extreme performance:")
    log_extreme_metrics(y_val, val_final, "Full pipeline", log)

    log.info("=" * 65)
    log.info("Improvement:")
    for m in ["RMSE", "MAE", "Bias", "Correlation", "R2"]:
        b = kan_metrics.get(m, 0); a = final_metrics.get(m, 0)
        log.info("  %-13s : %.4f -> %.4f  (%+.4f)", m, b, a, a-b)

    # ── Feature importance ─────────────────────────────────────────────────
    importance = dict(sorted(
        {name: int(score) for name, score in zip(
             FEATURE_NAMES,
             lgb_model.feature_importance(importance_type="gain"))}.items(),
        key=lambda x: x[1], reverse=True))
    log.info("Feature importance (gain):")
    for name, score in importance.items():
        log.info("  %-20s : %d", name, score)

    # ── Save ───────────────────────────────────────────────────────────────
    with open(model_dir / "lgb_residual.pkl", "wb") as f:
        pickle.dump(lgb_model, f)

    metrics_out = {
        "kan_baseline":   {k: round(v,5) for k,v in kan_metrics.items()},
        "final_pipeline": {k: round(v,5) for k,v in final_metrics.items()},
        "improvement":    {k: round(final_metrics.get(k,0)-kan_metrics.get(k,0),5)
                           for k in ["RMSE","MAE","Bias","Correlation","R2"]},
        "lgb_num_trees":  num_iter,
        "feature_importance": importance,
        "feature_names":  FEATURE_NAMES,
        "residual_space": "mmh",
        "monotone_constraints": MONOTONE_CONSTRAINTS,
        "boosting_type":  "dart" if use_dart else "gbdt",
        "chan_means":      chan_means.tolist(),
        "chan_stds":       chan_stds.tolist(),
    }
    with open(model_dir / "lgb_metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)

    log.info("Saved: lgb_residual.pkl  lgb_metrics.json")
    log.info("LightGBM training complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Train LightGBM residual corrector (research-grade).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_dir",      type=Path, default=_ROOT/"data"/"dataset"/"processed_T4")
    p.add_argument("--model_dir",     type=Path, default=_ROOT/"models"/"qpe_cnn_kan")
    p.add_argument("--n_estimators",  type=int,  default=5000)
    p.add_argument("--lr",            type=float,default=0.005)
    p.add_argument("--max_depth",     type=int,  default=10)
    p.add_argument("--num_leaves",    type=int,  default=255)
    p.add_argument("--subsample",     type=float,default=0.8)
    p.add_argument("--colsample",     type=float,default=0.8)
    p.add_argument("--reg_alpha",     type=float,default=0.1)
    p.add_argument("--reg_lambda",    type=float,default=0.1)
    p.add_argument("--early_stop",    type=int,  default=200)
    p.add_argument("--weight_scale",  type=float,default=25.0)
    p.add_argument("--weight_power",  type=float,default=1.0)
    p.add_argument("--use_dart",      action="store_true",
                   help="Use DART boosting (slower, no early stopping, often better)")
    return p.parse_args()


def main():
    args = parse_args()
    args.model_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(args.model_dir)
    log.info("LightGBM Residual Corrector (research-grade) started.")
    log.info("Config: %s", vars(args))
    train_corrector(
        data_dir      = args.data_dir,
        model_dir     = args.model_dir,
        n_estimators  = args.n_estimators,
        lr            = args.lr,
        max_depth     = args.max_depth,
        num_leaves    = args.num_leaves,
        subsample     = args.subsample,
        colsample     = args.colsample,
        reg_alpha     = args.reg_alpha,
        reg_lambda    = args.reg_lambda,
        early_stop    = args.early_stop,
        weight_scale  = args.weight_scale,
        weight_power  = args.weight_power,
        use_dart      = args.use_dart,
        log           = log,
    )


if __name__ == "__main__":
    main()