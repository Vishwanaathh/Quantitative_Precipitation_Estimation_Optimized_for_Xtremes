"""
evaluate.py
===========
Comprehensive evaluation comparing traditional Z-R baselines against
the CNN+KAN and CNN+KAN+LightGBM pipeline on the QPE validation set.

Models evaluated
----------------
    1. Z-R Marshall-Palmer    Z = 200 * R^1.6   (global standard)
    2. Z-R Rosenfeld Tropical Z = 250 * R^1.2   (South Florida / tropical)
    3. Z-R WSR-88D Default    Z = 300 * R^1.4   (NWS operational)
    4. CNN+KAN                our deep learning model
    5. CNN+KAN + LightGBM     full corrected pipeline

Metrics
-------
Continuous:
    RMSE   Root Mean Square Error
    MAE    Mean Absolute Error
    MRE    Mean Relative Error = mean(|R_pred - R_obs| / R_obs)
    R2     Coefficient of Determination
    Bias   Mean(R_pred - R_obs)

Categorical (at thresholds 1, 5, 10, 25 mm/h):
    POD    Probability of Detection  = TP / (TP + FN)
    FAR    False Alarm Ratio         = FP / (TP + FP)
    CSI    Critical Success Index    = TP / (TP + FN + FP)
    HSS    Heidke Skill Score
    GSS    Gilbert Skill Score (Equitable Threat Score)

Directory structure
-------------------
    QPE_CNN_KAN_LIGHTGBM/
        AI_Script/
            cnn_feature_extractor.py
            kan_rainfall_predictor.py
        data/dataset/processed_T4/
        models/qpe_cnn_kan/
            best_model.pt
            lgb_residual.pkl
        eval/
            evaluate.py             <- THIS FILE
            evaluation_report.json  <- output
            evaluation_summary.txt  <- output

Usage
-----
    python evaluate.py
"""

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
import sys
from pathlib import Path

_ROOT          = Path(__file__).resolve().parent.parent
_AI_SCRIPT_DIR = _ROOT / "AI_Script"
if str(_AI_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_SCRIPT_DIR))

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import argparse
import json
import logging
import pickle
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
try:
    from cnn_feature_extractor import RadarCNN
    from kan_rainfall_predictor import RainfallKAN
except ImportError as e:
    sys.exit(f"[FATAL] Cannot import from {_AI_SCRIPT_DIR}\n{e}")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(eval_dir: Path) -> logging.Logger:
    log = logging.getLogger("qpe_eval")
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    log.addHandler(ch)
    fh = logging.FileHandler(eval_dir / "evaluation_log.txt", mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


# ---------------------------------------------------------------------------
# QPEModel (same structure as training)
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
# Z-R relationships
# ---------------------------------------------------------------------------

# (name, a, b) where Z = a * R^b  =>  R = (Z_linear / a)^(1/b)
ZR_RELATIONS = [
    ("Z-R Marshall-Palmer",     200.0, 1.6),
    ("Z-R Tropical (NWS Miami)", 300.0, 1.35),
    ("Z-R WSR-88D Default",     300.0, 1.4),
]


def zr_predict(Z_dbz: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Convert reflectivity in dBZ to rain rate using Z = a * R^b.

    Parameters
    ----------
    Z_dbz : (N,)  reflectivity at gauge location in dBZ
    a, b  : Z-R relationship coefficients

    Returns
    -------
    (N,)  rain rate in mm/h, clipped to [0, inf)
    """
    Z_linear = 10.0 ** (Z_dbz / 10.0)          # dBZ -> mm^6/m^3
    R        = (Z_linear / a) ** (1.0 / b)      # R = (Z/a)^(1/b)
    return np.clip(R, 0.0, None)


# ---------------------------------------------------------------------------
# Continuous metrics
# ---------------------------------------------------------------------------

def continuous_metrics(y_true: np.ndarray,
                        y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute continuous evaluation metrics.

    Parameters
    ----------
    y_true : (N,)  observed rain rates mm/h
    y_pred : (N,)  predicted rain rates mm/h

    Returns
    -------
    dict with RMSE, MAE, MRE, R2, Bias
    """
    residuals = y_pred - y_true
    n         = len(y_true)

    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae  = float(np.mean(np.abs(residuals)))
    bias = float(np.mean(residuals))

    # MRE: Mean Relative Error — relative to observed
    mre = float(np.mean(np.abs(residuals) / (np.abs(y_true) + 1e-8)))

    # R2: Coefficient of Determination
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2     = float(1.0 - ss_res / (ss_tot + 1e-8))

    # Pearson correlation
    corr = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {
        "RMSE":        round(rmse, 5),
        "MAE":         round(mae,  5),
        "MRE":         round(mre,  5),
        "R2":          round(r2,   5),
        "Bias":        round(bias, 5),
        "Correlation": round(corr, 5),
    }


# ---------------------------------------------------------------------------
# Categorical metrics
# ---------------------------------------------------------------------------

def categorical_metrics(y_true:    np.ndarray,
                         y_pred:    np.ndarray,
                         threshold: float) -> Dict[str, float]:
    """
    Compute categorical skill scores at a given rain rate threshold.

    Parameters
    ----------
    y_true    : (N,)  observed rain rates mm/h
    y_pred    : (N,)  predicted rain rates mm/h
    threshold : float rain/no-rain threshold in mm/h

    Returns
    -------
    dict with POD, FAR, CSI, HSS, GSS and contingency table counts
    """
    obs_pos  = y_true >= threshold
    pred_pos = y_pred >= threshold
    obs_neg  = ~obs_pos
    pred_neg = ~pred_pos

    TP = float(np.sum( obs_pos &  pred_pos))
    FP = float(np.sum( obs_neg &  pred_pos))
    FN = float(np.sum( obs_pos &  pred_neg))
    TN = float(np.sum( obs_neg &  pred_neg))
    N  = TP + FP + FN + TN

    # POD — Probability of Detection (Hit Rate)
    pod = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # FAR — False Alarm Ratio
    far = FP / (TP + FP) if (TP + FP) > 0 else 0.0

    # CSI — Critical Success Index (Threat Score)
    csi = TP / (TP + FN + FP) if (TP + FN + FP) > 0 else 0.0

    # HSS — Heidke Skill Score
    denom_hss = ((TP + FN) * (FN + TN) + (TP + FP) * (FP + TN))
    hss = (2.0 * (TP * TN - FP * FN)) / denom_hss if denom_hss > 0 else 0.0

    # GSS — Gilbert Skill Score (Equitable Threat Score)
    # Q = expected TP by chance
    Q   = (TP + FN) * (TP + FP) / N if N > 0 else 0.0
    denom_gss = TP + FN + FP - Q
    gss = (TP - Q) / denom_gss if denom_gss > 0 else 0.0

    return {
        "POD": round(pod, 5),
        "FAR": round(far, 5),
        "CSI": round(csi, 5),
        "HSS": round(hss, 5),
        "GSS": round(gss, 5),
        "TP":  int(TP),
        "FP":  int(FP),
        "FN":  int(FN),
        "TN":  int(TN),
    }


# ---------------------------------------------------------------------------
# Full metrics for one model
# ---------------------------------------------------------------------------

def evaluate_model(y_true:      np.ndarray,
                   y_pred:      np.ndarray,
                   thresholds:  List[float] = [1.0, 5.0, 10.0, 25.0]
                   ) -> Dict:
    """Compute all metrics for one model."""
    result = {
        "continuous":   continuous_metrics(y_true, y_pred),
        "categorical":  {},
        "n_samples":    int(len(y_true)),
        "pred_range":   [round(float(y_pred.min()), 3),
                         round(float(y_pred.max()), 3)],
        "pred_mean":    round(float(y_pred.mean()), 3),
    }
    for thr in thresholds:
        result["categorical"][f"{thr:.0f}mm/h"] = categorical_metrics(
            y_true, y_pred, thr
        )
    return result


# ---------------------------------------------------------------------------
# Load CNN+KAN and predict
# ---------------------------------------------------------------------------

def normalise(X: np.ndarray,
              means: np.ndarray,
              stds:  np.ndarray) -> np.ndarray:
    X = X.astype(np.float32).copy()
    for c in range(4):
        X[:, c, :, :] = (X[:, c, :, :] - means[c]) / (stds[c] + 1e-8)
    return X


@torch.no_grad()
def cnn_kan_predict(model:   QPEModel,
                    X_norm:  np.ndarray,
                    device:  torch.device,
                    batch:   int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (pred_mmh, pred_log1p)."""
    log1p_list = []
    for start in range(0, len(X_norm), batch):
        x_t = torch.from_numpy(X_norm[start:start+batch]).to(device)
        out = model(x_t).squeeze(1).cpu().numpy()
        log1p_list.append(out)
    pred_log1p = np.concatenate(log1p_list)
    pred_mmh   = np.clip(np.expm1(pred_log1p), 0.0, None)
    return pred_mmh, pred_log1p


# ---------------------------------------------------------------------------
# Build LightGBM features
# ---------------------------------------------------------------------------

CENTER = 4
FEATURE_NAMES = [
    "Z_low_norm", "ZDR_low_norm", "Z_high_norm", "ZDR_high_norm",
    "kan_pred_mmh", "kan_pred_log1p", "Z_diff", "ZDR_diff",
    "Z_low_raw", "ZDR_low_raw",
    "Z_low_std", "Z_low_max", "Z_conv_frac",
    "kan_pred_sq",
]


def build_lgb_features(X_raw, X_norm, pred_mmh, pred_log1p):
    """17 features — must match train_lightgbm_corrector.py exactly."""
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
    kan_pred_sq     = (pred_mmh ** 2).astype(np.float32)
    pred_log1p_pos  = np.log1p(np.clip(pred_mmh, 0, None)).astype(np.float32)
    Z_x_kan         = (Z_l    * pred_log1p_pos).astype(np.float32)
    Zdiff_x_kan     = (Z_diff * pred_log1p_pos).astype(np.float32)
    Zhigh_x_kan     = (Z_h    * pred_log1p_pos).astype(np.float32)
    return np.column_stack([
        X_norm[:, 0, CENTER, CENTER], X_norm[:, 1, CENTER, CENTER],
        X_norm[:, 2, CENTER, CENTER], X_norm[:, 3, CENTER, CENTER],
        pred_mmh, pred_log1p, kan_pred_sq,
        Z_diff, ZDR_diff, Z_l, ZDR_l,
        Z_low_std, Z_low_max, Z_conv_frac,
        Z_x_kan, Zdiff_x_kan, Zhigh_x_kan,
    ]).astype(np.float32)


# ---------------------------------------------------------------------------
# Pretty print table
# ---------------------------------------------------------------------------

def print_table(results: Dict, y_true: np.ndarray, log: logging.Logger) -> None:
    """Print a formatted comparison table to terminal and log."""
    models = list(results.keys())
    thresholds = ["1mm/h", "5mm/h", "10mm/h", "25mm/h"]

    sep = "=" * 100

    # ── Continuous metrics ────────────────────────────────────────────────
    log.info(sep)
    log.info("CONTINUOUS METRICS  (val set, N=%d, obs mean=%.2f mm/h)",
             len(y_true), y_true.mean())
    log.info(sep)

    header = f"{'Model':<30} {'RMSE':>8} {'MAE':>8} {'MRE':>8} {'R2':>8} {'Bias':>9} {'r':>8}"
    log.info(header)
    log.info("-" * 82)

    for name in models:
        c = results[name]["continuous"]
        log.info(
            f"{name:<30} {c['RMSE']:>8.3f} {c['MAE']:>8.3f} "
            f"{c['MRE']:>8.4f} {c['R2']:>8.4f} "
            f"{c['Bias']:>+9.3f} {c['Correlation']:>8.4f}"
        )

    # ── Categorical metrics per threshold ────────────────────────────────
    for thr in thresholds:
        log.info("")
        log.info(sep)
        log.info("CATEGORICAL METRICS @ %s", thr)
        log.info(sep)
        header2 = f"{'Model':<30} {'POD':>8} {'FAR':>8} {'CSI':>8} {'HSS':>8} {'GSS':>8}   {'TP':>6} {'FP':>6} {'FN':>6}"
        log.info(header2)
        log.info("-" * 90)
        for name in models:
            cat = results[name]["categorical"][thr]
            log.info(
                f"{name:<30} {cat['POD']:>8.4f} {cat['FAR']:>8.4f} "
                f"{cat['CSI']:>8.4f} {cat['HSS']:>8.4f} {cat['GSS']:>8.4f} "
                f"  {cat['TP']:>6d} {cat['FP']:>6d} {cat['FN']:>6d}"
            )

    log.info(sep)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(data_dir:  Path,
             model_dir: Path,
             eval_dir:  Path,
             log:       logging.Logger) -> None:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── Load val dataset ───────────────────────────────────────────────────
    log.info("Loading validation set from %s", data_dir)
    X_val_raw = np.load(data_dir / "X_val.npy")
    y_val     = np.load(data_dir / "y_val.npy")

    log.info("Val samples : %d", len(y_val))
    log.info("y_val range : %.2f -- %.2f mm/h  (mean=%.2f)",
             y_val.min(), y_val.max(), y_val.mean())

    # Load channel stats from best_model.pt
    checkpoint = torch.load(model_dir / "best_model.pt", map_location="cpu")
    chan_means  = np.array(checkpoint["chan_means"], dtype=np.float32)
    chan_stds   = np.array(checkpoint["chan_stds"],  dtype=np.float32)

    X_val_norm = normalise(X_val_raw, chan_means, chan_stds)

    # Center pixel raw Z for Z-R baselines
    Z_low_raw_val = X_val_raw[:, 0, CENTER, CENTER]   # dBZ

    results = {}

    # ── Z-R baselines ──────────────────────────────────────────────────────
    log.info("")
    log.info("Evaluating Z-R baselines...")
    for name, a, b in ZR_RELATIONS:
        pred = zr_predict(Z_low_raw_val, a, b)
        results[name] = evaluate_model(y_val, pred)
        log.info("  %-30s  RMSE=%.3f  r=%.4f",
                 name,
                 results[name]["continuous"]["RMSE"],
                 results[name]["continuous"]["Correlation"])

    # ── CNN+KAN ────────────────────────────────────────────────────────────
    log.info("")
    log.info("Evaluating CNN+KAN...")
    model = QPEModel().to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    kan_pred_mmh, kan_pred_log1p = cnn_kan_predict(model, X_val_norm, device)
    results["CNN+KAN"] = evaluate_model(y_val, kan_pred_mmh)
    log.info("  %-30s  RMSE=%.3f  r=%.4f",
             "CNN+KAN",
             results["CNN+KAN"]["continuous"]["RMSE"],
             results["CNN+KAN"]["continuous"]["Correlation"])

    # ── CNN+KAN + LightGBM ─────────────────────────────────────────────────
    log.info("")
    log.info("Evaluating CNN+KAN + LightGBM...")
    lgb_path = model_dir / "lgb_residual.pkl"
    with open(lgb_path, "rb") as f:
        lgb_model = pickle.load(f)

    X_lgb_val = build_lgb_features(
        X_val_raw, X_val_norm, kan_pred_mmh, kan_pred_log1p
    )
    # Log1p residual: convert back to mm/h
    residual_pred = lgb_model.predict(X_lgb_val,
                        num_iteration=lgb_model.best_iteration)
    final_pred    = np.clip(kan_pred_mmh + residual_pred, 0.0, None)
    results["CNN+KAN+LightGBM"] = evaluate_model(y_val, final_pred)
    log.info("  %-30s  RMSE=%.3f  r=%.4f",
             "CNN+KAN+LightGBM",
             results["CNN+KAN+LightGBM"]["continuous"]["RMSE"],
             results["CNN+KAN+LightGBM"]["continuous"]["Correlation"])

    # ── Print full comparison table ────────────────────────────────────────
    log.info("")
    print_table(results, y_val, log)

    # ── Best model summary ─────────────────────────────────────────────────
    log.info("")
    log.info("BEST MODEL PER METRIC:")
    cont_metrics = ["RMSE", "MAE", "MRE", "R2", "Bias", "Correlation"]
    higher_better = {"R2", "Correlation"}
    for metric in cont_metrics:
        vals = {m: results[m]["continuous"][metric] for m in results}
        if metric in higher_better:
            best = max(vals, key=vals.get)
        else:
            # For Bias, closest to 0 is best
            if metric == "Bias":
                best = min(vals, key=lambda m: abs(vals[m]))
            else:
                best = min(vals, key=vals.get)
        log.info("  %-15s : %s  (%.4f)", metric, best, vals[best])

    # ── Save JSON report ───────────────────────────────────────────────────
    report = {
        "dataset": {
            "n_val":        int(len(y_val)),
            "y_min":        round(float(y_val.min()), 3),
            "y_max":        round(float(y_val.max()), 3),
            "y_mean":       round(float(y_val.mean()), 3),
            "thresholds":   [1.0, 5.0, 10.0, 25.0],
        },
        "models": results,
    }

    report_path = eval_dir / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info("Full report saved: %s", report_path)

    # ── Save human-readable summary ────────────────────────────────────────
    summary_path = eval_dir / "evaluation_summary.txt"
    _write_summary(results, y_val, summary_path)
    log.info("Summary saved   : %s", summary_path)


# ---------------------------------------------------------------------------
# Write plain-text summary
# ---------------------------------------------------------------------------

def _write_summary(results: Dict,
                   y_true:  np.ndarray,
                   path:    Path) -> None:
    lines = []
    lines.append("QPE MODEL EVALUATION SUMMARY")
    lines.append("=" * 100)
    lines.append(f"Validation set: N={len(y_true)}  "
                 f"y_mean={y_true.mean():.2f} mm/h  "
                 f"y_max={y_true.max():.2f} mm/h")
    lines.append("")

    # Continuous
    lines.append("CONTINUOUS METRICS")
    lines.append("-" * 82)
    lines.append(f"{'Model':<30} {'RMSE':>8} {'MAE':>8} {'MRE':>8} "
                 f"{'R2':>8} {'Bias':>9} {'r':>8}")
    lines.append("-" * 82)
    for name, res in results.items():
        c = res["continuous"]
        lines.append(
            f"{name:<30} {c['RMSE']:>8.3f} {c['MAE']:>8.3f} "
            f"{c['MRE']:>8.4f} {c['R2']:>8.4f} "
            f"{c['Bias']:>+9.3f} {c['Correlation']:>8.4f}"
        )

    for thr in ["1mm/h", "5mm/h", "10mm/h", "25mm/h"]:
        lines.append("")
        lines.append(f"CATEGORICAL @ {thr}")
        lines.append("-" * 90)
        lines.append(
            f"{'Model':<30} {'POD':>8} {'FAR':>8} {'CSI':>8} "
            f"{'HSS':>8} {'GSS':>8}   {'TP':>6} {'FP':>6} {'FN':>6}"
        )
        lines.append("-" * 90)
        for name, res in results.items():
            cat = res["categorical"][thr]
            lines.append(
                f"{name:<30} {cat['POD']:>8.4f} {cat['FAR']:>8.4f} "
                f"{cat['CSI']:>8.4f} {cat['HSS']:>8.4f} {cat['GSS']:>8.4f} "
                f"  {cat['TP']:>6d} {cat['FP']:>6d} {cat['FN']:>6d}"
            )

    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate QPE models vs Z-R baselines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_dir",  type=Path,
                   default=_ROOT / "data" / "dataset" / "processed_T4")
    p.add_argument("--model_dir", type=Path,
                   default=_ROOT / "models" / "qpe_cnn_kan")
    p.add_argument("--eval_dir",  type=Path,
                   default=_ROOT / "eval")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(args.eval_dir)
    log.info("QPE Evaluation started.")
    log.info("Config: %s", vars(args))
    evaluate(
        data_dir  = args.data_dir,
        model_dir = args.model_dir,
        eval_dir  = args.eval_dir,
        log       = log,
    )


if __name__ == "__main__":
    main()