"""
evaluate_all.py
===============
Unified evaluation comparing ALL QPE models on the validation set.

Models evaluated
----------------
    Z-R Baselines:
        1. Z-R Marshall-Palmer        Z = 200 * R^1.6
        2. Z-R Tropical (NWS Miami)   Z = 300 * R^1.35
        3. Z-R WSR-88D Default        Z = 300 * R^1.4

    Deep Learning:
        4. CNN+KAN                    spatial CNN + KAN predictor
        5. CNN+KAN + LightGBM         full corrected pipeline
        6. RQPENetD1                  DenseNet-based QPE
        7. ConvLSTMQPE                ConvLSTM treating channels as sequence

    Any model whose checkpoint is not found is SKIPPED gracefully
    with a warning — you can run evaluate_all.py at any stage of
    training and it will evaluate whatever is available.

Metrics
-------
    Continuous : RMSE, MAE, MRE, R2, Bias, Pearson r
    Categorical: POD, FAR, CSI, HSS, GSS at 1/5/10/25 mm/h

Outputs
-------
    eval/evaluation_report_all.json    full metrics for all models
    eval/evaluation_summary_all.txt    formatted text table
    eval/evaluation_log_all.txt        timestamped log

Directory structure
-------------------
    QPE_CNN_KAN_LIGHTGBM/
        AI_Script/
            cnn_feature_extractor.py
            kan_rainfall_predictor.py
            rqpenetd1.py
            convlstm_qpe.py
        data/dataset/processed_T4/
        models/
            qpe_cnn_kan/
                best_model.pt       <- CNN+KAN weights
                lgb_residual.pkl    <- LightGBM corrector
            rqpenetd1/
                best_model.pt       <- RQPENetD1 weights
            convlstm_qpe/
                best_model.pt       <- ConvLSTM weights
        eval/
            evaluate_all.py         <- THIS FILE

Usage
-----
    python evaluate_all.py

Dependencies
------------
    pip install torch numpy lightgbm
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
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Local imports — import individually so missing files don't kill everything
# ---------------------------------------------------------------------------
try:
    from cnn_feature_extractor import RadarCNN
    from kan_rainfall_predictor import RainfallKAN
    _HAS_CNNKAN = True
except ImportError:
    _HAS_CNNKAN = False

try:
    from rqpenetd1 import RQPENetD1
    _HAS_RQPENET = True
except ImportError:
    _HAS_RQPENET = False

try:
    from convlstm_qpe import ConvLSTMQPE
    _HAS_CONVLSTM = True
except ImportError:
    _HAS_CONVLSTM = False


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(eval_dir: Path) -> logging.Logger:
    log = logging.getLogger("qpe_eval_all")
    log.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    log.addHandler(ch)
    fh = logging.FileHandler(eval_dir / "evaluation_log_all.txt", mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


# ---------------------------------------------------------------------------
# Model wrappers for consistent inference interface
# ---------------------------------------------------------------------------

class CNNKANModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = RadarCNN(in_channels=4, feature_dim=32)
        self.kan = RainfallKAN(input_dim=32, hidden1=64, hidden2=32,
                               grid_size=5, spline_order=3)
    def forward(self, x):
        return self.kan(self.cnn(x))


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

CENTER = 4

def normalise(X: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32).copy()
    for c in range(4):
        X[:, c] = (X[:, c] - means[c]) / (stds[c] + 1e-8)
    return X


# ---------------------------------------------------------------------------
# Z-R prediction
# ---------------------------------------------------------------------------

ZR_RELATIONS = [
    ("Z-R Marshall-Palmer",      200.0, 1.6),
    ("Z-R Tropical (NWS Miami)", 300.0, 1.35),
    ("Z-R WSR-88D Default",      300.0, 1.4),
]

def zr_predict(Z_dbz: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.clip((10.0 ** (Z_dbz / 10.0) / a) ** (1.0 / b), 0.0, None)


# ---------------------------------------------------------------------------
# Generic deep learning inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def dl_predict(model: nn.Module,
               X_norm: np.ndarray,
               device: torch.device,
               batch: int = 512) -> np.ndarray:
    """
    Run any model that accepts (N, 4, 9, 9) and returns (N, 1) log1p(R).
    Returns predictions in mm/h.
    """
    model.eval()
    preds = []
    for s in range(0, len(X_norm), batch):
        x_t = torch.from_numpy(X_norm[s:s+batch]).to(device)
        out = model(x_t).squeeze(1).cpu().numpy()
        preds.append(out)
    pred_log1p = np.concatenate(preds)
    return np.clip(np.expm1(pred_log1p), 0.0, None)


# ---------------------------------------------------------------------------
# LightGBM feature builder (14 features — must match training)
# ---------------------------------------------------------------------------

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
# Metrics
# ---------------------------------------------------------------------------

def continuous_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    res   = y_pred - y_true
    ss_r  = np.sum(res ** 2)
    ss_t  = np.sum((y_true - y_true.mean()) ** 2)
    return {
        "RMSE":        round(float(np.sqrt(np.mean(res**2))),  5),
        "MAE":         round(float(np.mean(np.abs(res))),       5),
        "MRE":         round(float(np.mean(np.abs(res)/(np.abs(y_true)+1e-8))), 5),
        "R2":          round(float(1 - ss_r/(ss_t+1e-8)),       5),
        "Bias":        round(float(np.mean(res)),                5),
        "Correlation": round(float(np.corrcoef(y_true,y_pred)[0,1]), 5),
    }


def categorical_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                         thr: float) -> Dict:
    obs_p  = y_true >= thr;  pred_p = y_pred >= thr
    obs_n  = ~obs_p;         pred_n = ~pred_p
    TP = float(np.sum(obs_p  & pred_p))
    FP = float(np.sum(obs_n  & pred_p))
    FN = float(np.sum(obs_p  & pred_n))
    TN = float(np.sum(obs_n  & pred_n))
    N  = TP + FP + FN + TN
    pod = TP/(TP+FN)        if (TP+FN)     > 0 else 0.0
    far = FP/(TP+FP)        if (TP+FP)     > 0 else 0.0
    csi = TP/(TP+FN+FP)     if (TP+FN+FP)  > 0 else 0.0
    dh  = (TP+FN)*(FN+TN)+(TP+FP)*(FP+TN)
    hss = 2*(TP*TN-FP*FN)/dh if dh        > 0 else 0.0
    Q   = (TP+FN)*(TP+FP)/N  if N         > 0 else 0.0
    dg  = TP+FN+FP-Q
    gss = (TP-Q)/dg          if dg        > 0 else 0.0
    return {
        "POD": round(pod,5), "FAR": round(far,5), "CSI": round(csi,5),
        "HSS": round(hss,5), "GSS": round(gss,5),
        "TP": int(TP), "FP": int(FP), "FN": int(FN), "TN": int(TN),
    }


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray,
                   thresholds: List[float] = [1.0, 5.0, 10.0, 25.0]) -> Dict:
    return {
        "continuous":  continuous_metrics(y_true, y_pred),
        "categorical": {f"{t:.0f}mm/h": categorical_metrics(y_true, y_pred, t)
                        for t in thresholds},
        "n_samples":   int(len(y_true)),
        "pred_mean":   round(float(y_pred.mean()), 3),
        "pred_max":    round(float(y_pred.max()),  3),
    }


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

def print_table(results: Dict, y_true: np.ndarray,
                log: logging.Logger) -> None:
    sep   = "=" * 108
    thresholds = ["1mm/h", "5mm/h", "10mm/h", "25mm/h"]
    names = list(results.keys())

    log.info(sep)
    log.info("CONTINUOUS METRICS  (N=%d  obs_mean=%.2f mm/h  obs_max=%.2f mm/h)",
             len(y_true), y_true.mean(), y_true.max())
    log.info(sep)
    log.info(f"{'Model':<32} {'RMSE':>8} {'MAE':>8} {'MRE':>8} "
             f"{'R2':>8} {'Bias':>9} {'r':>8}")
    log.info("-" * 84)
    for name in names:
        c = results[name]["continuous"]
        log.info(f"{name:<32} {c['RMSE']:>8.3f} {c['MAE']:>8.3f} "
                 f"{c['MRE']:>8.4f} {c['R2']:>8.4f} "
                 f"{c['Bias']:>+9.3f} {c['Correlation']:>8.4f}")

    for thr in thresholds:
        log.info("")
        log.info(sep)
        log.info("CATEGORICAL @ %s", thr)
        log.info(sep)
        log.info(f"{'Model':<32} {'POD':>8} {'FAR':>8} {'CSI':>8} "
                 f"{'HSS':>8} {'GSS':>8}   {'TP':>6} {'FP':>6} {'FN':>6}")
        log.info("-" * 92)
        for name in names:
            cat = results[name]["categorical"][thr]
            log.info(f"{name:<32} {cat['POD']:>8.4f} {cat['FAR']:>8.4f} "
                     f"{cat['CSI']:>8.4f} {cat['HSS']:>8.4f} {cat['GSS']:>8.4f} "
                     f"  {cat['TP']:>6d} {cat['FP']:>6d} {cat['FN']:>6d}")
    log.info(sep)


def best_per_metric(results: Dict, log: logging.Logger) -> None:
    log.info("BEST MODEL PER METRIC:")
    higher_better = {"R2", "Correlation"}
    for metric in ["RMSE", "MAE", "MRE", "R2", "Bias", "Correlation"]:
        vals = {m: results[m]["continuous"][metric] for m in results}
        if metric in higher_better:
            best = max(vals, key=vals.get)
        elif metric == "Bias":
            best = min(vals, key=lambda m: abs(vals[m]))
        else:
            best = min(vals, key=vals.get)
        log.info("  %-15s : %-32s (%.4f)", metric, best, vals[best])


# ---------------------------------------------------------------------------
# Write summary
# ---------------------------------------------------------------------------

def write_summary(results: Dict, y_true: np.ndarray, path: Path) -> None:
    lines = ["QPE MODEL EVALUATION SUMMARY — ALL MODELS", "=" * 108,
             f"N={len(y_true)}  mean={y_true.mean():.2f}  max={y_true.max():.2f} mm/h",
             f"Models evaluated: {len(results)}", ""]
    lines += ["CONTINUOUS METRICS", "-" * 84,
              f"{'Model':<32} {'RMSE':>8} {'MAE':>8} {'MRE':>8} "
              f"{'R2':>8} {'Bias':>9} {'r':>8}", "-" * 84]
    for name, res in results.items():
        c = res["continuous"]
        lines.append(f"{name:<32} {c['RMSE']:>8.3f} {c['MAE']:>8.3f} "
                     f"{c['MRE']:>8.4f} {c['R2']:>8.4f} "
                     f"{c['Bias']:>+9.3f} {c['Correlation']:>8.4f}")
    for thr in ["1mm/h","5mm/h","10mm/h","25mm/h"]:
        lines += ["", f"CATEGORICAL @ {thr}", "-" * 92,
                  f"{'Model':<32} {'POD':>8} {'FAR':>8} {'CSI':>8} "
                  f"{'HSS':>8} {'GSS':>8}   {'TP':>6} {'FP':>6} {'FN':>6}",
                  "-" * 92]
        for name, res in results.items():
            cat = res["categorical"][thr]
            lines.append(f"{name:<32} {cat['POD']:>8.4f} {cat['FAR']:>8.4f} "
                         f"{cat['CSI']:>8.4f} {cat['HSS']:>8.4f} {cat['GSS']:>8.4f} "
                         f"  {cat['TP']:>6d} {cat['FP']:>6d} {cat['FN']:>6d}")
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def evaluate(data_dir: Path, models_dir: Path,
             eval_dir: Path, log: logging.Logger) -> None:

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Device: %s", device)

    # ── Load validation data ───────────────────────────────────────────────
    log.info("Loading validation set from %s", data_dir)
    X_val_raw = np.load(data_dir / "X_val.npy")
    y_val     = np.load(data_dir / "y_val.npy")
    log.info("Val: N=%d  y=[%.2f, %.2f] mm/h  mean=%.2f",
             len(y_val), y_val.min(), y_val.max(), y_val.mean())

    # Load channel stats from CNN+KAN checkpoint (all models share same stats)
    ckpt_path = models_dir / "qpe_cnn_kan" / "best_model.pt"
    if not ckpt_path.exists():
        # Fall back to dataset_stats.json
        with open(data_dir / "dataset_stats.json") as f:
            stats = json.load(f)
        channel_names = ["Z_low", "ZDR_low", "Z_high", "ZDR_high"]
        chan_means = np.array([stats[n]["mean"] for n in channel_names], np.float32)
        chan_stds  = np.array([stats[n]["std"]  for n in channel_names], np.float32)
        log.info("Channel stats loaded from dataset_stats.json")
    else:
        ckpt_cnn   = torch.load(ckpt_path, map_location="cpu")
        chan_means  = np.array(ckpt_cnn["chan_means"], dtype=np.float32)
        chan_stds   = np.array(ckpt_cnn["chan_stds"],  dtype=np.float32)
        log.info("Channel stats loaded from CNN+KAN checkpoint")

    X_val_norm    = normalise(X_val_raw, chan_means, chan_stds)
    Z_low_raw_val = X_val_raw[:, 0, CENTER, CENTER]

    results: Dict = {}

    # ── Z-R baselines ──────────────────────────────────────────────────────
    log.info("")
    log.info("=" * 50)
    log.info("Evaluating Z-R baselines...")
    for name, a, b in ZR_RELATIONS:
        pred = zr_predict(Z_low_raw_val, a, b)
        results[name] = evaluate_model(y_val, pred)
        log.info("  %-32s  RMSE=%.3f  r=%.4f  Bias=%+.3f",
                 name, results[name]["continuous"]["RMSE"],
                 results[name]["continuous"]["Correlation"],
                 results[name]["continuous"]["Bias"])

    # ── CNN+KAN ────────────────────────────────────────────────────────────
    log.info("")
    log.info("Evaluating CNN+KAN...")
    if not _HAS_CNNKAN:
        log.warning("  SKIPPED — cnn_feature_extractor.py or kan_rainfall_predictor.py not found")
    elif not ckpt_path.exists():
        log.warning("  SKIPPED — %s not found", ckpt_path)
    else:
        model_ck = CNNKANModel().to(device)
        model_ck.load_state_dict(ckpt_cnn["model_state"])
        kan_pred_mmh  = dl_predict(model_ck, X_val_norm, device)
        kan_pred_log1p= np.log1p(kan_pred_mmh)
        results["CNN+KAN"] = evaluate_model(y_val, kan_pred_mmh)
        log.info("  %-32s  RMSE=%.3f  r=%.4f  Bias=%+.3f",
                 "CNN+KAN", results["CNN+KAN"]["continuous"]["RMSE"],
                 results["CNN+KAN"]["continuous"]["Correlation"],
                 results["CNN+KAN"]["continuous"]["Bias"])

        # ── CNN+KAN + LightGBM ─────────────────────────────────────────────
        log.info("")
        log.info("Evaluating CNN+KAN + LightGBM...")
        lgb_path = models_dir / "qpe_cnn_kan" / "lgb_residual.pkl"
        if not lgb_path.exists():
            log.warning("  SKIPPED — lgb_residual.pkl not found")
        else:
            with open(lgb_path, "rb") as f:
                lgb_model = pickle.load(f)
            X_lgb = build_lgb_features(X_val_raw, X_val_norm,
                                        kan_pred_mmh, kan_pred_log1p)
            res_pred = lgb_model.predict(X_lgb,
                           num_iteration=lgb_model.best_iteration)
            lgb_pred = np.clip(kan_pred_mmh + res_pred, 0.0, None)
            results["CNN+KAN+LightGBM"] = evaluate_model(y_val, lgb_pred)
            log.info("  %-32s  RMSE=%.3f  r=%.4f  Bias=%+.3f",
                     "CNN+KAN+LightGBM",
                     results["CNN+KAN+LightGBM"]["continuous"]["RMSE"],
                     results["CNN+KAN+LightGBM"]["continuous"]["Correlation"],
                     results["CNN+KAN+LightGBM"]["continuous"]["Bias"])

    # ── RQPENetD1 ──────────────────────────────────────────────────────────
    log.info("")
    log.info("Evaluating RQPENetD1...")
    rqpe_ckpt = models_dir / "rqpenetd1" / "best_model.pt"
    if not _HAS_RQPENET:
        log.warning("  SKIPPED — rqpenetd1.py not found in AI_Script/")
    elif not rqpe_ckpt.exists():
        log.warning("  SKIPPED — %s not found (run train_rqpenetd1.py first)", rqpe_ckpt)
    else:
        ckpt_rq = torch.load(rqpe_ckpt, map_location="cpu")
        cfg     = ckpt_rq.get("model_config", {})
        model_rq = RQPENetD1(
            growth_rate   = cfg.get("growth_rate",   12),
            block_config  = tuple(cfg.get("block_config", [6,12,12,8])),
            stem_channels = cfg.get("stem_channels", 32),
        ).to(device)
        model_rq.load_state_dict(ckpt_rq["model_state"])
        # Use per-model channel stats if saved, else use shared stats
        rq_means = np.array(ckpt_rq.get("chan_means", chan_means.tolist()), np.float32)
        rq_stds  = np.array(ckpt_rq.get("chan_stds",  chan_stds.tolist()),  np.float32)
        X_rq_norm = normalise(X_val_raw, rq_means, rq_stds)
        rq_pred   = dl_predict(model_rq, X_rq_norm, device)
        results["RQPENetD1"] = evaluate_model(y_val, rq_pred)
        log.info("  %-32s  RMSE=%.3f  r=%.4f  Bias=%+.3f",
                 "RQPENetD1",
                 results["RQPENetD1"]["continuous"]["RMSE"],
                 results["RQPENetD1"]["continuous"]["Correlation"],
                 results["RQPENetD1"]["continuous"]["Bias"])

    # ── ConvLSTMQPE ────────────────────────────────────────────────────────
    log.info("")
    log.info("Evaluating ConvLSTMQPE...")
    clstm_ckpt = models_dir / "convlstm_qpe" / "best_model.pt"
    if not _HAS_CONVLSTM:
        log.warning("  SKIPPED — convlstm_qpe.py not found in AI_Script/")
    elif not clstm_ckpt.exists():
        log.warning("  SKIPPED — %s not found (run train_convlstm.py first)", clstm_ckpt)
    else:
        ckpt_cl = torch.load(clstm_ckpt, map_location="cpu")
        cfg_cl  = ckpt_cl.get("model_config", {})
        model_cl = ConvLSTMQPE(
            in_channels = cfg_cl.get("in_channels", 1),
            hidden_dim  = cfg_cl.get("hidden_dim",  64),
            num_layers  = cfg_cl.get("num_layers",  2),
            kernel_size = cfg_cl.get("kernel_size", 3),
        ).to(device)
        model_cl.load_state_dict(ckpt_cl["model_state"])
        cl_means  = np.array(ckpt_cl.get("chan_means", chan_means.tolist()), np.float32)
        cl_stds   = np.array(ckpt_cl.get("chan_stds",  chan_stds.tolist()),  np.float32)
        X_cl_norm = normalise(X_val_raw, cl_means, cl_stds)
        cl_pred   = dl_predict(model_cl, X_cl_norm, device)
        results["ConvLSTMQPE"] = evaluate_model(y_val, cl_pred)
        log.info("  %-32s  RMSE=%.3f  r=%.4f  Bias=%+.3f",
                 "ConvLSTMQPE",
                 results["ConvLSTMQPE"]["continuous"]["RMSE"],
                 results["ConvLSTMQPE"]["continuous"]["Correlation"],
                 results["ConvLSTMQPE"]["continuous"]["Bias"])

    # ── Full comparison table ──────────────────────────────────────────────
    log.info("")
    print_table(results, y_val, log)

    # ── Best per metric ────────────────────────────────────────────────────
    log.info("")
    best_per_metric(results, log)

    # ── Save outputs ───────────────────────────────────────────────────────
    report = {
        "dataset": {
            "n_val":      int(len(y_val)),
            "y_min":      round(float(y_val.min()), 3),
            "y_max":      round(float(y_val.max()), 3),
            "y_mean":     round(float(y_val.mean()), 3),
            "thresholds": [1.0, 5.0, 10.0, 25.0],
        },
        "models_evaluated": list(results.keys()),
        "models": results,
    }
    report_path = eval_dir / "evaluation_report_all.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    log.info("Report saved : %s", report_path)

    summary_path = eval_dir / "evaluation_summary_all.txt"
    write_summary(results, y_val, summary_path)
    log.info("Summary saved: %s", summary_path)

    log.info("")
    log.info("Models evaluated: %d / 7", len(results))
    log.info("Skipped: %d (checkpoints not found or modules missing)",
             7 - len(results))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    _root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(
        description="Evaluate ALL QPE models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_dir",   type=Path,
                   default=_root / "data" / "dataset" / "processed_T4")
    p.add_argument("--models_dir", type=Path,
                   default=_root / "models")
    p.add_argument("--eval_dir",   type=Path,
                   default=_root / "eval")
    return p.parse_args()


def main():
    args = parse_args()
    args.eval_dir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(args.eval_dir)
    log.info("QPE Full Evaluation started.")
    log.info("Config: %s", vars(args))
    evaluate(data_dir   = args.data_dir,
             models_dir = args.models_dir,
             eval_dir   = args.eval_dir,
             log        = log)


if __name__ == "__main__":
    main()