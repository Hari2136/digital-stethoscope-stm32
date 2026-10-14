#!/usr/bin/env python3
"""
Stage 1 (lung): predict the per-band threshold multiplier for D3, D2, D1 (A3 untouched).

For every noisy file and band the model predicts log10(m); lambda = m * sigma_MAD.
Models are scored by the REAL time-domain MSE (vs the clean lung) of the signal
rebuilt with the predicted lambdas, computed on the fly from the saved noisy WAVs.

Compared against:  band-pass only | constant multiplier | BayesShrink | oracle

Needs build_lung_dataset.py in the same folder (imports its settings/helpers so
the two can never drift apart).

Evaluation is out-of-fold: 5-fold GroupKFold on parent_id, fixed hyperparameters
(no tuning on these folds). If you start tuning, hold out a patient test set first.

Requirements: pip install numpy scipy pandas soundfile pywavelets scikit-learn joblib
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pywt
import soundfile as sf
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_lung_dataset import (
    BANDPASS_TARGET, FS, MULT_MAX, MULT_MIN, SUBBAND_NAMES, TARGET_LUNG_RMS,
    THRESH_MODE, bandpass, decompose, load_resampled, mad_sigma, reconstruct,
    rms, time_mse,
)

BASE_FEATURES = ["norm_energy", "log_noise_variance", "log_kurtosis", "zcr"]
LOG_M_FLOOR = 0.01          # best_multiplier == 0 rows are clipped here before log10
SANITY_TOL = 1e-3           # max relative MSE mismatch allowed in the sanity check


# ----------------------------------------------------------------------------
# Features / targets
# ----------------------------------------------------------------------------
def build_features(params, fm):
    """Return (X_base, X_full, log_bayes_mult table, log10 best-multiplier targets, best multipliers)."""
    audio_ids = fm.audio_id.values
    p = params.copy()
    sigma = np.sqrt(p["noise_variance"])
    p["log_bayes_mult"] = np.log10(p["bayes_lambda"].clip(lower=1e-12)) - np.log10(sigma + 1e-20)
    p["log_best_mult"] = np.log10(p["best_multiplier"].clip(lower=LOG_M_FLOOR))

    w = p.pivot(index="audio_id", columns="subband",
                values=BASE_FEATURES + ["log_bayes_mult", "log_best_mult"])
    w.columns = [f"{band}_{val}" for val, band in w.columns]
    w = w.reindex(audio_ids)

    X_base = w[[f"{b}_{v}" for b in SUBBAND_NAMES for v in BASE_FEATURES]].copy()
    X_full = X_base.copy()
    for a, b in [("D3", "D2"), ("D2", "D1"), ("D3", "D1")]:
        X_full[f"dNV_{a}_{b}"] = w[f"{a}_log_noise_variance"] - w[f"{b}_log_noise_variance"]
    X_full["logE_D3_D2"] = np.log10(w["D3_norm_energy"] / w["D2_norm_energy"])
    # A3 (0-125 Hz) energy share is computed from the NOISY signal, so it is available at inference
    # and acts as a heart-level proxy. (a3_best_multiplier is an oracle value: never used as a feature.)
    X_full["logE_A3"] = np.log10(fm["a3_norm_energy"].values + 1e-12)
    X_full["logE_A3_D3"] = X_full["logE_A3"].values - np.log10(w["D3_norm_energy"].values)
    for b in SUBBAND_NAMES:
        X_full[f"{b}_log_bayes_mult"] = w[f"{b}_log_bayes_mult"]

    log_bayes = {b: w[f"{b}_log_bayes_mult"].values for b in SUBBAND_NAMES}
    Y = {b: w[f"{b}_log_best_mult"].values for b in SUBBAND_NAMES}
    best_mult = {b: p[p.subband == b].set_index("audio_id")["best_multiplier"]
                 .reindex(audio_ids).values for b in SUBBAND_NAMES}
    return X_base, X_full, log_bayes, Y, best_mult


def make_ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))


def make_gbm():
    return HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=8,
        min_samples_leaf=40, l2_regularization=1.0, random_state=0)


def make_const():
    # one multiplier per band (median of log10 m on the training folds), no features
    return DummyRegressor(strategy="median")


VARIANTS = {                      # name: (model factory, feature set)
    "const": (make_const, "base"),
    "ridge_base": (make_ridge, "base"),
    "ridge_full": (make_ridge, "full"),
    "gbm_base": (make_gbm, "base"),
    "gbm_full": (make_gbm, "full"),
}
MODEL_VARIANTS = [v for v in VARIANTS if v != "const"]   # candidates for the saved model


def oof_predict(make_model, X, y, groups, n_splits):
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        pred[te] = make_model().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return pred


def to_multiplier(log_m):
    return np.clip(10.0 ** log_m, MULT_MIN, MULT_MAX)


# ----------------------------------------------------------------------------
# On-the-fly scoring from the saved noisy WAVs
# ----------------------------------------------------------------------------
def get_lung_target(pid, lung_file, length, mix_dir, cache):
    if pid not in cache:
        l = load_resampled(mix_dir / lung_file)[:length]
        if TARGET_LUNG_RMS:
            l = l * (TARGET_LUNG_RMS / rms(l))
        cache[pid] = bandpass(l) if BANDPASS_TARGET else l
    if len(cache[pid]) != length:
        raise SystemExit(f"Length mismatch for patient {pid}: {len(cache[pid])} vs {length}")
    return cache[pid]


def score_files(audio_ids, lung_files, data_dir, mix_dir, mult_by_method, idx=None):
    """Time-domain MSE vs clean lung, A3 untouched, per method. Returns (dict, mse_bandpass)."""
    idx = np.arange(len(audio_ids)) if idx is None else idx
    out = {m: np.full(len(audio_ids), np.nan) for m in mult_by_method}
    mse_bp = np.full(len(audio_ids), np.nan)
    cache = {}
    for n, i in enumerate(idx, 1):
        aid = audio_ids[i]
        x, sr = sf.read(str(data_dir / "audio" / "noisy" / f"{aid}.wav"))
        if sr != FS:
            raise SystemExit(f"{aid}: sample rate {sr} != {FS}")
        target = get_lung_target(aid.split("_")[0], lung_files[aid], len(x), mix_dir, cache)
        noisy_bp = bandpass(x)
        coeffs = decompose(noisy_bp)
        sigma = [mad_sigma(coeffs[j + 1]) for j in range(len(SUBBAND_NAMES))]
        mse_bp[i] = time_mse(noisy_bp, target)
        for m, mult in mult_by_method.items():
            d = [pywt.threshold(coeffs[j + 1], mult[b][i] * sigma[j], THRESH_MODE)
                 for j, b in enumerate(SUBBAND_NAMES)]
            out[m][i] = time_mse(reconstruct([coeffs[0]] + d, len(x)), target)
        if n % 500 == 0:
            print(f"  scored {n}/{len(idx)} files")
    return out, mse_bp


def sanity_check(fm, lung_files, data_dir, mix_dir, best_mult, n=40):
    """Rebuild the oracle and band-pass-only MSE from the WAVs; must match file_metrics."""
    idx = np.random.default_rng(0).choice(len(fm), size=min(n, len(fm)), replace=False)
    out, mse_bp = score_files(fm.audio_id.values, lung_files, data_dir, mix_dir,
                              {"oracle": best_mult}, idx)
    e_or = np.abs(out["oracle"][idx] / fm.mse_wavelet_oracle.values[idx] - 1)
    e_bp = np.abs(mse_bp[idx] / fm.mse_bandpass_only.values[idx] - 1)
    err = np.maximum(e_or, e_bp)
    print(f"Sanity check on {len(idx)} files: max rel. error oracle {e_or.max():.2e}, "
          f"band-pass-only {e_bp.max():.2e} (tol {SANITY_TOL:.0e}); "
          f"median {np.median(err):.2e}; {np.mean(err > SANITY_TOL):.0%} of files over tol")
    if err.max() > SANITY_TOL:
        print("Worst files:")
        for k in np.argsort(-err)[:5]:
            i = idx[k]
            x, _ = sf.read(str(data_dir / "audio" / "noisy" / f"{fm.audio_id.iat[i]}.wav"))
            print(f"  {fm.audio_id.iat[i]}  hlr={fm.hlr_db.iat[i]:>3} snr={fm.snr_db.iat[i]:>3}  "
                  f"peak|x|={np.abs(x).max():.4f}  rel.err={err[k]:.2e}")
        raise SystemExit(
            "Scoring does not reproduce the builder's MSE.\n"
            "Check --mix-dir / --data-dir, that the WAVs are 32-bit float (not clipped 16-bit), "
            "and that the settings in build_lung_dataset.py were not changed since the dataset was built.")


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def r2(y, p):
    return 1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def regression_report(Y, log_bayes, preds):
    rows = []
    for b in SUBBAND_NAMES:
        y = Y[b]
        rows.append(dict(band=b, model="bayes_shrink", R2=r2(y, log_bayes[b]), RMSE_dec=rmse(y, log_bayes[b])))
        for v in preds:
            rows.append(dict(band=b, model=v, R2=r2(y, preds[v][b]), RMSE_dec=rmse(y, preds[v][b])))
    df = pd.DataFrame(rows)
    print("\n=== Multiplier prediction, out-of-fold (target log10 m; RMSE in decades) ===")
    print("R2:\n", df.pivot(index="model", columns="band", values="R2")[SUBBAND_NAMES].round(3).to_string())
    print("RMSE (decades):\n", df.pivot(index="model", columns="band", values="RMSE_dec")[SUBBAND_NAMES].round(3).to_string())


def bootstrap_mean_ci(diff, groups, n_boot=2000, seed=0):
    per_patient = pd.Series(diff).groupby(groups).mean().values
    rng = np.random.default_rng(seed)
    means = [rng.choice(per_patient, len(per_patient)).mean() for _ in range(n_boot)]
    return per_patient.mean(), np.percentile(means, [2.5, 97.5])


def signal_report(res, groups):
    methods = ["bayes", *VARIANTS, "oracle"]
    red = {m: 1.0 - res[m] / res["bandpass_only"] for m in methods}
    bp_sum, or_sum = res["bandpass_only"].sum(), res["oracle"].sum()

    rows = []
    for m in methods:
        rows.append(dict(
            method=m,
            median_red=red[m].median(),
            p25_red=red[m].quantile(0.25),
            sum_mse_red=1.0 - res[m].sum() / bp_sum,
            median_gain_dB=float(np.median(10 * np.log10(res["bandpass_only"] / res[m]))),
            oracle_gain_captured=(bp_sum - res[m].sum()) / (bp_sum - or_sum),
            better_than_bp=(red[m] > 0).mean(),
            better_than_bayes=(res[m] < res["bayes"]).mean(),
            median_regret_vs_oracle=(res[m] / res["oracle"] - 1.0).median()))
    summ = pd.DataFrame(rows).set_index("method")
    print("\n=== Time-domain MSE reduction vs band-pass only (A3 untouched) ===")
    print(summ.round(3).to_string())

    for ref in ["bayes", "const"]:
        print(f"\n=== Paired difference vs {ref} (mean over patients, 95% bootstrap CI over patients) ===")
        for m in VARIANTS:
            if m == ref:
                continue
            mean, (lo, hi) = bootstrap_mean_ci((red[m] - red[ref]).values, groups)
            print(f"{m:12s}: {mean:+.3f}  [{lo:+.3f}, {hi:+.3f}]  (reduction points)")

    for key in ["hlr_db", "snr_db"]:
        tab = pd.DataFrame({m: red[m] for m in methods}).groupby(res[key]).median()
        print(f"\n=== Median reduction vs band-pass only, by {key} ===")
        print(tab.round(3).to_string())
        worse = pd.DataFrame({m: (red[m] < 0) for m in ["bayes", *VARIANTS]}).groupby(res[key]).mean()
        print(f"--- fraction of files WORSE than band-pass only, by {key} ---")
        print(worse.round(3).to_string())

    pp = pd.DataFrame({m: red[m] for m in ["bayes", *VARIANTS, "oracle"]}).groupby(groups).median()
    print("\n=== Per-patient median reduction (distribution over patients) ===")
    print(pp.describe(percentiles=[0.05, 0.5, 0.95]).round(3).T[["mean", "5%", "50%", "95%", "min"]].to_string())
    return summ


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="lung_dataset_out", help="folder written by build_lung_dataset.py")
    ap.add_argument("--mix-dir", default="/home/zagreus/dsp final/data stuff/Mix/Mix/",
                    help="folder with the original L####.wav files")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()
    data_dir, mix_dir = Path(args.data_dir), Path(args.mix_dir)

    fm = pd.read_csv(data_dir / "file_metrics.csv")
    params = pd.read_csv(data_dir / "subband_parameters.csv")
    manifest = pd.read_csv(data_dir / "audio_manifest.csv", dtype={"parent_id": str})
    manifest = manifest[manifest.audio_type == "noisy_mix"]
    lung_files = dict(zip(manifest.audio_id, manifest.lung_file))
    audio_ids = fm.audio_id.values
    groups = fm.parent_id.values

    X_base, X_full, log_bayes, Y, best_mult = build_features(params, fm)
    feats = {"base": X_base, "full": X_full}
    print(f"{len(fm)} files, {len(set(groups))} patients, "
          f"{X_base.shape[1]} base / {X_full.shape[1]} full features per file")

    subtype = sf.info(str(data_dir / "audio" / "noisy" / f"{audio_ids[0]}.wav")).subtype
    if subtype != "FLOAT":
        raise SystemExit(f"Noisy WAVs are {subtype}, not FLOAT (16-bit WAVs clip loud mixes). "
                         "Rebuild with build_lung_dataset.py (it writes FLOAT) and rerun.")

    if not args.skip_check:
        sanity_check(fm, lung_files, data_dir, mix_dir, best_mult)

    # ---- out-of-fold predictions ----
    preds = {v: {} for v in VARIANTS}
    for v, (factory, fs_name) in VARIANTS.items():
        for b in SUBBAND_NAMES:
            preds[v][b] = oof_predict(factory, feats[fs_name], Y[b], groups, args.n_splits)
        print(f"trained {v}")
    regression_report(Y, log_bayes, preds)

    # ---- real MSE of the predicted multipliers ----
    print("\nScoring predicted multipliers on the audio ...")
    mult = {v: {b: to_multiplier(preds[v][b]) for b in SUBBAND_NAMES} for v in VARIANTS}
    scored, _ = score_files(audio_ids, lung_files, data_dir, mix_dir, mult)

    res = pd.DataFrame({"audio_id": audio_ids, "parent_id": groups,
                        "hlr_db": fm.hlr_db.values, "snr_db": fm.snr_db.values,
                        "bandpass_only": fm.mse_bandpass_only.values,
                        "bayes": fm.mse_wavelet_bayes.values,
                        "oracle": fm.mse_wavelet_oracle.values, **scored})
    summ = signal_report(res, groups)

    for v in VARIANTS:
        for b in SUBBAND_NAMES:
            res[f"{v}_m_{b}"] = mult[v][b]
    res.to_csv(data_dir / "stage1_eval_per_file.csv", index=False)

    # ---- fit the best variant on all data and save ----
    best = summ.loc[MODEL_VARIANTS, "median_red"].idxmax()
    factory, fs_name = VARIANTS[best]
    models = {b: factory().fit(feats[fs_name], Y[b]) for b in SUBBAND_NAMES}
    joblib.dump({"variant": best, "feature_set": fs_name, "features": list(feats[fs_name].columns),
                 "models": models, "mult_range": (MULT_MIN, MULT_MAX),
                 "target": f"log10(multiplier), best_multiplier clipped at {LOG_M_FLOOR}"},
                data_dir / "stage1_model.joblib")
    print(f"\nBest variant by median reduction: {best}. Saved {data_dir / 'stage1_model.joblib'} "
          f"and {data_dir / 'stage1_eval_per_file.csv'}")


if __name__ == "__main__":
    main()
