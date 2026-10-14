#!/usr/bin/env python3
"""
Build the LUNG-sound dataset: lung + heart (5 levels) + ambient noise (5 levels),
band-pass, 3-level sym15 DWT, per-subband features and oracle lambda.

Pipeline
--------
1. Load H####/L#### pairs (same number = same patient), ignore M* files.
   Resample everything (heart, lung, noise) to 2000 Hz.
2. Normalise lung RMS to TARGET_LUNG_RMS. Add heart at 5 heart-to-lung ratios (HLR_DB).
3. For each mix add ambient noise at 5 SNRs (SNR_DB).
4. Band-pass the noisy file, 3-level sym15 DWT -> [A3, D3, D2, D1].
   Subbands used for thresholding: D3, D2, D1. A3 is tested separately.
5. Features per subband: norm_energy, noise_variance, kurtosis, zcr (+ log versions).
6. Oracle lambda: lambda = m * sigma, m picked from MULTIPLIERS to minimise MSE
   against the CLEAN LUNG (band-passed) coefficients. m = 0 means "no thresholding".

Outputs
-------
audio_manifest.csv      one row per clean_mix / noisy_mix (identifies parent_id, heart level, noise level)
subband_parameters.csv  one row per (noisy file, subband)  <- the dataset
file_metrics.csv        time-domain MSE per noisy file for every variant

Frequency map at fs = 2000 Hz (level 3):
    D1 500-1000 Hz | D2 250-500 Hz | D3 125-250 Hz | A3 0-125 Hz

Leakage: split on `parent_id` (patient number), never on individual rows.

Requirements: pip install numpy scipy pandas soundfile pywavelets
"""

import argparse
import math
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pywt
import soundfile as sf
from scipy import signal
from scipy.stats import kurtosis

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FS = 2000
HLR_DB = [-20, -10, -5, 0, 5]     # heart-to-lung ratio (dB): heart level added to the lung sound
SNR_DB = [20, 10, 5, 0, -5]       # ambient noise level relative to the (lung+heart) mix
TARGET_LUNG_RMS = 0.1

# Lung sound band; upper edge must stay below Nyquist (1000 Hz).
# NOTE: a 100 Hz high-pass also removes most heart energy from the filtered signal.
BP_LOW, BP_HIGH, BP_ORDER = 100.0, 900.0, 4
BANDPASS_TARGET = True            # clean lung target is band-passed too

WAVELET = "sym15"
LEVEL = 3
WAVELET_MODE = "periodization"
THRESH_MODE = "soft"

# 300 multipliers: 0 (= no thresholding) + 299 geometric values 0.02 .. 100
N_MULTIPLIERS = 300
MULT_MIN, MULT_MAX = 0.02, 100.0
MULTIPLIERS = np.concatenate([[0.0], np.geomspace(MULT_MIN, MULT_MAX, N_MULTIPLIERS - 1)])

SEED = 42
SUBBAND_NAMES = ["D3", "D2", "D1"]   # low -> high frequency (coeffs[1:])


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_resampled(path, fs=FS):
    data, sr = sf.read(str(path), always_2d=True)
    x = data.mean(axis=1)
    if sr != fs:
        g = math.gcd(int(sr), int(fs))
        x = signal.resample_poly(x, fs // g, int(sr) // g)
    return x.astype(np.float64)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))) + 1e-12)


def bandpass(x):
    sos = signal.butter(BP_ORDER, [BP_LOW, BP_HIGH], btype="band", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def make_heart_mix(lung, heart, hlr_db):
    """lung + gain*heart so that RMS(heart_part) / RMS(lung) = 10^(hlr_db/20)."""
    gain = rms(lung) * 10 ** (hlr_db / 20) / rms(heart)
    return lung + gain * heart, gain


def add_noise(mix, noise_files, noise_bank, snr_db, rng):
    name = noise_files[rng.integers(len(noise_files))]
    noise = noise_bank[name]
    offset = int(rng.integers(len(noise)))
    idx = (offset + np.arange(len(mix))) % len(noise)
    seg = noise[idx]
    gain = rms(mix) / (rms(seg) * 10 ** (snr_db / 20))
    return mix + gain * seg, gain, name, offset / FS


def decompose(x):
    return pywt.wavedec(x, WAVELET, level=LEVEL, mode=WAVELET_MODE)   # [cA3, cD3, cD2, cD1]


def reconstruct(coeffs, n):
    return pywt.waverec(coeffs, WAVELET, mode=WAVELET_MODE)[:n]


def zero_crossing_rate(c):
    s = np.signbit(c).astype(np.int8)
    return float(np.mean(np.abs(np.diff(s))))


def mad_sigma(c):
    return float(np.median(np.abs(c)) / 0.6745)


def multiplier_search(d_noisy, d_clean, sigma):
    """Return (best_multiplier, best_lambda, best_mse, mse_without_threshold)."""
    errs = np.empty(len(MULTIPLIERS))
    for i, m in enumerate(MULTIPLIERS):
        out = pywt.threshold(d_noisy, m * sigma, THRESH_MODE)
        errs[i] = np.mean((out - d_clean) ** 2)
    k = int(np.argmin(errs))
    mse_none = float(np.mean((d_noisy - d_clean) ** 2))
    return float(MULTIPLIERS[k]), float(MULTIPLIERS[k] * sigma), float(errs[k]), mse_none


def bayes_shrink_lambda(d, sigma2):
    sx = math.sqrt(max(float(np.var(d)) - sigma2, 0.0))
    return float(np.max(np.abs(d))) if sx == 0 else sigma2 / sx


def patient_rng(pid, hi, ni):
    key = zlib.crc32(pid.encode()) & 0xFFFFFFFF
    return np.random.default_rng([SEED, key, hi, ni])


def time_mse(y, target):
    return float(np.mean((y - target) ** 2))


def print_summary(params_df, metrics_df):
    print("\n=== Multiplier grid diagnostics (per subband) ===")
    for name in SUBBAND_NAMES:
        s = params_df[params_df.subband == name]
        bm = s.best_multiplier
        print(f"{name}: median m={bm.median():.3f} | m=0 wins {np.mean(bm == 0):.1%} | "
              f"at floor {MULT_MIN} {np.mean(np.isclose(bm, MULT_MIN)):.1%} | "
              f"at ceiling {MULT_MAX} {np.mean(np.isclose(bm, MULT_MAX)):.1%}")

    print("\n=== Median MSE reduction vs band-pass-only baseline (vs clean lung) ===")
    base = metrics_df["mse_bandpass_only"]
    for col in ["mse_wavelet_bayes", "mse_wavelet_oracle",
                "mse_oracle_a3_thresh", "mse_oracle_a3_zero"]:
        red = 1.0 - metrics_df[col] / base
        print(f"{col:24s}: median {red.median():+.1%} | files better than baseline {np.mean(red > 0):.1%}")

    print("\n=== Same, by heart level (hlr_db) ===")
    tmp = metrics_df.copy()
    cols = ["mse_wavelet_bayes", "mse_wavelet_oracle", "mse_oracle_a3_thresh"]
    for col in cols:
        tmp[col] = 1.0 - tmp[col] / tmp["mse_bandpass_only"]
    print(tmp.groupby("hlr_db")[cols].median().round(3).to_string())


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix-dir", default="/home/zagreus/dsp final/data stuff/Mix/Mix/")
    ap.add_argument("--noise-dir", default="/home/zagreus/dsp final/data stuff/ambient noise/OHALLWAY/")
    ap.add_argument("--out-dir", default="lung_dataset_out")
    ap.add_argument("--audio-only", action="store_true",
                    help="write WAVs and audio_manifest.csv only; skip wavelet analysis")
    args = ap.parse_args()

    mix_dir, noise_dir, out = Path(args.mix_dir), Path(args.noise_dir), Path(args.out_dir)
    (out / "audio" / "mix").mkdir(parents=True, exist_ok=True)
    (out / "audio" / "noisy").mkdir(parents=True, exist_ok=True)

    exts = {".wav", ".flac", ".ogg"}
    noise_paths = sorted(p for p in noise_dir.iterdir() if p.suffix.lower() in exts)
    if not noise_paths:
        raise SystemExit(f"No noise audio found in {noise_dir}")
    noise_bank = {p.name: load_resampled(p) for p in noise_paths}
    noise_files = list(noise_bank.keys())
    print(f"Loaded {len(noise_files)} noise files (resampled to {FS} Hz)")

    # Pair H#### with L#### (files starting with M, or anything else, are ignored)
    heart_files, lung_files = {}, {}
    for p in mix_dir.iterdir():
        m = re.fullmatch(r"([HL])(\d+)", p.stem, flags=re.IGNORECASE)
        if not m or p.suffix.lower() not in exts:
            continue
        (heart_files if m.group(1).upper() == "H" else lung_files)[m.group(2)] = p
    ids = sorted(set(heart_files) & set(lung_files))
    for missing in sorted(set(heart_files) ^ set(lung_files)):
        print(f"WARNING: no matching heart/lung pair for number {missing}, skipped")
    print(f"{len(ids)} heart/lung pairs found")
    print(f"Multiplier grid: {len(MULTIPLIERS)} values, 0 + [{MULT_MIN}, {MULT_MAX}]")

    manifest, params, file_metrics = [], [], []

    for n, pid in enumerate(ids, 1):
        heart = load_resampled(heart_files[pid])
        lung = load_resampled(lung_files[pid])
        if len(heart) != len(lung):
            print(f"  note {pid}: heart/lung length differ ({len(heart)} vs {len(lung)}), trimming")
        L = min(len(heart), len(lung))
        heart, lung = heart[:L], lung[:L]
        lung = lung * (TARGET_LUNG_RMS / rms(lung))

        lung_target = bandpass(lung) if BANDPASS_TARGET else lung
        lung_coeffs = decompose(lung_target)

        for hi, hlr in enumerate(HLR_DB):
            mix, heart_gain = make_heart_mix(lung, heart, hlr)
            mix_id = f"{pid}_H{hi + 1}"
            mix_path = out / "audio" / "mix" / f"{mix_id}.wav"
            sf.write(str(mix_path), mix.astype(np.float32), FS, subtype="FLOAT")
            manifest.append(dict(
                audio_id=mix_id, audio_type="clean_mix", parent_id=pid,
                heart_file=heart_files[pid].name, lung_file=lung_files[pid].name,
                mix_id=mix_id, heart_level_idx=hi + 1, hlr_db=hlr, heart_gain=heart_gain,
                noise_level_idx=0, snr_db=np.nan, noise_gain=0.0,
                noise_file="", noise_offset_s=np.nan, path=str(mix_path)))

            for ni, snr in enumerate(SNR_DB):
                rng = patient_rng(pid, hi, ni)
                noisy, ngain, nname, noff = add_noise(mix, noise_files, noise_bank, snr, rng)
                audio_id = f"{mix_id}_N{ni + 1}"
                path = out / "audio" / "noisy" / f"{audio_id}.wav"
                sf.write(str(path), noisy.astype(np.float32), FS, subtype="FLOAT")
                manifest.append(dict(
                    audio_id=audio_id, audio_type="noisy_mix", parent_id=pid,
                    heart_file=heart_files[pid].name, lung_file=lung_files[pid].name,
                    mix_id=mix_id, heart_level_idx=hi + 1, hlr_db=hlr, heart_gain=heart_gain,
                    noise_level_idx=ni + 1, snr_db=snr, noise_gain=ngain,
                    noise_file=nname, noise_offset_s=noff, path=str(path)))

                if args.audio_only:
                    continue

                # ---- band-pass + 3-level decomposition ----
                noisy_bp = bandpass(noisy)
                coeffs = decompose(noisy_bp)
                total_energy = sum(float(np.sum(c ** 2)) for c in coeffs) + 1e-20

                d_oracle, d_bayes = [], []
                for j, name in enumerate(SUBBAND_NAMES):
                    d = coeffs[j + 1]
                    dl = lung_coeffs[j + 1]
                    sigma = mad_sigma(d)
                    best_mult, lam, mse_best, mse_none = multiplier_search(d, dl, sigma)
                    bayes_lam = bayes_shrink_lambda(d, sigma ** 2)
                    d_oracle.append(pywt.threshold(d, lam, THRESH_MODE))
                    d_bayes.append(pywt.threshold(d, bayes_lam, THRESH_MODE))
                    kurt = float(kurtosis(d, fisher=False))
                    params.append(dict(
                        audio_id=audio_id, parent_id=pid, mix_id=mix_id,
                        heart_level_idx=hi + 1, hlr_db=hlr,
                        noise_level_idx=ni + 1, snr_db=snr,
                        subband=name, subband_idx=j + 1,
                        norm_energy=float(np.sum(d ** 2)) / total_energy,
                        noise_variance=sigma ** 2,
                        log_noise_variance=math.log10(sigma ** 2 + 1e-20),
                        kurtosis=kurt,
                        log_kurtosis=math.log10(kurt + 1e-12),
                        zcr=zero_crossing_rate(d),
                        best_multiplier=best_mult,
                        optimal_lambda=lam,
                        bayes_lambda=bayes_lam,
                        mse_unthresholded=mse_none,
                        mse_optimal=mse_best))

                # ---- approximation band A3 test (oracle multiplier) ----
                cA, cA_l = coeffs[0], lung_coeffs[0]
                a3_mult, a3_lam, _, _ = multiplier_search(cA, cA_l, mad_sigma(cA))
                cA_thr = pywt.threshold(cA, a3_lam, THRESH_MODE)

                # ---- time-domain evaluation vs clean lung ----
                file_metrics.append(dict(
                    audio_id=audio_id, parent_id=pid, hlr_db=hlr, snr_db=snr,
                    mse_noisy_raw=time_mse(noisy, lung_target),
                    mse_bandpass_only=time_mse(noisy_bp, lung_target),
                    mse_wavelet_bayes=time_mse(reconstruct([cA] + d_bayes, L), lung_target),
                    mse_wavelet_oracle=time_mse(reconstruct([cA] + d_oracle, L), lung_target),
                    mse_oracle_a3_thresh=time_mse(reconstruct([cA_thr] + d_oracle, L), lung_target),
                    mse_oracle_a3_zero=time_mse(reconstruct([np.zeros_like(cA)] + d_oracle, L), lung_target),
                    a3_best_multiplier=a3_mult,
                    a3_norm_energy=float(np.sum(cA ** 2)) / total_energy))

        print(f"[{n}/{len(ids)}] patient {pid} done")

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out / "audio_manifest.csv", index=False)
    if args.audio_only:
        print(f"\nAudio-only: wrote WAVs and {out / 'audio_manifest.csv'}")
        return

    params_df, metrics_df = pd.DataFrame(params), pd.DataFrame(file_metrics)
    params_df.to_csv(out / "subband_parameters.csv", index=False)
    metrics_df.to_csv(out / "file_metrics.csv", index=False)
    print(f"\nWrote {out / 'audio_manifest.csv'} ({len(manifest_df)} rows)")
    print(f"Wrote {out / 'subband_parameters.csv'} ({len(params_df)} rows)")
    print(f"Wrote {out / 'file_metrics.csv'} ({len(metrics_df)} rows)")

    print_summary(params_df, metrics_df)
    print("\nSplit train/test on `parent_id` to avoid leakage.")


if __name__ == "__main__":
    main()
