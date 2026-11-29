"""
Reproduction-oriented implementation of:
Liang & Bougrain (2012), "Decoding finger flexion from band-specific ECoG signals in humans"

What this script implements from the paper:
1. Three equiripple FIR band decompositions:
      sub-bands: 1-60 Hz
      gamma:     60-100 Hz
      fast gamma:100-200 Hz
2. Band-specific amplitude modulation (AM):
      sum of squared band-filtered voltage in non-overlapping 40 ms windows
      -> 25 Hz feature rate
3. Per-finger forward feature selection using validation correlation.
4. Short-term memory with k=25 (current AM feature plus 25 previous values).
5. Linear Wiener/least-squares decoder using the Moore-Penrose pseudoinverse.
6. Pearson correlation evaluation.

IMPORTANT REPRODUCTION LIMITATIONS:
The paper does not report the exact FIR tap count, transition widths/ripple weights,
filter phase implementation, or every detail of the final refit. The filter settings
below are explicit practical choices, not guaranteed to be the authors' exact settings.
The paper describes an offline method. The default zero-phase filtering uses future
samples; use FILTER_MODE="causal" for a real-time/causal variant, but this changes
the method and introduces FIR group delay.

Expected input arrays:
    X_train: (time_samples, channels), ECoG at 1000 Hz
    y_train: (time_bins, 5), finger positions at 25 Hz
    X_test:  (time_samples, channels), ECoG at 1000 Hz
    y_test:  (time_bins, 5), finger positions at 25 Hz

Finger order used here: thumb, index, middle, ring, little.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import remez, filtfilt, lfilter
from scipy.stats import pearsonr


FS = 1000
WINDOW_MS = 40
WINDOW_SAMPLES = FS * WINDOW_MS // 1000   # 40 samples -> 25 Hz
K_MEMORY = 25
MAX_FEATURES = 10

# The paper names these three broad bands (not conventional delta/theta/etc. bands).
BANDS = {
    "sub_bands_1_60": (1.0, 60.0),
    "gamma_60_100": (60.0, 100.0),
    "fast_gamma_100_200": (100.0, 200.0),
}

# Explicit implementation choices because the article does not publish these values.
NUMTAPS = 501
FILTER_MODE = "zero_phase"  # "zero_phase" or "causal"


def design_equiripple_bandpass(
    low_hz: float,
    high_hz: float,
    fs: float = FS,
    numtaps: int = NUMTAPS,
):
    """Design a practical equiripple FIR bandpass using scipy.signal.remez."""
    nyquist = fs / 2.0

    # Transition widths are implementation choices; they are not specified in the paper.
    if low_hz <= 1.0:
        low_stop = 0.5
        low_pass = 1.0
    else:
        low_stop = max(0.0, low_hz - 5.0)
        low_pass = low_hz

    high_pass = high_hz - 5.0
    high_stop = high_hz

    # remez requires strictly increasing band edges.
    bands = [0.0, low_stop, low_pass, high_pass, high_stop, nyquist]
    if not all(bands[i] < bands[i + 1] for i in range(len(bands) - 1)):
        raise ValueError(f"Invalid FIR band edges: {bands}")

    return remez(
        numtaps,
        bands,
        [0, 1, 0],
        weight=[10, 1, 10],
        fs=fs,
        maxiter=100,
        grid_density=16,
    )


def apply_filter(x: np.ndarray, taps: np.ndarray, mode: str = FILTER_MODE):
    """Filter along time (axis 0)."""
    if mode == "zero_phase":
        # Offline, zero-phase filtering; uses samples both before and after each time.
        return filtfilt(taps, [1.0], x, axis=0)
    elif mode == "causal":
        # Causal FIR filtering; has a group delay of (numtaps - 1)/2 samples.
        return lfilter(taps, [1.0], x, axis=0)
    else:
        raise ValueError("mode must be 'zero_phase' or 'causal'")


def extract_band_am(
    X: np.ndarray,
    fs: int = FS,
    window_samples: int = WINDOW_SAMPLES,
    filter_mode: str = FILTER_MODE,
    numtaps: int = NUMTAPS,
):
    """
    Return AM features with shape (n_25Hz_windows, channels * 3).

    Paper Eq. (1) uses SUM(v^2) within each 40 ms window, not mean(v^2).
    Feature columns are ordered band-by-band, then channel-by-channel.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must have shape (time_samples, channels)")

    n_windows = X.shape[0] // window_samples
    if n_windows == 0:
        raise ValueError("Signal is shorter than one feature window")

    X = X[: n_windows * window_samples]
    all_band_features = []

    for band_name, (low, high) in BANDS.items():
        taps = design_equiripple_bandpass(low, high, fs=fs, numtaps=numtaps)
        filtered = apply_filter(X, taps, mode=filter_mode)

        # (windows, samples_per_window, channels)
        blocks = filtered.reshape(n_windows, window_samples, X.shape[1])

        # Equation (1): sum of squared voltage in each 40 ms interval.
        am = np.sum(blocks ** 2, axis=1)
        all_band_features.append(am)

        print(f"Extracted {band_name}: {am.shape}")

    return np.concatenate(all_band_features, axis=1)


def extract_band_am_train_test(
    X_train: np.ndarray,
    X_test: np.ndarray,
    window_samples: int = WINDOW_SAMPLES,
    **kwargs,
):
    """
    Extract AM features for train and test from one continuous signal.

    Filtering train and test separately creates filter edge transients at the
    end of train and the start of test, which corrupts the lag context used for
    the first k test predictions. Here the (consecutive) recordings are joined,
    filtered once, and split at the train/test window boundary.

    Returns (F_train, F_test) with len(F_train) == len(X_train) // window_samples
    and len(F_test) == len(X_test) // window_samples.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    n_train = X_train.shape[0] // window_samples
    n_test = X_test.shape[0] // window_samples

    # Trim each part to whole windows so the split lands on a window boundary.
    X_all = np.vstack([
        X_train[: n_train * window_samples],
        X_test[: n_test * window_samples],
    ])
    F_all = extract_band_am(X_all, window_samples=window_samples, **kwargs)
    return F_all[:n_train], F_all[n_train:]


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation of two 1-D vectors, returning 0 for constant/invalid input.

    Callers pass one finger at a time; the ring finger is excluded upstream via
    finger_indices / original_indices.
    """
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError(f"Length mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}")

    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0

    r = pearsonr(y_true, y_pred).statistic
    return float(r) if np.isfinite(r) else 0.0

def make_lagged_matrix(F: np.ndarray, k: int):
    """
    Build [F(t), F(t-1), ..., F(t-k)].

    Returns:
        Z: rows correspond to times t=k,...,T-1
        target_times: original time-bin index for each row
    """
    F = np.asarray(F, dtype=float)
    T, n_features = F.shape
    if T <= k:
        raise ValueError(f"Need more than k={k} feature time bins; got {T}")

    Z = np.concatenate([F[k - lag : T - lag] for lag in range(k + 1)], axis=1)
    target_times = np.arange(k, T)
    return Z, target_times


def fit_pseudoinverse(X: np.ndarray, y: np.ndarray):
    """Wiener/least-squares solution using the Moore-Penrose pseudoinverse."""
    return np.linalg.pinv(X) @ y


def forward_select_one_finger(
    F_train: np.ndarray,
    y_train: np.ndarray,
    k: int = K_MEMORY,
    max_features: int = MAX_FEATURES,
    train_fraction: float = 0.60,
    verbose: bool = True,
):
    """
    Greedy forward feature selection for one finger.

    At each iteration, test adding each remaining channel-band AM feature.
    Score the resulting lagged linear decoder on the chronological validation
    portion. Stop when validation correlation no longer increases or max_features
    is reached.
    """
    F_train = np.asarray(F_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    if len(F_train) != len(y_train):
        raise ValueError(
            f"F_train has {len(F_train)} time bins but y_train has {len(y_train)}. "
            "Both must be sampled at 25 Hz and aligned."
        )

    n_time, n_candidates = F_train.shape
    split_time = int(train_fraction * n_time)

    # Lagged row at time t uses current and previous k feature bins.
    _, target_times = make_lagged_matrix(F_train[:, :1], k)
    train_rows = target_times < split_time
    val_rows = target_times >= split_time

    if train_rows.sum() == 0 or val_rows.sum() == 0:
        raise ValueError("Not enough samples for the requested train/validation split.")

    selected = []
    remaining = list(range(n_candidates))
    best_score = 0.0
    history = []

    for step in range(max_features):
        step_best_feature = None
        step_best_score = best_score

        for candidate in remaining:
            trial_features = selected + [candidate]
            Z, times = make_lagged_matrix(F_train[:, trial_features], k)

            W = fit_pseudoinverse(Z[train_rows], y_train[times[train_rows]])
            val_pred = Z[val_rows] @ W
            score = pearson_corr(y_train[times[val_rows]], val_pred)

            if score > step_best_score:
                step_best_score = score
                step_best_feature = candidate

        if step_best_feature is None:
            if verbose:
                print(f"  Stop at step {step + 1}: validation r did not improve.")
            break

        selected.append(step_best_feature)
        remaining.remove(step_best_feature)
        best_score = step_best_score
        history.append(best_score)

        if verbose:
            print(
                f"  selected {len(selected):2d}: feature {step_best_feature:3d}, "
                f"validation r={best_score:.4f}"
            )

    return selected, history


def train_and_predict(
    F_train: np.ndarray,
    y_train: np.ndarray,
    F_test: np.ndarray,
    k: int = K_MEMORY,
    max_features: int = MAX_FEATURES,
    train_fraction: float = 0.60,
):
    """
    Train a separate decoder for each of five fingers.

    Feature selection is performed on the first 3/5 vs last 2/5 of the
    400-second training recording, as described in the paper. After selection,
    this implementation refits the final decoder on all available training
    bins. The paper does not fully specify this final-refit detail.
    """
    F_train = np.asarray(F_train, dtype=float)
    F_test = np.asarray(F_test, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    if y_train.ndim != 2 or y_train.shape[1] != 5:
        raise ValueError("y_train must have shape (time_bins, 5): thumb,index,middle,ring,little")
    if len(F_train) != len(y_train):
        raise ValueError("Training features and targets must have the same number of 25 Hz bins.")
    if F_train.shape[1] != F_test.shape[1]:
        raise ValueError("Train and test feature dimensions do not match.")

    # finger_names = ["thumb", "index", "middle", "ring", "little"]
    # predictions = np.zeros((len(F_test), 5))
    # models = {}

    # for finger_idx, finger_name in enumerate(finger_names):
    #     print(f"\n=== {finger_name.upper()} ===")

    finger_names = ["thumb", "index", "middle", "ring", "little"]
    finger_indices = [0, 1, 2, 4]

    predictions = np.zeros((len(F_test), 4))
    models = {}

    for output_idx, finger_idx in enumerate(finger_indices):
        finger_name = finger_names[finger_idx]
        selected, selection_history = forward_select_one_finger(
            F_train,
            y_train[:, finger_idx],
            k=k,
            max_features=max_features,
            train_fraction=train_fraction,
        )

        if len(selected) == 0:
            print("No feature improved validation correlation; using zero prediction.")
            models[finger_name] = {
                "selected_features": [],
                "selection_history": selection_history,
                "weights": None,
            }
            continue

        # Refit selected decoder on all training samples.
        Z_train, train_times = make_lagged_matrix(F_train[:, selected], k)
        W = fit_pseudoinverse(Z_train, y_train[train_times, finger_idx])

        # Test-time lag context: last k training feature bins precede test.
        # This assumes train and test are consecutive portions of the recording,
        # and that F_train / F_test were computed from ONE continuous filtered
        # signal (see extract_band_am_train_test) so the boundary is free of
        # filter edge transients.
        context = F_train[-k:, :][:, selected]
        test_selected = F_test[:, selected]
        combined = np.vstack([context, test_selected])
        Z_test, _ = make_lagged_matrix(combined, k)

        # predictions[:, finger_idx] = Z_test @ W
        predictions[:, output_idx] = Z_test @ W

        models[finger_name] = {
            "selected_features": selected,
            "selection_history": selection_history,
            "weights": W,
        }

    return predictions, models


# def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray):
#     finger_names = ["thumb", "index", "middle", "ring", "little"]
#     print("\nTest Pearson correlations:")
#     scores = {}
#     for i, name in enumerate(finger_names):
#         r = pearson_corr(y_true[:, i], y_pred[:, i])
#         scores[name] = r
#         print(f"  {name:>6s}: {r:.4f}")
#     print(f"  {'average':>6s}: {np.mean(list(scores.values())):.4f}")
#     return scores

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray):
    finger_names = ["thumb", "index", "middle", "little"]
    original_indices = [0, 1, 2, 4]

    if y_pred.shape[1] != 4:
        raise ValueError("y_pred must have 4 columns: thumb,index,middle,little")

    print("\nTest Pearson correlations:")
    scores = {}

    for output_idx, name in enumerate(finger_names):
        original_idx = original_indices[output_idx]
        r = pearson_corr(y_true[:, original_idx], y_pred[:, output_idx])
        scores[name] = r
        print(f"  {name:>6s}: {r:.4f}")

    print(f"  {'average':>6s}: {np.mean(list(scores.values())):.4f}")
    return scores

def prepare_targets_25hz(y, n_windows, fs_ecog=FS, window_samples=WINDOW_SAMPLES):
    """
    Ensure target is at 25 Hz.

    Preferred: pass the original dataglove sampled at 25 Hz.
    If your target was upsampled to 1 kHz, this helper takes one sample every
    40 samples. You may need to change the phase/offset to match the dataglove
    timestamps and any known glove-amplifier lag.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]

    if len(y) == n_windows:
        return y

    if len(y) >= n_windows * window_samples:
        y_25 = y[::window_samples][:n_windows]
        if len(y_25) == n_windows:
            return y_25

    raise ValueError(
        f"Cannot align target length {len(y)} to {n_windows} windows. "
        "Pass the original 25 Hz dataglove data or explicitly resample/align it."
    )


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # LOAD YOUR DATA HERE.
    #
    # Example if you have .npy files:
    # X_train = np.load("X_train.npy")  # (400000, channels)
    # y_train = np.load("y_train_25hz.npy")  # (10000, 5)
    # X_test = np.load("X_test.npy")    # (200000, channels)
    # y_test = np.load("y_test_25hz.npy")  # (5000, 5)
    #
    # If your data is in .mat files, use scipy.io.loadmat and inspect
    # loadmat("your_file.mat").keys() before assigning the arrays.
    # ------------------------------------------------------------------

    raise SystemExit(
        "Load X_train, y_train, X_test, y_test in the __main__ section, "
        "then call the pipeline shown below."
    )

    # Example pipeline (uncomment after loading arrays):
    #
    # F_train = extract_band_am(X_train, filter_mode=FILTER_MODE)
    # F_test = extract_band_am(X_test, filter_mode=FILTER_MODE)
    #
    # y_train_25 = prepare_targets_25hz(y_train, len(F_train))
    # y_test_25 = prepare_targets_25hz(y_test, len(F_test))
    #
    # y_pred, models = train_and_predict(F_train, y_train_25, F_test)
    # scores = evaluate_predictions(y_test_25, y_pred)
    #
    # np.save("predictions_liang_bougrain_2012.npy", y_pred)
    # np.save("models_selected_features.npy",
    #         {k: np.array(v["selected_features"]) for k, v in models.items()},
    #         allow_pickle=True)
