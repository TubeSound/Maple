"""Score complete tick windows against generated variable-cycle ranges."""

import argparse
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd

from libs.data_loader import DataLoader, str2datetime_jst

SAMPLE_SECONDS = 5
WINDOW_SAMPLES = 180
SIMULATIONS = 1024
NEIGHBORS = 20
MIN_SIMILARITY = 5.0

# The prototype's smoothing and half-cycle lengths were set on an 835-point
# window. Scale them to the 180 observations in each 15-minute tick window.
PROTOTYPE_SAMPLES = 835
SMOOTHING_SIGMA = 24 * WINDOW_SAMPLES / PROTOTYPE_SAMPLES
HALF_CYCLE_STEPS = (80, 175, 270)  # Minimum, mode, maximum on the prototype grid.


def sample_bid(path):
    """Return 5-second bid medians indexed by their availability time in JST."""
    ticks = DataLoader.read_tick_csv(path)
    if ticks.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="Asia/Tokyo"))
    bid = ticks.set_index("jst")["bid"]
    sample = bid.resample(f"{SAMPLE_SECONDS}s", closed="left", label="right").median()
    step = pd.Timedelta(seconds=SAMPLE_SECONDS)
    return sample.loc[(sample.index - step >= bid.index[0]) & (sample.index <= bid.index[-1])]


def split_wave(values):
    """Split a completed window into the slow curve and its fast residual."""
    radius = round(4 * SMOOTHING_SIGMA)
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / SMOOTHING_SIGMA) ** 2)
    centered = values - values.mean()
    padded = np.pad(centered, radius, mode="reflect")
    slow_wave = np.convolve(padded, weights / weights.sum(), mode="valid")
    return slow_wave, centered - slow_wave


def features(values):
    """Summarize the large wave and its short-term fluctuations in six values."""
    slow_wave, residual = split_wave(values)
    wave_width = max(float(np.ptp(slow_wave)), 1e-9)
    residual_std = max(float(residual.std()), 1e-9)

    quarter = len(values) // 4
    first_level = np.median(slow_wave[:quarter])
    last_level = np.median(slow_wave[-quarter:])
    drift_ratio = abs(last_level - first_level) / wave_width
    travel_ratio = np.abs(np.diff(slow_wave)).sum() / wave_width

    lag_one_product = residual[:-1] @ residual[1:]
    residual_energy = max(float(residual @ residual), 1e-18)
    lag_one_correlation = lag_one_product / residual_energy
    tail_ratio = np.quantile(np.abs(residual), .95) / residual_std

    return np.array([
        np.log(wave_width),
        drift_ratio,
        travel_ratio,
        np.log(residual_std),
        lag_one_correlation,
        tail_ratio,
    ])


def _generate_slow_waves(rng, count, target_std):
    """Interpolate between alternating turns with random timing and height."""
    steps = np.arange(WINDOW_SAMPLES)
    waves = np.empty((count, WINDOW_SAMPLES))
    for wave in waves:
        lengths = rng.triangular(*HALF_CYCLE_STEPS, size=32) * WINDOW_SAMPLES / PROTOTYPE_SAMPLES
        lengths *= rng.uniform(1.0, 1.65)
        # Put time zero inside a longer series instead of starting at a turn.
        turn_times = -2 * WINDOW_SAMPLES + np.r_[0, np.cumsum(lengths)]
        signs = rng.choice([-1, 1]) * (-1) ** np.arange(len(turn_times))
        turn_levels = signs * rng.lognormal(mean=0.0, sigma=.6, size=len(turn_times))

        segment = np.searchsorted(turn_times, steps, side="right") - 1
        phase = (steps - turn_times[segment]) / lengths[segment]
        skew = rng.uniform(-.5, .5, size=len(lengths))[segment]
        curved_phase = phase + skew * phase * (1 - phase)
        progress = (1 - np.cos(np.pi * curved_phase)) / 2
        start_level = turn_levels[segment]
        end_level = turn_levels[segment + 1]
        wave[:] = start_level + progress * (end_level - start_level)

    # Match the reference scale as measured by the scoring filter.
    simulated_std = np.sqrt(np.mean([split_wave(wave)[0].var() for wave in waves]))
    return waves * (target_std / simulated_std)


def _fit_ar2(residual):
    """Estimate the two lag coefficients and recover centered shocks."""
    predictors = np.column_stack((residual[1:-1], residual[:-2]))
    observed = residual[2:]
    coefficients = np.linalg.lstsq(predictors, observed, rcond=None)[0]
    roots = np.roots(np.r_[1, -coefficients])
    if np.max(np.abs(roots)) >= 1:
        raise ValueError("the reference window did not yield a stable short-wave AR(2)")
    innovations = observed - predictors @ coefficients
    return coefficients, innovations - innovations.mean()


def _generate_ar2_noise(rng, count, coefficients, innovations, target_std):
    """Resample signed shocks and propagate them through the fitted AR(2)."""
    warmup = 100
    shocks = rng.choice(np.abs(innovations), size=(count, WINDOW_SAMPLES + warmup))
    shocks *= rng.choice([-1, 1], size=shocks.shape)

    first_lag, second_lag = coefficients
    noise = np.zeros_like(shocks)
    for step in range(2, shocks.shape[1]):
        noise[:, step] = (
            first_lag * noise[:, step - 1]
            + second_lag * noise[:, step - 2]
            + shocks[:, step]
        )

    noise = noise[:, warmup:]
    simulated_std = np.sqrt(np.mean([split_wave(row)[1].var() for row in noise]))
    if simulated_std > 0:
        noise *= target_std / simulated_std
    return noise


def generate_ranges(reference, *, seed=20261207, count=SIMULATIONS):
    """Generate ranges around a moving center using a supplied reference window."""
    slow_wave, residual = split_wave(reference)
    coefficients, innovations = _fit_ar2(residual)
    rng = np.random.default_rng(seed)
    waves = _generate_slow_waves(rng, count, slow_wave.std())
    noise = _generate_ar2_noise(rng, count, coefficients, innovations, residual.std())
    return waves + noise


class RangeSimilarity:
    """Calibrate a nearest-neighbor distance on a separate synthetic sample."""

    def __init__(self, reference):
        reference = np.asarray(reference, dtype=float)
        if reference.shape != (WINDOW_SAMPLES,) or not np.isfinite(reference).all():
            raise ValueError("reference must contain 180 finite five-second samples")
        simulated = np.stack([features(path) for path in generate_ranges(reference)])
        train, calibrate = np.split(simulated, 2)
        self.center = np.median(train, axis=0)
        self.scale = np.maximum(
            np.quantile(train, .75, axis=0) - np.quantile(train, .25, axis=0), 1e-9
        )
        self.library = (train - self.center) / self.scale
        self.calibration = np.sort([self._distance(f) for f in calibrate])

    def _distance(self, feature_vector):
        """Mean Euclidean distance to the nearest synthetic reference windows."""
        standardized = (feature_vector - self.center) / self.scale
        distances = np.linalg.norm(self.library - standardized, axis=1)
        nearest = np.partition(distances, NEIGHBORS - 1)[:NEIGHBORS]
        return nearest.mean()

    def score(self, values):
        """Return the upper-tail rank of the distance among calibration windows."""
        distance = self._distance(features(values))
        closer_count = np.searchsorted(self.calibration, distance, side="left")
        calibration_count = len(self.calibration)
        at_least_as_far = calibration_count - closer_count
        return 100 * (at_least_as_far + 1) / (calibration_count + 1)

    def scan(self, bid, *, min_similarity=MIN_SIMILARITY):
        """Evaluate at each whole JST minute using only completed samples."""
        records = []
        values = bid.to_numpy(dtype=float)
        for end in np.flatnonzero(bid.index.second == 0):
            start = end + 1 - WINDOW_SAMPLES
            if start < 0:
                continue
            window = values[start:end + 1]
            if np.isfinite(window).all():
                score = self.score(window)
                records.append((bid.index[end], score, score >= min_similarity))
        return pd.DataFrame(records, columns=["jst", "similarity", "range_candidate"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", type=Path)
    parser.add_argument("--reference-end", required=True, type=str2datetime_jst)
    parser.add_argument("--input", type=Path, nargs="+", help="tick files to scan")
    parser.add_argument("--min-similarity", type=float, default=MIN_SIMILARITY)
    parser.add_argument("--output", type=Path, default=Path("range_similarity.csv"))
    args = parser.parse_args()
    if not 0 <= args.min_similarity <= 100:
        parser.error("--min-similarity must be between 0 and 100")

    reference_bid = sample_bid(args.reference_csv)
    interval = pd.Timedelta(seconds=WINDOW_SAMPLES * SAMPLE_SECONDS)
    reference_end = args.reference_end.astimezone(timezone.utc)
    begin = reference_end - interval
    if reference_end not in reference_bid.index:
        parser.error("--reference-end must be an available five-second sample time")
    in_reference = (reference_bid.index > begin) & (reference_bid.index <= reference_end)
    reference = reference_bid.loc[in_reference]
    try:
        model = RangeSimilarity(reference.to_numpy())
    except ValueError as error:
        parser.error(str(error))
    files = args.input or [args.reference_csv]
    results = []
    for path in files:
        bid = reference_bid if path == args.reference_csv else sample_bid(path)
        scored = model.scan(bid, min_similarity=args.min_similarity)
        results.append(scored.assign(file=path.name))
    pd.concat(results, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
