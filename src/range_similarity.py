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
    sigma = WINDOW_SAMPLES * 24 / 835
    radius = round(4 * sigma)
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    padded = np.pad(values - values.mean(), radius, mode="reflect")
    slow = np.convolve(padded, weights / weights.sum(), mode="valid")
    return slow, values - values.mean() - slow


def features(values):
    slow, fast = split_wave(values)
    width = max(float(np.ptp(slow)), 1e-9)
    fast_std = max(float(fast.std()), 1e-9)
    quarter = len(values) // 4
    drift = abs(np.median(slow[-quarter:]) - np.median(slow[:quarter])) / width
    travel = np.abs(np.diff(slow)).sum() / width
    autocorrelation = (fast[:-1] @ fast[1:]) / max(float(fast @ fast), 1e-18)
    tail = np.quantile(np.abs(fast), .95) / fast_std
    return np.array([np.log(width), drift, travel, np.log(fast_std), autocorrelation, tail])


def generate_ranges(reference, *, seed=20261207, count=SIMULATIONS):
    """Combine variable-length large waves and empirical AR(2) shocks."""
    slow, fast = split_wave(reference)
    predictors = np.column_stack((fast[1:-1], fast[:-2]))
    phi = np.linalg.lstsq(predictors, fast[2:], rcond=None)[0]
    if np.max(np.abs(np.roots(np.r_[1, -phi]))) >= 1:
        raise ValueError("the reference window did not yield a stable short-wave AR(2)")
    innovations = fast[2:] - predictors @ phi
    innovations -= innovations.mean()
    rng = np.random.default_rng(seed)
    step = np.arange(WINDOW_SAMPLES)
    waves = np.empty((count, WINDOW_SAMPLES))
    for wave in waves:
        lengths = rng.triangular(80, 175, 270, size=32) * WINDOW_SAMPLES / 835
        lengths *= rng.uniform(1.0, 1.65)
        turns = -2 * WINDOW_SAMPLES + np.r_[0, np.cumsum(lengths)]
        signs = rng.choice([-1, 1]) * (-1) ** np.arange(len(turns))
        levels = signs * rng.lognormal(mean=0.0, sigma=.6, size=len(turns))
        segment = np.searchsorted(turns, step, side="right") - 1
        phase = (step - turns[segment]) / lengths[segment]
        skew = rng.uniform(-.5, .5, size=len(lengths))[segment]
        eased = (1 - np.cos(np.pi * (phase + skew * phase * (1 - phase)))) / 2
        wave[:] = levels[segment] + eased * (levels[segment + 1] - levels[segment])
    # Scale after applying the same filter used for the observed features.
    simulated_slow_std = np.sqrt(np.mean([split_wave(wave)[0].var() for wave in waves]))
    waves *= slow.std() / simulated_slow_std

    warmup = 100
    shocks = rng.choice(np.abs(innovations), size=(count, WINDOW_SAMPLES + warmup))
    shocks *= rng.choice([-1, 1], size=shocks.shape)
    noise = np.zeros_like(shocks)
    for i in range(2, shocks.shape[1]):
        noise[:, i] = phi[0] * noise[:, i - 1] + phi[1] * noise[:, i - 2] + shocks[:, i]
    noise = noise[:, warmup:]
    observed_noise_std = np.sqrt(np.mean([split_wave(row)[1].var() for row in noise]))
    if observed_noise_std > 0:
        noise *= fast.std() / observed_noise_std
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

    def _distance(self, feat):
        standardized = (feat - self.center) / self.scale
        distances = np.linalg.norm(self.library - standardized, axis=1)
        return np.partition(distances, NEIGHBORS - 1)[:NEIGHBORS].mean()

    def score(self, values):
        distance = self._distance(features(values))
        index = np.searchsorted(self.calibration, distance, side="left")
        return 100 * (len(self.calibration) - index + 1) / (len(self.calibration) + 1)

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
    reference = reference_bid.loc[(reference_bid.index > begin) &
                                  (reference_bid.index <= reference_end)]
    try:
        model = RangeSimilarity(reference.to_numpy())
    except ValueError as error:
        parser.error(str(error))
    files = args.input or [args.reference_csv]
    results = []
    for path in files:
        bid = reference_bid if path == args.reference_csv else sample_bid(path)
        results.append(model.scan(bid, min_similarity=args.min_similarity).assign(file=path.name))
    pd.concat(results, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
