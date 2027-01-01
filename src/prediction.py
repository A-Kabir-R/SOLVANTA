"""One prediction interface for the four trained estimators: 12 inputs in, Voc, Jsc, FF and PCE out."""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, solve_triangular
from scipy.spatial.distance import cdist

from .parameters import GAP, MODEL_GAP, REBUILT, band_gap, rebuilt_pce

CHUNK = 128                                     # rows per step; small blocks stay in the processor cache and are the fastest
LOWEST, HIGHEST = 0.0, {"FF_pct": 100.0}        # limits applied by the research model


class GaussianProcessEstimator:
    """Mean and standard deviation of one trained Gaussian process with a Matérn kernel (nu 1.5 or 2.5).

    noise: fitted noise variance plus the small number that was added to the diagonal in training, relative to the scaled output.
    Without it only the mean can be calculated."""

    def __init__(self, points, weights, signal, length_scales, nu, mean, scale, noise=None, jitter=0.0):
        if nu not in (1.5, 2.5):
            raise ValueError(f"unsupported kernel: nu = {nu}")
        self.length_scales, self.nu, self.mean, self.scale = length_scales, nu, mean, scale
        self.points, self.weights = points / length_scales, signal * weights
        self.signal, self.noise, self.jitter, self._factor = signal, noise, jitter, None

    def predict(self, Z):
        """Z: preprocessed inputs."""
        return self._correlation(Z) @ self.weights * self.scale + self.mean

    def deviation(self, Z):
        """Standard deviation of the prediction, including the noise level, in the unit of the output. The matrix is rebuilt from the
        stored training inputs and kernel settings on first use; nothing is fitted again."""
        if self.noise is None:
            raise ValueError("the noise level of this model is unknown")
        if self._factor is None:
            K = self.signal * self._correlation(self.points * self.length_scales)
            K[np.diag_indices_from(K)] += self.noise + self.jitter
            self._factor = np.tril(cho_factor(K, lower=True, overwrite_a=True, check_finite=False)[0])
        half = solve_triangular(self._factor, self.signal * self._correlation(Z).T, lower=True, check_finite=False)
        return np.sqrt(np.maximum(self.signal + self.noise - np.einsum("ij,ij->j", half, half), 0)) * self.scale

    def _correlation(self, Z):
        r = cdist(Z / self.length_scales, self.points)
        r *= np.sqrt(2 * self.nu)
        decay = np.exp(-r)
        if self.nu == 1.5:
            r += 1                              # 1 + r
        else:
            r = (r / 3 + 1) * r + 1             # 1 + r + r²/3
        r *= decay
        return r


class FourOutputModel:
    def __init__(self, estimators, inputs, log10_inputs, input_mean, input_scale, source_md5, uncertainty=None):
        self.estimators, self.inputs, self.log10_inputs = estimators, inputs, log10_inputs
        self.input_mean, self.input_scale, self.source_md5 = input_mean, input_scale, source_md5
        self.uncertainty = uncertainty      # contents of models/uncertainty.json, or None

    def preprocess(self, X):
        """Columns in the model's order, log10 for six of them, then zero mean and unit variance as fitted in training.

        The band gap is converted to the form that the model learned: its distance from the gap of the composition."""
        if GAP in X and "Se_x" in X:
            X = X.assign(**{MODEL_GAP: X[GAP] - band_gap(X.Se_x)})
        missing = [GAP if k == MODEL_GAP else k for k in self.inputs if k not in X]
        if missing:
            raise ValueError(f"missing inputs: {', '.join(missing)}")
        Z = X[self.inputs].to_numpy(float, copy=True)
        for j, k in enumerate(self.inputs):
            if k in self.log10_inputs:
                Z[:, j] = np.log10(Z[:, j])
        return (Z - self.input_mean) / self.input_scale

    def predict(self, X, progress=None):
        """X: table with the 12 inputs in training units, named as in PARAMETERS. Returns the four outputs and the rebuilt PCE (Voc x Jsc x FF).

        Rows are predicted in small blocks on a few threads. progress(done, total) is called now and then."""
        Z = self.preprocess(X)
        blocks = [Z[i:i + CHUNK] for i in range(0, len(Z), CHUNK)]
        done, parts, report_every = 0, [], max(1, len(blocks) // 50)
        with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            for i, part in enumerate(pool.map(self._predict_block, blocks), 1):
                parts.append(part)
                done += len(part)
                if progress and (i % report_every == 0 or done == len(Z)):
                    progress(done, len(Z))
        Y = pd.DataFrame(np.concatenate(parts) if parts else np.empty((0, len(self.estimators))), columns=list(self.estimators), index=X.index)
        for k in Y:
            Y[k] = Y[k].clip(LOWEST, HIGHEST.get(k))
        Y[REBUILT] = rebuilt_pce(Y.Voc_V, Y.Jsc_mAcm2, Y.FF_pct)
        return Y

    def deviations(self, X):
        """Standard deviations of the four outputs (not of the rebuilt PCE, see src/uncertainty.py)."""
        Z = self.preprocess(X)
        parts = [np.column_stack([e.deviation(Z[i:i + 512]) for e in self.estimators.values()]) for i in range(0, len(Z), 512)]
        return pd.DataFrame(np.concatenate(parts) if parts else np.empty((0, len(self.estimators))), columns=list(self.estimators), index=X.index)

    @property
    def training_points(self):
        """The 2,041 training inputs after preprocessing."""
        e = next(iter(self.estimators.values()))
        return e.points * e.length_scales

    def _predict_block(self, Z):
        return np.column_stack([e.predict(Z) for e in self.estimators.values()])
