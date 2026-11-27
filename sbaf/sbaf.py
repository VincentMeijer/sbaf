"""Spectral Band Adjustment Factor (SBAF) estimation and application."""

import json
from itertools import product as itertools_product

import numpy as np


class SBAF:
    """Spectral Band Adjustment Factor using multivariate polynomial regression.

    Fits a polynomial relationship between brightness temperatures from
    different satellite sensors, enabling cross-sensor harmonization.

    Parameters
    ----------
    degree : int, default=2
        Maximum total degree of the polynomial.

    Attributes
    ----------
    coef_ : ndarray of shape (n_terms,)
        Fitted polynomial coefficients. Available after calling ``fit``.
    input_mean_ : ndarray of shape (n_features,)
        Mean of each input feature from training data.
    input_std_ : ndarray of shape (n_features,)
        Standard deviation of each input feature from training data.
    output_mean_ : float
        Mean of the target from training data.
    output_std_ : float
        Standard deviation of the target from training data.
    powers_ : ndarray of shape (n_terms, n_features)
        Exponent matrix. Each row defines a monomial's exponents.
    n_features_in_ : int
        Number of input features seen during ``fit``.

    Examples
    --------
    >>> import numpy as np
    >>> from sbaf import SBAF
    >>> X = np.column_stack([sensor_a_ch1, sensor_a_ch2])
    >>> y = sensor_b_ch1
    >>> sbaf = SBAF(degree=2)
    >>> sbaf.fit(X, y)
    >>> adjusted = sbaf.predict(X_new)
    >>> sbaf.save("sensor_a_to_b_ch1.json")
    """

    # Relative singular value cutoff for the least-squares solve (see fit)
    RCOND = 1e-6

    def __init__(self, degree=2):
        self.degree = degree

    def fit(self, X, y):
        """Fit the SBAF from paired training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input brightness temperatures from source sensor bands.
        y : array-like of shape (n_samples,)
            Target brightness temperatures from the target sensor band.

        Returns
        -------
        self
            Fitted SBAF instance.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self.n_features_in_ = X.shape[1]

        # Standardize inputs
        self.input_mean_ = X.mean(axis=0)
        self.input_std_ = X.std(axis=0)
        self.input_std_[self.input_std_ == 0] = 1.0
        X_std = (X - self.input_mean_) / self.input_std_

        # Standardize output
        self.output_mean_ = float(y.mean())
        self.output_std_ = float(y.std())
        if self.output_std_ == 0:
            self.output_std_ = 1.0
        y_std = (y - self.output_mean_) / self.output_std_

        # Generate polynomial features
        self.powers_ = self._generate_powers(self.n_features_in_, self.degree)
        features = self._polynomial_features(X_std)

        # Solve least squares. With highly correlated input channels the
        # polynomial feature matrix is near rank-deficient; explicitly
        # truncating singular values below RCOND * s_max discards the
        # noise-dominated directions, which keeps coefficients (and
        # predictions off the data manifold) stable across platforms and
        # BLAS implementations at negligible accuracy cost.
        self.coef_, _, _, _ = np.linalg.lstsq(features, y_std, rcond=self.RCOND)

        return self

    def predict(self, X):
        """Apply the fitted SBAF to new data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input brightness temperatures. For a single-feature model a 1D
            array of shape (n_samples,) is also accepted. A multifeature
            model requires 2D input, also for a single sample
            (shape ``(1, n_features)``).

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Adjusted brightness temperatures.

        Raises
        ------
        ValueError
            If `X` is not 1D or 2D, if `X` is 1D for a multifeature model,
            or if the number of features differs from ``n_features_in_``.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            if self.n_features_in_ != 1:
                raise ValueError(
                    f"Expected 2D input of shape (n_samples, "
                    f"{self.n_features_in_}), got 1D input of shape "
                    f"{X.shape}. 1D input is only supported for "
                    f"single-feature models; use X.reshape(1, -1) for a "
                    f"single sample."
                )
            X = X.reshape(-1, 1)
        elif X.ndim != 2:
            raise ValueError(
                f"Expected 1D or 2D input, got {X.ndim}D input of shape "
                f"{X.shape}."
            )
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but SBAF was fitted with "
                f"{self.n_features_in_} features."
            )

        X_std = (X - self.input_mean_) / self.input_std_
        features = self._polynomial_features(X_std)
        y_std = features @ self.coef_

        return y_std * self.output_std_ + self.output_mean_

    def score(self, X, y):
        """Return R² score of the prediction.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input brightness temperatures.
        y : array-like of shape (n_samples,)
            True target brightness temperatures.

        Returns
        -------
        r2 : float
            Coefficient of determination.
        """
        y = np.asarray(y, dtype=np.float64)
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return 1.0 - ss_res / ss_tot

    def save(self, path):
        """Save fitted SBAF to a JSON file.

        Parameters
        ----------
        path : str
            Output file path.
        """
        data = {
            "degree": self.degree,
            "coef": self.coef_.tolist(),
            "powers": self.powers_.tolist(),
            "input_mean": self.input_mean_.tolist(),
            "input_std": self.input_std_.tolist(),
            "output_mean": self.output_mean_,
            "output_std": self.output_std_,
            "n_features_in": self.n_features_in_,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        """Load a fitted SBAF from a JSON file.

        Parameters
        ----------
        path : str
            Path to JSON file previously saved with ``save``.

        Returns
        -------
        sbaf : SBAF
            Fitted SBAF instance.
        """
        with open(path) as f:
            data = json.load(f)

        sbaf = cls(degree=data["degree"])
        sbaf.coef_ = np.array(data["coef"])
        sbaf.powers_ = np.array(data["powers"])
        sbaf.input_mean_ = np.array(data["input_mean"])
        sbaf.input_std_ = np.array(data["input_std"])
        sbaf.output_mean_ = data["output_mean"]
        sbaf.output_std_ = data["output_std"]
        sbaf.n_features_in_ = data["n_features_in"]

        return sbaf

    @staticmethod
    def _generate_powers(n_features, degree):
        """Generate monomial exponent matrix.

        Parameters
        ----------
        n_features : int
            Number of input variables.
        degree : int
            Maximum total degree.

        Returns
        -------
        powers : ndarray of shape (n_terms, n_features)
            Each row contains the exponents for one monomial,
            sorted by total degree.
        """
        powers = np.array([
            exponents
            for exponents in itertools_product(range(degree + 1), repeat=n_features)
            if sum(exponents) <= degree
        ])
        # Sort by total degree
        total_degrees = powers.sum(axis=1)
        powers = powers[total_degrees.argsort()]
        return powers

    def _polynomial_features(self, X):
        """Compute polynomial feature matrix.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Standardized input data.

        Returns
        -------
        features : ndarray of shape (n_samples, n_terms)
            Polynomial feature matrix.
        """
        # Looping over terms/features beats full broadcasting here: n_terms
        # and n_features are small, and skipping zero exponents avoids
        # materializing an (n_samples, n_terms, n_features) intermediate.
        n_samples = X.shape[0]
        n_terms = self.powers_.shape[0]
        features = np.ones((n_samples, n_terms))

        for j, exponents in enumerate(self.powers_):
            for k, exp in enumerate(exponents):
                if exp == 1:
                    features[:, j] *= X[:, k]
                elif exp != 0:
                    features[:, j] *= X[:, k] ** exp

        return features
