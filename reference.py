"""Two-cell linear travel-time toy problem. All calculations use SI units."""
from math import sqrt


def condition(rows, residuals, prior_sd=1e-5, noise_sd=1e-8):
    """Independent Gaussian time errors and isotropic Gaussian slowness prior.

    Each row contains the two path lengths in metres. Residual times are
    measured relative to a homogeneous reference. Returns mean (s/m) and
    covariance (s^2/m^2) of slowness perturbations.
    """
    if len(rows) != len(residuals) or min(prior_sd, noise_sd) <= 0:
        raise ValueError("Check measurement count and standard deviations")
    m = [0.0, 0.0]
    cov = [[prior_sd**2, 0.0], [0.0, prior_sd**2]]
    for (a, b), y in zip(rows, residuals):
        v = [r[0] * a + r[1] * b for r in cov]
        variance = a * v[0] + b * v[1] + noise_sd**2
        residual = y - a * m[0] - b * m[1]
        m = [m[i] + v[i] * residual / variance for i in range(2)]
        cov = [[cov[i][j] - v[i] * v[j] / variance for j in range(2)]
               for i in range(2)]
    return m, cov


def contrast_sd(cov):
    """Posterior standard deviation of s1 - s2 in seconds per metre."""
    return sqrt(cov[0][0] + cov[1][1] - 2 * cov[0][1])


if __name__ == "__main__":
    for rows in ([], [(0.01, 0.01)], [(0.01, 0.01), (0.015, 0.005)]):
        _, cov = condition(rows, [0.0] * len(rows))
        print(f"{len(rows)} paths: contrast SD = {contrast_sd(cov)*1e6:.4f} us/m")
