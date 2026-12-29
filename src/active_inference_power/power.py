"""Analytic statistical power for the active-inference multiple-testing package.

Closed-form power calculations for the canonical z- and t-tests plus the
Genovese-Wasserman asymptotic average power of the Benjamini-Hochberg procedure.
The calculations are deterministic and use only the standard library, NumPy
and SciPy. There is no Monte-Carlo estimation in this module.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtri_exp
from scipy.stats import nct, norm
from scipy.stats import t as t_dist


def _check_alpha(alpha: float) -> None:
    """Validate that a significance level lies strictly inside ``(0, 1)``.

    Args:
        alpha: Nominal significance level.

    Raises:
        ValueError: If ``alpha`` is not in the open interval ``(0, 1)``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")


def _check_sided(sided: int) -> None:
    """Validate a test sidedness argument.

    Args:
        sided: Number of tails; must be ``1`` or ``2``.

    Raises:
        ValueError: If ``sided`` is neither ``1`` nor ``2``.
    """
    if sided not in (1, 2):
        raise ValueError(f"sided must be 1 or 2, got {sided!r}")


def _nct_tail(x: float, df: int, ncp: float, upper: bool) -> float:
    """Noncentral-t tail probability with a stable large-``ncp`` fallback.

    ``scipy.stats.nct`` returns ``nan`` for large non-centrality parameters
    (the series it sums overflows). In that regime the noncentral t is
    accurately described by its normal approximation, so we fall back to the
    standard first-order approximation of the noncentral-t CDF, which keeps the
    power monotone in ``n`` rather than collapsing to ``nan``.

    Args:
        x: Evaluation point (a t critical value).
        df: Degrees of freedom (positive).
        ncp: Non-centrality parameter.
        upper: If ``True`` return ``P(T > x)``, else ``P(T <= x)``.

    Returns:
        The requested tail probability in ``[0, 1]``.
    """
    val = float(nct.sf(x, df, ncp)) if upper else float(nct.cdf(x, df, ncp))
    if not np.isnan(val):
        return val
    # First-order normal approximation to the noncentral-t CDF.
    z = (x * (1.0 - 1.0 / (4.0 * df)) - ncp) / np.sqrt(1.0 + x * x / (2.0 * df))
    return float(norm.sf(z)) if upper else float(norm.cdf(z))


def cohens_d(mean_diff: float, sd: float) -> float:
    """Standardized mean difference (Cohen's *d*).

    Args:
        mean_diff: Difference in means (raw units).
        sd: Pooled/population standard deviation. Must be strictly positive.

    Returns:
        The effect size ``mean_diff / sd``.

    Raises:
        ValueError: If ``sd <= 0``.
    """
    if sd <= 0:
        raise ValueError(f"sd must be strictly positive, got {sd!r}")
    return float(mean_diff) / float(sd)


def z_test_power(ncp: float, alpha: float, sided: int = 1) -> float:
    """Power of a z-test with a known non-centrality parameter.

    The non-centrality parameter for a one-sample z-test is ``ncp = sqrt(n) * d``.

    Args:
        ncp: Non-centrality parameter (mean of the test statistic under H1).
        alpha: Nominal significance level in ``(0, 1)``.
        sided: ``1`` for a one-sided (upper-tail) test, ``2`` for two-sided.

    Returns:
        The probability of rejecting H0, a value in ``[0, 1]``.

    Raises:
        ValueError: If ``alpha`` is outside ``(0, 1)`` or ``sided`` is invalid.
    """
    _check_alpha(alpha)
    _check_sided(sided)
    if sided == 1:
        z_crit = norm.ppf(1.0 - alpha)
        return float(norm.sf(z_crit - ncp))
    z_crit = norm.ppf(1.0 - alpha / 2.0)
    lower = norm.cdf(-z_crit - ncp)
    upper = norm.sf(z_crit - ncp)
    return float(lower + upper)


def t_test_power(
    d: float,
    n: int,
    alpha: float,
    sided: int = 2,
    two_sample: bool = False,
) -> float:
    """Power of a Student t-test via the non-central t distribution.

    Args:
        d: Cohen's *d* effect size.
        n: Per-group sample size (``two_sample=True``) or total sample size
            (``two_sample=False``). Must be at least 2.
        alpha: Nominal significance level in ``(0, 1)``.
        sided: ``1`` for one-sided (upper-tail), ``2`` for two-sided.
        two_sample: If ``True``, equal-size two-sample test with
            ``ncp = d * sqrt(n / 2)`` and ``df = 2n - 2``. If ``False``,
            one-sample test with ``ncp = d * sqrt(n)`` and ``df = n - 1``.

    Returns:
        The probability of rejecting H0, a value in ``[0, 1]``.

    Raises:
        ValueError: If ``n < 2``, ``alpha`` is outside ``(0, 1)``, or ``sided``
            is invalid.
    """
    _check_alpha(alpha)
    _check_sided(sided)
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n!r}")
    if two_sample:
        ncp = d * np.sqrt(n / 2.0)
        df = 2 * n - 2
    else:
        ncp = d * np.sqrt(n)
        df = n - 1
    if sided == 1:
        t_crit = t_dist.ppf(1.0 - alpha, df)
        return _nct_tail(t_crit, df, ncp, upper=True)
    t_crit = t_dist.ppf(1.0 - alpha / 2.0, df)
    upper = _nct_tail(t_crit, df, ncp, upper=True)
    lower = _nct_tail(-t_crit, df, ncp, upper=False)
    return upper + lower


def required_sample_size(
    d: float,
    power_target: float,
    alpha: float,
    sided: int = 2,
    two_sample: bool = False,
    n_max: int = 100000,
) -> int:
    """Smallest sample size achieving a target power for a t-test.

    Exploits monotonicity of t-test power in ``n`` (for ``d > 0``) via a binary
    search over ``[2, n_max]``.

    Args:
        d: Cohen's *d* effect size.
        power_target: Desired power in ``(0, 1)``.
        alpha: Nominal significance level in ``(0, 1)``.
        sided: ``1`` for one-sided, ``2`` for two-sided.
        two_sample: See :func:`t_test_power`. ``n`` is per-group when ``True``.
        n_max: Largest sample size to consider.

    Returns:
        The smallest integer ``n >= 2`` whose power is at least ``power_target``.

    Raises:
        ValueError: If ``power_target`` is outside ``(0, 1)``, ``alpha`` is
            outside ``(0, 1)``, ``sided`` is invalid, ``n_max < 2``, or the
            target power is unreachable at ``n = n_max``.
    """
    _check_alpha(alpha)
    _check_sided(sided)
    if not (0.0 < power_target < 1.0):
        raise ValueError(f"power_target must be in (0, 1), got {power_target!r}")
    if n_max < 2:
        raise ValueError(f"n_max must be at least 2, got {n_max!r}")

    def power_at(n: int) -> float:
        return t_test_power(d, n, alpha, sided=sided, two_sample=two_sample)

    if power_at(n_max) < power_target:
        raise ValueError(
            f"power_target={power_target!r} unreachable by n_max={n_max!r} for d={d!r}"
        )
    lo, hi = 2, n_max
    while lo < hi:
        mid = (lo + hi) // 2
        if power_at(mid) >= power_target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _log_tail_ratio(z: float, shift: float, sided: int, log_t: float) -> float:
    """Return log(G(t)/t) at the Gaussian cutoff z, where t = sided * Phi(-z)."""
    if shift <= 1.0 / (1.0 + abs(z)):
        # For nearly equal tails, subtracting log CDFs loses the signal.
        # Integrate the change in G(t)/t from zero shift. Here |z*u| <= 1
        # and phi(z+u)/phi(z-u) = exp(-2*z*u) for the two-sided correction.
        def derivative(u: float) -> float:
            density = math.exp(-0.5 * (z - u) ** 2 - log_t) / math.sqrt(2.0 * math.pi)
            return density if sided == 1 else -density * math.expm1(-2.0 * z * u)

        return math.log1p(quad(derivative, 0.0, shift)[0])

    log_g = log_ndtr(shift - z)
    if sided == 2:
        log_g = np.logaddexp(log_g, log_ndtr(-shift - z))
    return float(log_g - log_t)


def average_power_bh(
    effect: float,
    pi0: float,
    alpha: float,
    sided: int = 1,
) -> float:
    """Genovese-Wasserman asymptotic average power of Benjamini-Hochberg.

    Under independence, the BH rejection threshold converges to the largest
    fixed point ``t*`` in ``[0, alpha]`` of

        ``t = alpha * (pi0 * t + (1 - pi0) * G(t))``

    where null p-values are uniform and ``G`` is the alternative p-value CDF.
    Power is zero with no alternatives, no shift, or a negative shift in
    an upper-tail test. Two-sided power depends on the absolute shift.

    Args:
        effect: Mean shift of the alternative z-statistics (must be finite).
        pi0: Proportion of true nulls, in ``[0, 1]``.
        alpha: Nominal FDR level in ``(0, 1)``.
        sided: ``1`` (upper-tail) or ``2`` (two-sided) alternative CDF.

    Returns:
        The asymptotic average power ``G(t*)``, a value in ``[0, 1]``.

    Raises:
        ValueError: If ``effect`` is non-finite, ``pi0`` is outside ``[0, 1]``,
            ``alpha`` is outside ``(0, 1)``, or ``sided`` is invalid.
    """
    _check_alpha(alpha)
    _check_sided(sided)
    if not (0.0 <= pi0 <= 1.0):
        raise ValueError(f"pi0 must be in [0, 1], got {pi0!r}")
    if not math.isfinite(effect):
        raise ValueError(f"effect must be finite, got {effect!r}")
    shift = abs(effect) if sided == 2 else effect
    if pi0 == 1.0 or shift <= 0.0:
        return 0.0

    # At a positive crossing, power / t = 1 + (1-alpha)/(alpha*(1-pi0)).
    # G(t)/t decreases strictly from infinity to one for a positive shift
    # (the normal and folded normal likelihood ratios increase with z).
    # Solve for log power to exclude the zero root and retain tiny thresholds.
    log_excess = math.log1p(-alpha) - math.log(alpha) - math.log1p(-pi0)
    log_ratio = float(np.logaddexp(0.0, log_excess))

    def gap(log_power: float) -> float:
        log_t = log_power - log_ratio
        z = -float(ndtri_exp(log_t - math.log(sided)))
        return _log_tail_ratio(z, shift, sided, log_t) - log_ratio

    # Half the smallest positive float is the rounding boundary for power.
    lower = math.log(math.ulp(0.0)) - math.log(2.0)
    if gap(lower) <= 0.0:
        return 0.0
    if gap(0.0) >= 0.0:
        return 1.0
    return math.exp(brentq(gap, lower, 0.0, xtol=1e-14))
