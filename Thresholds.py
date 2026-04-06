import math
from scipy.optimize import brentq, minimize_scalar

# ----------------------------
# Threshold computations for the family
#
#   R_{a,M,delta}(t) = M + delta (sin(2*pi*t) + a*sin(6*pi*t)),
#   a >= 0, a != 1/9, delta > 0.
#
# This script treats BOTH regimes:
#   0 <= a < 1/9   and   a > 1/9
#
# with the same code by using piecewise formulas for:
#   c(a), mu(a), lambda(a).
#
# The degenerate value a = 1/9 is excluded because then kappa_R = 0.
# ----------------------------


def check_a(a):
    """Validate the parameter a."""
    if a < 0.0:
        raise ValueError("This script is written for a >= 0.")
    if math.isclose(a, 1.0 / 9.0, rel_tol=0.0, abs_tol=1e-15):
        raise ValueError("The value a = 1/9 is degenerate: kappa_R = 0.")


def c(a):
    """
    Return c(a) = max f_a = -min f_a for
        f_a(t) = sin(2*pi*t) + a*sin(6*pi*t).

    For 0 <= a < 1/9:
        c(a) = 1 - a

    For a > 1/9:
        c(a) = (1+3a)^(3/2) / (3*sqrt(3a))
    """
    check_a(a)
    if a < 1.0 / 9.0:
        return 1.0 - a
    return (1.0 + 3.0 * a) ** 1.5 / (3.0 * math.sqrt(3.0 * a))


def mu(a):
    """
    Return mu(a) such that
        ||ddot R|| = 4*pi^2*delta*mu(a).

    For 0 <= a <= 1/81:
        mu(a) = 1 - 9a

    For a > 1/81:
        mu(a) = (1+27a)^(3/2) / (9*sqrt(3a))
    """
    check_a(a)
    if a <= 1.0 / 81.0:
        return 1.0 - 9.0 * a
    return (1.0 + 27.0 * a) ** 1.5 / (9.0 * math.sqrt(3.0 * a))


def lam(a):
    """
    Return lambda(a) such that
        kappa_R = 8*pi^2*delta^2*(m + c(a))*lambda(a).

    For 0 <= a < 1/9:
        lambda(a) = 1 - 9a

    For a > 1/9:
        lambda(a) = (9a-1)*sqrt((1+3a)/(3a))
    """
    check_a(a)
    if a < 1.0 / 9.0:
        return 1.0 - 9.0 * a
    return (9.0 * a - 1.0) * math.sqrt((1.0 + 3.0 * a) / (3.0 * a))


def m_R(a):
    """
    Basic threshold for membership in the class R.

    Since sigma = (m - c(a)) / (2*pi*(1+3a)),
    the condition sigma > 2 is equivalent to
        m > c(a) + 4*pi*(1+3a).
    """
    return c(a) + 4.0 * math.pi * (1.0 + 3.0 * a)


def sigma(a, m):
    """
    Return sigma = underline{R} / ||dot R|| for the normalized parameter m=M/delta.
    """
    return (m - c(a)) / (2.0 * math.pi * (1.0 + 3.0 * a))


def kappa_R(a, m):
    """
    Return kappa_R / delta^2.
    """
    return 8.0 * math.pi**2 * (m + c(a)) * lam(a)


def BM(a, m):
    """
    Return the reduced Bangert-Mather expression.

    The threshold equation is BM(a,m) = 1.
    Admissibility holds when BM(a,m) < 1.
    """
    sig = sigma(a, m)
    kap = kappa_R(a, m)
    v = m + c(a)

    # Right-hand side of the Bangert-Mather threshold, already reduced by delta^2.
    rhs = (v * sig / (2.0 * m)) * (8.0 * v * v / (sig - 2.0) ** 3)

    return rhs / kap


def LM(a, m, omega):
    """
    Return the pointwise expression inside the omega-infimum in criterion (1.4).
    """
    u = m - c(a)
    v = m + c(a)
    mu_a = mu(a)
    kap = kappa_R(a, m)

    # Reduced coefficient b_low / delta^2.
    b = ((2.0 * u / (omega + 1.0) - 2.0 * math.pi * (1.0 + 3.0 * a)) ** 2) / (
        omega + 1.0
    )

    # Reduced coefficient H_up / delta^2.
    H = (
        8.0 * math.pi**2 * (1.0 + 3.0 * a) ** 2
        + 16.0 * math.pi**2 * mu_a * v / (omega - 1.0)
        + 16.0 * math.pi * (1.0 + 3.0 * a) * v / (omega - 1.0) ** 2
        + 8.0 * v * v / (omega - 1.0) ** 3
    )

    # Right-hand side of (1.4), reduced by delta^2.
    rhs = (v * (omega + 1.0) / (2.0 * m)) * (
        8.0 * v * v / (omega - 1.0) ** 3 - 2.0 * b * b / H
    )

    return rhs / kap


def LM_inf(a, m):
    """
    Return the infimum over omega appearing in criterion (1.4).

    The threshold equation is LM_inf(a,m) = 1,
    and admissibility holds when LM_inf(a,m) < 1.
    """
    sig = sigma(a, m)

    # The admissible omega-interval is (1, sigma-1).
    lo = 1.0 + 1e-10
    hi = sig - 1.0 - 1e-10

    if hi <= lo:
        return float("inf")

    result = minimize_scalar(
        lambda omega: LM(a, m, omega),
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return result.fun


def find_threshold(expr, a):
    """
    Solve expr(a,m)=1 for the smallest admissible m.

    We start just above m_R(a), enlarge the search interval until expr(a,m) < 1,
    and then apply Brent's method.
    """
    m_lo = m_R(a) + 1e-8
    m_hi = max(2.0 * m_lo, m_lo + 10.0)

    while expr(a, m_hi) > 1.0:
        m_hi *= 1.5

    return brentq(
        lambda mm: expr(a, mm) - 1.0,
        m_lo,
        m_hi,
        xtol=1e-14,
        rtol=1e-14,
    )


if __name__ == "__main__":
    # Sample values on both sides of a = 1/9.
    a_values = [0.0, 0.05, 0.10, 0.11, 0.111, 0.112, 0.12, 0.5, 1.0, 10.0, 100.0]

    print("a, m_R, m_BM, m_LM, m_BM-m_LM")
    for a in a_values:
        mR = m_R(a)
        mBM = find_threshold(BM, a)
        mLM = find_threshold(LM_inf, a)
        print(f"{a:.12g}, {mR:.12f}, {mBM:.12f}, {mLM:.12f}, {mBM - mLM:.12f}")
