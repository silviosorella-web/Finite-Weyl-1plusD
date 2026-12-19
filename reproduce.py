"""Reproduce the numerical results for Compact modular seeds."""
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, differential_evolution

DATA = Path(__file__).resolve().parent / "data"
WIDTHS = (0.1, 0.01, 0.001, 0.0001, 1e-6, 1e-8)
DEGREES = (9, 63, 511, 1023, 2047, 4095, 8191)
SIX = np.array([1.2, -0.3, 0.1])
ROOT2 = math.sqrt(2)


def bump_quadrature(order=96):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    x = (nodes + 1) / 2
    weights = weights / 2 * np.exp(-2 / (x * (1 - x)))
    norm = weights.sum()
    return x, weights / norm, norm


def fejer(degree):
    k = np.arange((degree + 1) // 2)
    m = 2 * k + 1
    weights = (-1.0)**k * (1 - m / (degree + 1)) / m
    return weights / weights.sum()


def kernel(width, count, quadrature, shift=0):
    x, weights, _ = quadrature
    z = 2 * np.pi * width * (x + shift)
    u = -np.dot(weights, np.expm1(-z))
    v = np.dot(weights, np.expm1(z))
    difference = 4 * np.dot(weights, np.sinh(z / 2)**2)
    ru, rv = np.sqrt(u), np.sqrt(v)
    inverse_difference = difference / (ru * rv * (ru + rv))
    m = np.arange(1.0, 2 * count, 2)
    for start in range(0, count, 256):
        rows = slice(start, start + 256)
        i, j = m[rows, None], m[None, :]
        extra = j**2 - i**2
        negative = 2 * ((i - j) / ru + j * inverse_difference)**2 + extra
        positive = 2 * (i / ru + j / rv)**2 + extra
        yield rows, np.exp(-np.pi * negative / 4) + np.exp(-np.pi * positive / 4)


def chsh(width, coefficients, quadrature, shift=0):
    return ROOT2 * math.fsum(
        np.sum(coefficients[rows, None] * matrix * coefficients[None, :])
        for rows, matrix in kernel(width, len(coefficients), quadrature, shift)
    )


def normalized(coefficients):
    # Odd polynomial in t=cos(x). Evaluate its extrema on [-1, 1].
    polynomial = np.polynomial.Chebyshev(
        np.ravel(np.column_stack((np.zeros_like(coefficients), coefficients)))
    ).convert(kind=np.polynomial.Polynomial)
    roots = polynomial.deriv().roots()
    inside = roots.real[(np.abs(roots.imag) < 1e-10) & (np.abs(roots.real) < 1)]
    norm = np.max(np.abs(polynomial(np.r_[-1, inside, 1])))
    return coefficients / norm


def optimization(quadrature):
    def coefficients(angles):
        theta = angles[0]
        if len(angles) == 1:
            return normalized(np.array([np.cos(theta), np.sin(theta)]))
        phi = angles[1]
        return normalized(np.array([
            np.cos(theta), np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi)
        ]))

    for count in (2, 3):
        bounds = [(0, np.pi)] * (count - 1)
        if count == 3:
            bounds[1] = (0, 2 * np.pi)

        def negative_norm(angles):
            c = coefficients(angles)
            return -np.dot(c, c)

        optimum = differential_evolution(negative_norm, bounds, seed=168, tol=1e-11)
        yield f"{count} harmonics: sum of squared coefficients", -optimum.fun
        yield f"{count} harmonics: spectral CHSH limit", -ROOT2 * optimum.fun

    # Scan widths on a logarithmic grid, then optimize width and direction.
    angles = np.linspace(0, np.pi, 4097)
    directions = np.array([coefficients([angle]) for angle in angles])
    best = (-np.inf, None, None)
    for log_width in np.linspace(-5, 0, 401):
        matrix = next(kernel(10**log_width, 2, quadrature))[1]
        values = ROOT2 * np.einsum("ai,ij,aj->a", directions, matrix, directions)
        index = np.argmax(values)
        if values[index] > best[0]:
            best = (values[index], angles[index], log_width)
    _, theta, log_width = best

    def negative_chsh(parameters):
        angle, log_a = parameters
        return -chsh(10**log_a, coefficients([angle]), quadrature)

    angular_step = angles[1] - angles[0]
    refined = differential_evolution(
        negative_chsh,
        [(max(0, theta-angular_step), min(np.pi, theta+angular_step)),
         (max(-5, log_width-0.0125), min(0, log_width+0.0125))],
        seed=168, tol=1e-11,
    )
    yield "Two-harmonic scan: CHSH maximum", -refined.fun
    yield "Two-harmonic scan: width at maximum", 10**refined.x[1]


def appendix(transverse_dimensions, order=96, step=0.2):
    x, wx = np.polynomial.legendre.leggauss(order)
    positive = (x + 1) / 2
    frequency = np.r_[-positive[::-1], positive]
    weights = np.r_[wx[::-1], wx] / 2
    k_grid = np.linspace(-6, 6, round(12 / step) + 1)
    shape = (-1,) + (1,) * transverse_dimensions
    z = frequency.reshape(shape)
    omega = 0.05 * z

    coordinates = np.meshgrid(*([k_grid] * transverse_dimensions), indexing="ij", sparse=True)
    bump = np.zeros_like(z)
    positive_z = z > 0
    bump[positive_z] = np.exp(-1 / (z[positive_z] * (1 - z[positive_z])))
    seed = bump * np.exp(
        -sum((k - .7 * z)**2 for k in coordinates) + 3j * z * sum(coordinates)
    )
    seed *= np.sqrt(weights.reshape(shape) * step**transverse_dimensions)
    seed /= np.sqrt(np.sum(np.abs(seed)**2))
    reflected = seed[(slice(None, None, -1),) * seed.ndim].conj()
    right = np.exp(np.pi * omega) * reflected
    left = np.exp(-np.pi * omega) * reflected
    mu_plus = np.sum(np.abs(right)**2)
    mu_minus = np.sum(np.abs(left)**2)
    u, v = 1 - mu_plus, mu_minus - 1
    a, b = np.sqrt(u), np.sqrt(v)
    vectors = np.array([(seed + right) / a, 1j * (seed - right) / a,
                        (seed + left) / b, -1j * (seed - left) / b]).reshape(4, -1)
    gram = vectors.conj() @ vectors.T
    nu_a, nu_b, cross = 2/u - 1, 2/v + 1, 2/(a*b)
    expected = np.array([[nu_a, 1j, cross, 0], [-1j, nu_a, 0, -cross],
                         [cross, 0, nu_b, 1j], [0, -cross, -1j, nu_b]])
    np.testing.assert_allclose(gram, expected, rtol=0, atol=1e-10)
    return mu_plus, mu_minus, gram


def csv_data(name, headers, rows):
    with (DATA / name).open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    DATA.mkdir(exist_ok=True)
    quadrature = bump_quadrature()
    x, weights, norm = quadrature
    coefficients = [SIX, *(fejer(degree) for degree in DEGREES)]
    rows = [[f"{width:g}", *(f"{chsh(width, c, quadrature):.10f}" for c in coefficients)]
            for width in WIDTHS]
    rows.append(["spectral limit", *(f"{ROOT2*np.dot(c,c):.10f}" for c in coefficients)])
    csv_data("table-1.csv", ["a", "six Weyl operators per axis", *DEGREES], rows)

    checks = [
        ("bump normalization", 1/np.sqrt(norm)),
        ("bump centered second moment", np.dot(weights, (x-.5)**2)),
        ("shifted seed, a=0.001, degree 511", chsh(.001, fejer(511), quadrature, shift=1)),
        ("degree 8191: deficit at a=1e-6 from spectral limit",
         float(rows[-1][-1]) - float(rows[-3][-1])),
        ("Fejer asymptotic coefficient", 8*ROOT2/np.pi**2),
    ]
    for name, c in [("six Weyl operators", SIX), ("degree 9", fejer(9)), ("degree 63", fejer(63))]:
        checks.append((name + ": CHSH=2 crossover", brentq(
            lambda a: chsh(a, c, quadrature)-2, .001, .2
        )))
    for length in (256, 512, 1024, 2048, 4096):
        c = fejer(2*length-1)
        deficit = ROOT2*(2-np.dot(c,c))
        checks.extend([
            (f"L={length}: spectral deficit", deficit),
            (f"L={length}: deficit / (log L / L)", deficit*length/np.log(length)),
        ])
    checks.extend(optimization(quadrature))
    csv_data("numerical-checks.csv", ["quantity", "value"], ((k, f"{v:.10f}") for k,v in checks))

    rows = []
    names = ("f", "f_prime", "g", "g_prime")
    for transverse in (1, 2):
        dimension = f"{transverse+1}+1"
        plus, minus, gram = appendix(transverse)
        rows.extend([(dimension, "mu_plus", f"{plus:.10f}", "0"),
                     (dimension, "mu_minus", f"{minus:.10f}", "0")])
        for i, first in enumerate(names):
            for j, second in enumerate(names):
                z = gram[i, j]
                rows.append((dimension, f"<{first}|{second}>",
                             f"{z.real+0.0:.10f}" if abs(z.real) >= 5e-11 else "0",
                             f"{z.imag+0.0:.10f}" if abs(z.imag) >= 5e-11 else "0"))
    csv_data("appendix.csv", ["dimension", "quantity", "real", "imaginary"], rows)


if __name__ == "__main__":
    main()
