# Finite Weyl 1 plus D

Numerical data and reproducibility code for *Compact modular seeds and finite Weyl polynomials: a dimension-independent approach to Tsirelson's bound in the wedge vacuum*.

Run with Python 3.11 or later:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

The script regenerates these files:

- `data/table-1.csv` contains the CHSH values for compact bump seeds, including the spectral limits. The numeric column headings are Fejér degrees.
- `data/numerical-checks.csv` reports the bump moments, CHSH crossover widths, displaced seed, Fejér deficits, and searches over two and three harmonics.
- `data/appendix.csv` contains both modular moments and the full complex Gram matrix for the nonfactorized seed in each dimension.

This is a standalone implementation of the calculations in the manuscript. The two-harmonic search refines the coefficient direction after scanning a logarithmic grid of widths. It gives an estimated maximum of 1.94301, compared with 1.94281 reported for the manuscript's scan. Both occur at the lower width endpoint and give the same conclusion about the CHSH threshold.
