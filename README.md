# Concealed instability in an extended Ornstein–Uhlenbeck process

Replication of **"Concealed instability in an extended Ornstein–Uhlenbeck process"**
by Kamil Fortuna and Janusz Szwabiński (2026), arXiv:2612.37585v1.

The paper studies dx = c (b − x) dt + sigma dW with a reversion rate c of either
sign, and shows that an unstable process (c < 0) can look less risky than a stable
one for a finite time, under both absolute mean displacement and variance.

Findings and deviations are in [results/RESULTS.md](results/RESULTS.md).

## Setup

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

No market data or API keys are needed: all data are simulated.

## Run

```bash
./reproduce.sh            # install requirements, run tests and all experiments
python -m pytest          # tests only
python -m exp.exp1        # moments and Monte Carlo validation
python -m exp.exp2        # Figure 1, Euler–Maruyama trajectories
python -m exp.exp3        # Theorem 1, Figure 2(a)-(b)
python -m exp.exp4        # Theorems 2 and 3, Figure 2(c)-(d)
python -m exp.exp5        # Figure 3
python -m exp.exp6        # asymptotic dispersion, eq. (24)
```

The default configuration is the full one; each experiment takes under a minute
and well under 1 GiB of memory. Outputs are written to `results/`.

## Layout

| Path | Content |
|---|---|
| `src/config.py` | all parameters, with units and sources |
| `src/ou_process.py` | closed-form moments and dispersion |
| `src/schemes.py` | exact and Euler–Maruyama simulation |
| `src/concealment.py` | bounds and crossing times of Theorems 1–3 |
| `src/reporting.py` | tables, figures and verdicts |
| `data/generate_synthetic.py` | seeded noise |
| `exp/` | one script per experiment |
| `tests/` | unit and experiment tests |
| `results/` | metric tables, figures and `RESULTS.md` |
