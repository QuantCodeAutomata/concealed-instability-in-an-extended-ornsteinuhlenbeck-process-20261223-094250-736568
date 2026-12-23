# Guide for coding agents and contributors

Replication of Fortuna and Szwabiński (2026), "Concealed instability in an extended
Ornstein–Uhlenbeck process", arXiv:2612.37585v1.

## Layout

- `src/`: flat library modules; `config.py` holds every parameter.
- `exp/`: experiment scripts `exp1`–`exp6`.
- `data/generate_synthetic.py`: the only source of random noise.
- `tests/`: pytest tests for `src/` and `exp/`.
- `results/`: aggregate tables, PNG figures and `RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
python -m pytest
python -m pytest -m "not market_data"   # same set: no test needs market data
python -m exp.exp1                      # likewise exp2 ... exp6
./reproduce.sh
```

The default experiment configuration is the full one.

## Conventions

- Parameters only in `src/config.py`, each with meaning, unit and source.
- Random numbers only through `data/generate_synthetic.py`, with fixed seeds.
- Tests use synthetic inputs and write to temporary directories.
- No market data or API keys are used; never commit secrets or `.env`.
- `results/` holds no time series: rows are parameter settings or metrics.
- A rerun overwrites the tables and figures in `results/`; check the numbers and
  verdicts in `results/RESULTS.md` against them and update it by hand.
