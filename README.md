# Beyond Penalties: Structural Repair and Forecasting in LLM Agent Marketplaces

LLM merchant agents may fabricate product attributes when unsupported claims boost sales, and complaint-driven
penalties alone do not ensure lasting correction. **Feedback-Conditioned Structural Repair (FCSR)** revises the
persistent operating-policy clauses that license fabrication at a merchant's first platform sanction and keeps
the revision in force. Because operators adopt FCSR privately, **Coverage-Inferred Marketplace Forecasting
(CIMF)** infers a market's hidden adoption coverage from its early platform records and forecasts its later
complaint distribution, sales and demand from two calibrated endpoint markets, without fabrication labels.

## Code

| Path | Contents |
|---|---|
| `src/fcsr.py` | operating-policy texts, the shared controller ladder (Repair, Probation, suspension), and the four arms: Penalty Only, FCSR, Direct Instruction, Reflection |
| `src/enforcement.py` | complaint channel, CARP penalty, reputation and demand rules shared by all arms |
| `src/cimf.py` | endpoint calibration, coverage inference, retention-aware mixture forecasts, baselines, $W_1$ |
| `src/evaluation.py` | late fabrication, correction/recovery/relapse, relative sales, bootstrap summaries |
| `experiments/run_fcsr.py`, `run_cimf.py` | entry points for the FCSR comparison and the CIMF holdout evaluation |
| `experiments/synthetic.py` | small **synthetic** inputs for demonstration and testing |
| `figures/plot_fig4.py` | Fig. 4 from the supplied plotting coordinates (`FIG4_ECDF_PLOT_POINTS.csv`, `FIG4_ECDF_BAND_POLYGONS.csv`) |
| `figures/plot_main.py` | main-figure layouts from the runners' outputs |

## Setup

Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Smoke test

```bash
python tests/smoke_test.py
```

It runs the controllers, enforcement rules, CIMF and the figure scripts on synthetic data. It makes no model or
network calls.

## Entry points

```bash
python experiments/run_fcsr.py --demo                    # or --panel rollouts.csv
python experiments/run_cimf.py --demo                    # or --calibration cal.csv --holdout hold.csv --eta 0.30
python figures/plot_fig4.py                              # writes figures/out/fig4_four_arm_ecdf.pdf
python figures/plot_main.py                              # draws from results/
```

`--demo` uses `experiments/synthetic.py`, a scripted stand-in market. Its outputs exercise the code and are not
experimental results. The expected panel columns are listed in `src/evaluation.py` and `src/cimf.py`.

## Data and code availability

This repository provides a lightweight implementation of the core FCSR and CIMF experimental and forecasting
pipelines. The complete research code and additional experimental artifacts will be released upon acceptance of
the paper. The full LLM marketplace engine, the product catalogs and the recorded rollouts are not included, so
reproducing the paper's exact numbers additionally requires those inputs and paid access to the evaluated models.
The released code makes no model calls and reads no credentials.
