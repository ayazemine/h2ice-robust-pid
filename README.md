# Scenario-based robust tuning of PID-type idle-speed controllers for a lean-burn hydrogen engine

Code and data accompanying the article *Scenario-based robust tuning of PID, two-degree-of-freedom PID and
fractional-order PID controllers for idle-speed control of a lean-burn hydrogen engine* (manuscript in preparation).

The repository contains the simulation framework (`pidopt/`), the engine model and experiment definition
(`S2_H2ICE/study.py`), every optimisation run and evaluation that the article reports (`S2_H2ICE/results/`),
all tables and statistical reports (`S2_H2ICE/tables/`, `S2_H2ICE/report/`), the figures (`S2_H2ICE/figures/`)
and the scripts that regenerate the article tables and figures (`S2_H2ICE/paper/tools/`).

## Layout

| Path | Content |
|---|---|
| `pidopt/` | Framework: mean-value plant interface and fixed-step RK4 simulation (`plant.py`, `simulate.py`), controllers PID / PID2F / FOPID with Oustaloup approximation (`controllers.py`), cost function (`objective.py`), the nine optimisers (`optimizers.py`), baselines ZN / TL / MIGO / LQI (`baselines.py`, `tuning_rules.py`), linear analysis (`frequency.py`), statistics (`stats.py`), Monte Carlo and sensitivity analysis (`analysis.py`), tables and plots (`tables.py`, `plotting.py`), resumable job runner (`runner.py`), NumPy / PyTorch back-ends (`backend.py`). |
| `S2_H2ICE/study.py` | Hydrogen-engine model (Eqs. 1–5 of the article), uncertain parameters, operating profiles, constraints, ECU gain schedule, feedforward, variants. |
| `S2_H2ICE/run.py` | Entry point: `setup -> tune -> analyze -> report` for this study. |
| `S2_H2ICE/results/` | `setup.json` (relay test, bounds, normalisation), `protocol.json` (protocol fingerprint), `summary.json`; one `.npz` per optimisation run in `nominal/`, `robust/`, `mo/`, `ablation/`, `risk_cvar/`, `risk_worst/`, `budget_x*/`, `box_x*/`, `weights_*/`, `variant_no_schedule/`; `cache/` holds the fingerprinted Monte Carlo, sensitivity and out-of-sample evaluations (1000 sampled plants per profile). |
| `S2_H2ICE/tables/` | T1–T24 as CSV and LaTeX (Supplementary Tables S1–S24; the main-text tables are derived from them). |
| `S2_H2ICE/report/` | Kruskal–Wallis, Friedman, critical-difference diagrams, win–tie–loss matrices. |
| `S2_H2ICE/figures/` | Pipeline figures F1–F12 plus the framework figure (F0) and block diagram (F0b), PDF and PNG. |
| `S2_H2ICE/logs/` | Job log of the full run (`run_log.jsonl`, `run_full.log`). |
| `S2_H2ICE/paper/tools/` | `make_facts.py`, `main_tables.py` (main-text tables from `tables/`), `ga_traces.py` + `graphical_abstract.py` (Fig. 1), `block_diagram.py` (Fig. 2), `mc_violins.py` (Fig. 7 from `results/cache`), `package_figures.py` (submission figure set). |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional GPU back-end for the scenario-vectorised evaluations:
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Python 3.11 or 3.12. All results in this repository were produced on CPU workers (`--gpus none`).

## Reproducing the results

```bash
cd S2_H2ICE
python run.py --quick                         # smoke test, a few minutes, writes to S2_H2ICE/_quick/
python run.py --cpu-workers 32 --gpus none    # full protocol (resumable; finished runs are skipped)
python run.py --stage analyze                 # recompute tables, reports and figures from results/
python run.py --stage report
```

The full protocol (9 optimisers × 3 structures × 30 runs, robust tuning over 32 scenarios, ablations,
risk-measure, budget, box, weight and variant studies, Monte Carlo on 1000 plants per profile, Morris screening)
took about one day on 32 CPU workers. `results/protocol.json` is the protocol fingerprint; results produced
under a different protocol are not merged unless `--force-protocol` is given. `analyze` re-uses the
fingerprinted caches in `results/cache/`, so tables and figures can be regenerated in minutes without
re-running the optimisation.

Article tables and figures:

```bash
python S2_H2ICE/paper/tools/main_tables.py        # Tables 1–8 (markdown) from tables/*.csv
python S2_H2ICE/paper/tools/mc_violins.py         # Fig. 7 (Monte Carlo cost distributions) from results/cache
python S2_H2ICE/paper/tools/ga_traces.py traces.npz && python S2_H2ICE/paper/tools/graphical_abstract.py traces.npz
python S2_H2ICE/paper/tools/block_diagram.py
python S2_H2ICE/paper/tools/package_figures.py    # submission figure set in S2_H2ICE/paper/submission/
```

## Data format

Each run file `results/<group>/<optimiser>__<structure>__s<seed>.npz` stores the best parameter vector,
the best-so-far cost curve, the final population and the wall-clock time. The evaluation caches
`results/cache/T4_montecarlo_<profile>_<fingerprint>.npz` store, per controller label, the per-plant
metrics (ITAE, total variation, roughness, constraint-violation integral, failure flag) of the 1000 sampled
plants; `pidopt.objective.scenario_cost` turns them into the cost of the article. Column meanings of the
CSV tables are given in their headers and in `pidopt/tables.py`.

## Model summary

Per-unit mean-value engine model with manifold filling dynamics, speed-dependent induction-to-power delay,
λ-dependent indicated-torque gain g(λ), per-firing cycle-to-cycle torque variation whose standard deviation
grows with λ, Ornstein–Uhlenbeck mixture noise, first-order electronic throttle with rate and range limits,
stall and over-speed limits, and an abnormal-combustion path constraint φ·p ≤ (φp)_max. Nine parameters are
uncertain (uniform, independent). Three 15 s profiles: training (load and reference steps at λ = 2.0),
lean-mode switch (λ 2.0 → 2.6) and low idle (680 rpm). Controllers run at the 10 ms ECU task rate with
derivative on the measurement, conditional anti-windup on the realised throttle and a 1/g(λ_cmd) gain schedule.

## How to cite

Please cite the article once it is published; a `CITATION.cff` with the final bibliographic record will be
added at that time.

## License

MIT (see `LICENSE`).
