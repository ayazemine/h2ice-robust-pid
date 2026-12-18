"""Experimental protocol (identical for the five studies)."""

FULL = {
    "n_runs": 30,                    # independent runs per algorithm (>=30 for non-parametric tests)
    "pop": 30,                       # population size (L-SHADE family uses its own N_init=18d)
    "fes_per_dim": 1000,             # FE budget = fes_per_dim * dimension (PID: 3000, FOPID: 5000)
    "kinds": ["PID", "FOPID", "PID2F"],    # PID2F: 2-DOF PID with tuned filter (5 params, = FOPID count)
    "tag": "full",                   # output root: study folder (full) or <study>/_quick (smoke test)
    "algorithms": ["PSO", "DE", "GWO", "WOA", "HHO", "CMA-ES", "L-SHADE", "L-SHADE+PS", "Proposed"],
    "robust_algorithms": ["Proposed", "L-SHADE", "CMA-ES"],
    # full 2^3 factorial of the three components (OBL, Levy, PS); L-SHADE, L-SHADE+PS and
    # Proposed are taken from the nominal runs
    "ablation": ["Proposed", "Prop-noOBL", "Prop-noLevy", "Prop-noPS", "Prop-onlyOBL", "Prop-onlyLevy",
                 "L-SHADE+PS", "L-SHADE"],
    "extra_kind_algorithms": ["Proposed", "L-SHADE"],   # for plant-specific structures (e.g. S1 cascade)
    "n_train_scen": 32,              # scenarios inside the robust (scenario-based) objective
    "train_seed": 20260101,          # fixed training scenario set (same for every algorithm)
    "mc_seed": 777,                  # out-of-sample Monte Carlo set (never seen in training)
    "n_mc": 1000,
    "n_mc_allruns": 100,             # plants used to test the solutions of ALL runs out of sample (T4r)
    "mo_runs": 30,                   # same number of runs as the single-objective study
    "mo_algorithms": ["NSGA-II", "MOEAD"],   # MOEAD = MOEA/D-DE (Tchebycheff)
    "mo_pop": 60,
    "mo_fes": 6000,
    "sens_points": 9,
    "weight_factors": [(0.25, 0.25), (4.0, 4.0), (1.0, 4.0)],  # cost-weight sensitivity (w_u, w_x multipliers)
    "n_weight_runs": 10,
    "box_factors": [0.5, 2.0],       # search-box sensitivity: gain upper bounds x0.5 and x2 (T18)
    "mc_spread_ext": 1.3,            # extended uncertainty box for the out-of-distribution Monte Carlo (T4x)
    "dt_factors": [2, 4],            # integration-step convergence test dt/2, dt/4 (T17)
    "n_stab_samples": 30,            # random plants for sampled closed-loop stability (T5b)
    "sens_seeds": 10,                # disturbance/noise realisations per sweep point (F8 / F9, median + IQR)
    "morris_r": 12,                  # Morris elementary-effect trajectories over ALL uncertain parameters (T20)
    "morris_levels": 6,
    "budget_factors": [0.25, 0.5],   # TRUE budget sensitivity: separate runs at a fraction of the FE budget (T15b)
    "n_budget_runs": 10,
    "risk_measures": ["cvar", "worst"],   # robust-aggregation sensitivity: Proposed-PID re-tuned with CVaR / worst-case (T23)
    "n_risk_runs": 10,
    "n_variant_runs": 10,            # controller-structure variants declared by the study (e.g. no gain schedule, T24)
    "ref_algorithm": "L-SHADE",      # REFERENCE optimiser: statistical control, representative controllers, +FF/T16/T18/T23/T24 groups
    "ref_algorithm": "L-SHADE",      # REFERENCE optimiser: statistical control, representative controllers, +FF/T16/T18/T23/T24 groups
    "max_batch_cpu": 2048,
    "max_batch_gpu": 65536,
}

QUICK = dict(FULL, tag="quick", n_runs=2, fes_per_dim=60, n_train_scen=4, n_mc=40, n_mc_allruns=10, mo_runs=2, mo_pop=12,
             mo_fes=120, sens_points=3, n_weight_runs=1, weight_factors=[(4.0, 4.0)], box_factors=[2.0],
             n_stab_samples=3, algorithms=["PSO", "L-SHADE", "L-SHADE+PS", "Proposed"],
             robust_algorithms=["Proposed"], ablation=["Proposed", "Prop-noPS", "L-SHADE", "L-SHADE+PS"],
             extra_kind_algorithms=["Proposed"], dt_factors=[2], sens_seeds=2, morris_r=2, morris_levels=4,
             budget_factors=[0.5], n_budget_runs=1, risk_measures=["cvar"], n_risk_runs=1, n_variant_runs=1)


def get(quick: bool = False) -> dict:
    return dict(QUICK if quick else FULL)
