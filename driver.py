"""
driver.py

Multi-core execution pipeline for asteroid Hapke SSA spectral unmixing and
grain-density / macroporosity inversion. Exports:
  1. asteroid_analysis_results.csv        (standard CSV table)
  3. asteroid_analysis_results_readme.csv (tabular byte-by-byte schema dictionary)

Author: Aidan Gray (ORCID: 0009-0006-7751-0465)
Repository: https://github.com/aidang116/Asteroids
Archive DOI: https://doi.org/10.5281/zenodo.22895434
"""

import os

# Prevent BLAS/OpenMP thread oversubscription across ProcessPoolExecutor workers
for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from analyzer import AsteroidAnalyzer

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize._slsqp_py")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "Data"

ZENODO_DOI = "10.5281/zenodo.22895434"
GITHUB_URL = "https://github.com/aidang116/Asteroids"
AUTHOR_NAME = "A. Gray"
AUTHOR_ORCID = "0009-0006-7751-0465"

_WORKER_ANALYZER: AsteroidAnalyzer | None = None
_ALL_MINERALS: list[str] = []
_N_MC: int = 1000
_BASE_SEED: int = 42


def _resolve_input_path(filename: str) -> Path:
    """Resolve file in Data/ first, falling back to ROOT_DIR for flat AAS/Zenodo archives."""
    in_data = DATA_DIR / filename
    if in_data.exists():
        return in_data
    in_root = ROOT_DIR / filename
    if in_root.exists():
        return in_root
    raise FileNotFoundError(f"Required input dataset missing: '{in_data}' (or '{in_root}')")


def _init_worker(
    df_stony: pd.DataFrame,
    df_prim: pd.DataFrame,
    all_minerals: list[str],
    n_mc: int,
    base_seed: int,
) -> None:
    global _WORKER_ANALYZER, _ALL_MINERALS, _N_MC, _BASE_SEED
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize._slsqp_py")
    _WORKER_ANALYZER = AsteroidAnalyzer(df_stony, df_prim)
    _ALL_MINERALS = all_minerals
    _N_MC = n_mc
    _BASE_SEED = base_seed


def _process_single_asteroid(task: tuple[int, dict]) -> dict:
    idx, row_dict = task
    res = _WORKER_ANALYZER.analyze_asteroid(row_dict, n_mc=_N_MC, random_seed=_BASE_SEED + idx)

    flat_row = {
        "Index": idx,
        "Asteroid_Name": res["Asteroid_Name"],
        "Status": res["Status"],
        "Exclusion_Reason": res["Exclusion_Reason"],
        "Taxonomic_Type": res["Taxonomic_Type"],
        "Density_Source": res["Density_Source"],
        "Library_Used": res["Library_Used"],
        "N_Valid_Channels": res["N_Valid_Channels"],
        "RMSE_Fit": res["RMSE_Fit"],
        "Chi2_Reduced": res["Chi2_Reduced"],
        "AICc": res["AICc"],
        "Phase_Correction_Applied": res["Phase_Correction_Applied"],
        "Subsolar_Temp_K": res["Subsolar_Temp_K"],
        "Thermal_Downweight_Applied": res["Thermal_Downweight_Applied"],
        "Albedo_Error_Propagated": res["Albedo_Error_Propagated"],
        "Band_I_Center_um": res["Band_I_Center_um"],
        "Band_II_Center_um": res["Band_II_Center_um"],
        "Band_I_Depth": res["Band_I_Depth"],
        "Band_II_Depth": res["Band_II_Depth"],
        "BAR_Approx": res["BAR_Approx"],
        "Space_Weathering_Slope_S": res["Space_Weathering_Slope_S"],
        "Space_Weathering_Slope_Err": res["Space_Weathering_Slope_Err"],
        "Space_Weathering_Slope_P16": res["Space_Weathering_Slope_P16"],
        "Space_Weathering_Slope_P84": res["Space_Weathering_Slope_P84"],
        "Grain_Density_gcm3": res["Grain_Density_gcm3"],
        "Grain_Density_Uncertainty": res["Grain_Density_Uncertainty"],
        "Grain_Density_P16": res["Grain_Density_P16"],
        "Grain_Density_P84": res["Grain_Density_P84"],
        "Bulk_Density_gcm3": res["Bulk_Density_gcm3"],
        "Bulk_Density_Uncertainty": res["Bulk_Density_Uncertainty"],
        "Macroporosity": res["Macroporosity"],
        "Macroporosity_Uncertainty": res["Macroporosity_Uncertainty"],
        "Macroporosity_P16": res["Macroporosity_P16"],
        "Macroporosity_P84": res["Macroporosity_P84"],
        "Macroporosity_Status": res["Macroporosity_Status"],
    }

    abund = res["Mineral_Abundances"]
    errs = res["Mineral_Abundance_Errors"]
    p16 = res["Mineral_Abundances_P16"]
    p84 = res["Mineral_Abundances_P84"]

    for min_name in _ALL_MINERALS:
        flat_row[f"Abund_{min_name}"] = abund.get(min_name, np.nan)
        flat_row[f"Err_{min_name}"] = errs.get(min_name, np.nan)
        flat_row[f"P16_{min_name}"] = p16.get(min_name, np.nan)
        flat_row[f"P84_{min_name}"] = p84.get(min_name, np.nan)

    return flat_row


def run_pipeline(
    n_mc: int = 1000,
    random_seed: int = 42,
    max_workers: int | None = None,
) -> None:
    t0 = time.perf_counter()
    ast_file = _resolve_input_path("asteroid_data_complete.csv")
    stony_file = _resolve_input_path("endmembers_stony_metallic.csv")
    prim_file = _resolve_input_path("endmembers_primitive_aqueous.csv")

    df_ast = pd.read_csv(ast_file, low_memory=False)
    if df_ast.empty:
        print(f"Input dataset '{ast_file}' has 0 rows; nothing to analyze.")
        return

    df_stony = pd.read_csv(stony_file)
    df_prim = pd.read_csv(prim_file)

    all_minerals = list(
        dict.fromkeys(df_stony["mineral_name"].astype(str).tolist() + df_prim["mineral_name"].astype(str).tolist())
    )

    print(f"Loaded {len(df_ast)} asteroid spectra from '{ast_file.name}' (N_MC={n_mc}).")
    print(f"Loaded {len(df_stony)} stony/metallic and {len(df_prim)} primitive/aqueous endmembers.")

    tasks = [(idx, row.to_dict()) for idx, row in df_ast.iterrows()]
    results = []
    analyzed_count = 0
    excluded_count = 0

    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(df_stony, df_prim, all_minerals, n_mc, random_seed),
    ) as executor:
        futures = [executor.submit(_process_single_asteroid, task) for task in tasks]
        for future in as_completed(futures):
            row_out = future.result()
            results.append(row_out)
            if row_out["Status"] == "Excluded":
                excluded_count += 1
            else:
                analyzed_count += 1

            if len(results) % 25 == 0 or len(results) == len(df_ast):
                elapsed = time.perf_counter() - t0
                print(f"  Processed {len(results)}/{len(df_ast)} asteroids ({elapsed:.1f}s)...")

    df_results = pd.DataFrame(results).sort_values("Index").drop(columns=["Index"])
    output_csv = ROOT_DIR / "asteroid_analysis_results.csv"
    readme_csv = ROOT_DIR / "asteroid_analysis_results_readme.csv"

    df_results.to_csv(output_csv, index=False, na_rep="")

    total_elapsed = time.perf_counter() - t0
    print(
        f"Saved '{output_csv.name}', ReadMe '{readme_csv.name}' "
        f"in {total_elapsed:.1f}s."
    )
    print(f"Summary: {analyzed_count} analyzed, {excluded_count} excluded by QC filters.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-core asteroid Hapke SSA spectral unmixing and macroporosity inversion."
    )
    parser.add_argument(
        "--n-mc",
        type=int,
        default=1000,
        help="Number of Monte Carlo uncertainty realizations per asteroid (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for Monte Carlo reproducibility (default: 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: all logical CPU cores).",
    )
    args = parser.parse_args()
    run_pipeline(n_mc=args.n_mc, random_seed=args.seed, max_workers=args.workers)


if __name__ == "__main__":
    main()