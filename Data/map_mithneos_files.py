"""
map_mithneos_files.py

Maps run-specific empirical observational circumstances (solar phase angle and
heliocentric distance at the epoch of observation) onto single-run MITHNEOS
reflectance spectra without mixing spectra across epochs or cross-matching
distinct minor planets.

Data & Literature Citations:
- Binzel, R. P., DeMeo, F. E., Turtelboom, E. V., et al. 2019, Icarus, 324, 41
- Marsset, M., DeMeo, F. E., Burt, B., et al. 2022, AJ, 163, 165
"""

import argparse
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
if str(DEFAULT_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DEFAULT_DATA_DIR))

from asteroid_keys import canonical_asteroid_key, clean_nulls, is_non_asteroid, resolve_data_file

KNOWN_NON_CIRCUMSTANCE_FILES = {
    "asteroid_dataset.csv",
    "asteroid_dataset_2.csv",
    "asteroid_data_3.csv",
    "asteroid_data_complete.csv",
    "asteroid_data_complete_readme.csv",
    "asteroid_analysis_results.csv",
    "asteroid_analysis_results_readme.csv",
    "endmembers_stony_metallic.csv",
    "endmembers_primitive_aqueous.csv",
    "endmembers_library_readme.csv",
    "jpl_bulk_pull.csv",
    "simda_260919.csv",
    "neowise_neos.csv",
    "neowise_mainbelt.csv",
    "neowise_ambos.csv",
    "neowise_hildas.csv",
    "neowise_jupiter_trojans.csv",
    "neowise_centaurs.csv",
    "neowise_irreg_sat.csv",
    "neowise_fixed_diameter_fits.csv",
}


def extract_obsrun(filename) -> str:
    """Extract the MITHNEOS observing run identifier (e.g., 'sp68', 'dp08', 'dm12')."""
    if pd.isna(filename):
        return ""
    match = re.search(r"\b(sp\d+|dp\d+|dm\d+)", str(filename).lower())
    return match.group(1) if match else ""


def load_circumstance_tables(data_dir: Path) -> pd.DataFrame:
    """
    Search Data/, Data/data/, and flat archive root for MITHNEOS observational
    circumstance spreadsheets (.xlsx, .xls, .csv) containing ObsRun and PhaseAngle.
    Skips macOS AppleDouble ('._*') metadata files.
    """
    candidate_files = []
    search_roots = [data_dir, data_dir / "data", data_dir.parent]
    for search_root in search_roots:
        if not search_root.exists():
            continue
        iterator = search_root.glob("*") if search_root == data_dir.parent else search_root.rglob("*")
        for path in iterator:
            if not path.is_file() or path.name.startswith("._"):
                continue
            if path.suffix.lower() not in {".xlsx", ".xls", ".csv"}:
                continue
            if path.name.lower() in KNOWN_NON_CIRCUMSTANCE_FILES:
                continue
            candidate_files.append(path)

    loaded_tables = []
    for path in sorted(set(candidate_files)):
        try:
            if path.suffix.lower() in {".xlsx", ".xls"}:
                df_c = pd.read_excel(path)
            else:
                df_c = pd.read_csv(path, low_memory=False)
        except Exception:
            continue

        cols_lower = {str(c).strip().lower(): c for c in df_c.columns}
        if "obsrun" in cols_lower and "phaseangle" in cols_lower:
            print(f"Loaded observational circumstances: {path.name}")
            loaded_tables.append(df_c)

    if not loaded_tables:
        print(
            "Notice: No external MITHNEOS circumstance spreadsheets found; "
            "preserving any valid geometry already in asteroid_dataset.csv."
        )
        return pd.DataFrame()

    return pd.concat(loaded_tables, ignore_index=True)


def process_asteroid_data(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    base_csv = resolve_data_file("asteroid_dataset.csv", data_dir)
    if base_csv is None:
        print(f"Error: Base file 'asteroid_dataset.csv' not found in '{data_dir}'.")
        return

    out_dir = base_csv.parent
    print(f"Reading '{base_csv}'...")
    base_df = clean_nulls(pd.read_csv(base_csv, low_memory=False))

    # Exclude calibration stars (HD/HIP/ANA), comets, and Pluto
    non_ast_mask = base_df["Source_File"].apply(is_non_asteroid) | base_df["Asteroid_Name"].apply(is_non_asteroid)
    if non_ast_mask.any():
        print(f"Excluded {int(non_ast_mask.sum())} non-asteroid rows (calibration stars, comets, Pluto).")
        base_df = base_df[~non_ast_mask].copy()

    # Build exact canonical asteroid key from Source_File first, then Asteroid_Name
    base_df["Canonical_Key"] = base_df["Source_File"].apply(canonical_asteroid_key)
    missing_key = base_df["Canonical_Key"] == ""
    base_df.loc[missing_key, "Canonical_Key"] = base_df.loc[missing_key, "Asteroid_Name"].apply(canonical_asteroid_key)
    base_df["Extracted_ObsRun"] = base_df["Source_File"].apply(extract_obsrun)

    existing_phase = pd.to_numeric(base_df.get("Phase_Angle_deg"), errors="coerce")
    existing_helio = pd.to_numeric(base_df.get("Helio_Distance_AU"), errors="coerce")
    existing_geom_src = base_df.get("Geometry_Source", pd.Series(np.nan, index=base_df.index))

    # Build exact lookup dictionary keyed by (ObsRun, Canonical_Key)
    circ_lookup = {}
    master_circ = load_circumstance_tables(out_dir)
    if not master_circ.empty:
        col_map = {str(c).strip().lower(): c for c in master_circ.columns}
        obs_col = col_map.get("obsrun")
        phase_col = col_map.get("phaseangle")
        dist_col = next(
            (col_map[k] for k in ["solardist (au)", "solardist", "helio_distance_au", "r_au"] if k in col_map),
            None,
        )
        num_col = next((col_map[k] for k in ["number", "num", "asteroid_number"] if k in col_map), None)
        desig_col = col_map.get("designation")
        name_col = col_map.get("name")

        for _, s_row in master_circ.iterrows():
            obs_val = str(s_row.get(obs_col, "")).strip().lower()
            if not obs_val:
                continue

            keys = set()
            if num_col and pd.notna(s_row.get(num_col)):
                k_num = canonical_asteroid_key(str(s_row.get(num_col)))
                if k_num:
                    keys.add(k_num)
            for c in (desig_col, name_col):
                if c and pd.notna(s_row.get(c)):
                    k_str = canonical_asteroid_key(str(s_row.get(c)))
                    if k_str:
                        keys.add(k_str)

            p_val = pd.to_numeric(s_row.get(phase_col), errors="coerce")
            d_val = pd.to_numeric(s_row.get(dist_col), errors="coerce") if dist_col else np.nan

            for k in keys:
                if (obs_val, k) not in circ_lookup:
                    circ_lookup[(obs_val, k)] = (p_val, d_val)

    phase_out = []
    helio_out = []
    geom_src_out = []
    matched_count = 0

    for idx, row in base_df.iterrows():
        obs = row["Extracted_ObsRun"]
        ckey = row["Canonical_Key"]
        p_val = float(existing_phase.loc[idx]) if pd.notna(existing_phase.loc[idx]) else np.nan
        d_val = float(existing_helio.loc[idx]) if pd.notna(existing_helio.loc[idx]) else np.nan
        g_src = existing_geom_src.loc[idx]

        if obs and ckey and (obs, ckey) in circ_lookup:
            cand_p, cand_d = circ_lookup[(obs, ckey)]
            if pd.notna(cand_p):
                p_val = float(cand_p)
            if pd.notna(cand_d):
                d_val = float(cand_d)
            g_src = "MITHNEOS Circumstance Table"
            matched_count += 1
        elif (pd.notna(p_val) or pd.notna(d_val)) and pd.isna(g_src):
            g_src = "MITHNEOS Dataset Header"

        phase_out.append(p_val)
        helio_out.append(d_val)
        geom_src_out.append(g_src)

    print(f"Matched run-specific circumstances for {matched_count} / {len(base_df)} observations.")

    spectral_cols = sorted(
        [c for c in base_df.columns if c.startswith("Wv_")],
        key=lambda c: float(c.split("_")[1]),
    )
    final_df = pd.DataFrame({
        "Asteroid_Name": base_df["Asteroid_Name"],
        "Taxonomic_Type": base_df.get("Taxonomic_Type", np.nan),
        "Bulk_Density_gcm3": pd.to_numeric(base_df.get("Bulk_Density_gcm3"), errors="coerce"),
        "Bulk_Density_Uncertainty": pd.to_numeric(base_df.get("Bulk_Density_Uncertainty"), errors="coerce"),
        "Phase_Angle_deg": phase_out,
        "Helio_Distance_AU": helio_out,
        "Albedo": pd.to_numeric(base_df.get("Albedo"), errors="coerce"),
        "Source_File": base_df["Source_File"],
        "Geometry_Source": geom_src_out,
    })

    for col in spectral_cols:
        vals = pd.to_numeric(base_df[col], errors="coerce")
        final_df[col] = vals.where(np.isfinite(vals), np.nan)

    final_csv = out_dir / "asteroid_dataset_2.csv"
    final_df.to_csv(final_csv, index=False, na_rep="")
    print(f"Saved '{final_csv}' ({len(final_df)} rows).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map run-specific MITHNEOS observational circumstances onto spectral observations."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to the Data directory (defaults to the script directory).",
    )
    args = parser.parse_args()
    process_asteroid_data(data_dir=args.data_dir.resolve())


if __name__ == "__main__":
    main()