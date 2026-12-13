"""
complete_rows.py

Final quality-control filter and Machine-Readable Table (MRT) companion generator
for the compiled MITHNEOS / JPL SBDB / NEOWISE / SiMDA asteroid dataset.

Retains single-run asteroid records possessing:
  1. Peer-reviewed taxonomic classification (Taxonomic_Type)
  2. Empirical radiometric geometric albedo (Albedo > 0)
  3. Direct empirical bulk density (Bulk_Density_gcm3 > 0)
  4. Rich VNIR spectral coverage (>= min_channels valid Wv_* channels spanning
     visible-to-NIR wavelengths so the 0.55 um normalization region and diagnostic
     bands are both represented)

Exports:
  - Data/asteroid_data_complete.csv
  - Data/asteroid_data_complete_readme.csv (AAS/CDS-compliant MRT column metadata)

Data & Literature Citations:
- Kretlow, M. 2020, SiMDA: Size, Mass and Density of Asteroids
- Carry, B. 2012, Planet. Space Sci., 73, 98
- Mainzer, A. K., et al. 2019, NASA PDS urn:nasa:pds:neowise_diameters_albedos::2.0
- DeMeo, F. E., et al. 2009, Icarus, 202, 160
- Binzel, R. P., et al. 2019, Icarus, 324, 41
- Marsset, M., et al. 2022, AJ, 163, 165
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
if str(DEFAULT_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DEFAULT_DATA_DIR))

from asteroid_keys import canonical_asteroid_key, clean_nulls, is_non_asteroid, resolve_data_file

SIMDA_GRADE_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def load_simda_density_map(data_dir: Path) -> dict[str, dict]:
    """
    Build a ranked per-asteroid lookup of empirical bulk densities from SiMDA_260919.csv,
    excluding comets (DYN == 'COM') and rejected rank 'X' rows, and prioritizing
    higher precision grades (A > B > C > D > E) and reported uncertainties.
    """
    simda_path = resolve_data_file("SiMDA_260919.csv", data_dir)
    if simda_path is None:
        return {}

    df_simda = clean_nulls(pd.read_csv(simda_path, low_memory=False))
    df_simda.columns = [str(c).strip() for c in df_simda.columns]
    if "DYN" in df_simda.columns:
        df_simda = df_simda[df_simda["DYN"].astype(str).str.upper() != "COM"].copy()

    density_map = {}
    for _, s_row in df_simda.iterrows():
        rnk = str(s_row.get("RNK", "")).strip().upper()
        c_rnk = str(s_row.get("C_RNK", "")).strip().upper()

        bd_val = pd.to_numeric(s_row.get("BD"), errors="coerce")
        bd_e_val = pd.to_numeric(s_row.get("BD.E"), errors="coerce")
        c_bd_val = pd.to_numeric(s_row.get("C_BD"), errors="coerce")
        c_bd_e_val = pd.to_numeric(s_row.get("C_BD.E"), errors="coerce")

        chosen = None
        if rnk != "X" and pd.notna(bd_val) and bd_val > 0:
            grade_score = SIMDA_GRADE_ORDER.get(rnk, 5)
            has_err_score = 0 if (pd.notna(bd_e_val) and bd_e_val > 0) else 1
            rel_err = float(bd_e_val / bd_val) if has_err_score == 0 else np.inf
            chosen = {
                "_sort_key": (0, grade_score, has_err_score, rel_err),
                "bd": float(bd_val),
                "bd_err": float(bd_e_val) if has_err_score == 0 else np.nan,
                "source": "SiMDA Kretlow (2020) Direct Compilation (BD)",
                "rank": rnk if rnk else np.nan,
            }
        elif c_rnk != "X" and pd.notna(c_bd_val) and c_bd_val > 0:
            grade_score = SIMDA_GRADE_ORDER.get(c_rnk, 5)
            has_err_score = 0 if (pd.notna(c_bd_e_val) and c_bd_e_val > 0) else 1
            rel_err = float(c_bd_e_val / c_bd_val) if has_err_score == 0 else np.inf
            chosen = {
                "_sort_key": (1, grade_score, has_err_score, rel_err),
                "bd": float(c_bd_val),
                "bd_err": float(c_bd_e_val) if has_err_score == 0 else np.nan,
                "source": "SiMDA Carry (2012) Direct Compilation (C_BD)",
                "rank": c_rnk if c_rnk else np.nan,
            }

        if chosen is None:
            continue

        keys = []
        if pd.notna(s_row.get("NUM")):
            try:
                num_int = int(float(s_row["NUM"]))
                if num_int > 0 and num_int != 134340:
                    keys.append(f"num:{num_int}")
            except Exception:
                pass
        if pd.notna(s_row.get("DESIGNATION")):
            k_d = canonical_asteroid_key(str(s_row["DESIGNATION"]))
            if k_d:
                keys.append(k_d)

        for k in dict.fromkeys(keys):
            if k not in density_map or chosen["_sort_key"] < density_map[k]["_sort_key"]:
                density_map[k] = chosen

    return density_map


def write_aas_mrt_dictionary(columns: list[str], readme_path: Path) -> None:
    """
    Generate an AAS/CDS-compatible Machine-Readable Table (MRT) column dictionary
    with Fortran format codes, SI/astronomical units ('---' for dimensionless),
    unbracketed '?' null flags (empty string '' for non-nullable columns), and
    concise descriptions.
    """
    specs = {
        "Asteroid_Name": ("A32", "---", "", "IAU number and name or provisional designation"),
        "Taxonomic_Type": ("A12", "---", "", "Peer-reviewed Bus-DeMeo, Bus, or Tholen taxonomic class"),
        "Bulk_Density_gcm3": ("F7.4", "g/cm3", "", "Empirical asteroid bulk density"),
        "Bulk_Density_Uncertainty": ("F7.4", "g/cm3", "?", "Reported 1-sigma uncertainty on bulk density"),
        "Phase_Angle_deg": ("F7.3", "deg", "?", "Solar phase angle at epoch of spectral observation"),
        "Helio_Distance_AU": ("F7.4", "AU", "?", "Heliocentric distance at epoch of spectral observation"),
        "Albedo": ("F7.4", "---", "", "Empirical visual geometric albedo p_V"),
        "Albedo_Uncertainty": ("F7.4", "---", "?", "Reported 1-sigma uncertainty on geometric albedo p_V"),
        "Source_File": ("A36", "---", "", "Single-run MITHNEOS spectral filename"),
        "Mithneos_Id": ("A28", "---", "?", "Original MITHNEOS target identifier"),
        "Taxonomy_Source": ("A36", "---", "", "Catalog provenance of Taxonomic_Type"),
        "Albedo_Source": ("A36", "---", "", "Catalog provenance of Albedo and Albedo_Uncertainty"),
        "Density_Source": ("A44", "---", "", "Catalog provenance of Bulk_Density_gcm3"),
        "Density_Quality_Rank": ("A4", "---", "?", "SiMDA bulk density precision grade (A through E)"),
        "Geometry_Source": ("A32", "---", "?", "Source of run-specific observing geometry"),
        "Mass_kg": ("E11.4", "kg", "?", "Empirical asteroid mass (when paired with density source)"),
        "Mass_Uncertainty_kg": ("E11.4", "kg", "?", "Reported 1-sigma uncertainty on asteroid mass"),
        "N_Spectral_Channels": ("I4", "---", "", "Count of finite Wv_* reflectance channels in spectrum"),
        "Spectral_Min_um": ("F7.4", "um", "", "Shortest populated wavelength in spectrum"),
        "Spectral_Max_um": ("F7.4", "um", "", "Longest populated wavelength in spectrum"),
    }

    rows = []
    for col in columns:
        if col in specs:
            fmt, unit, null_flag, desc = specs[col]
        elif col.startswith("Wv_"):
            wv_val = col[len("Wv_"):]
            fmt, unit, null_flag, desc = (
                "F8.5",
                "---",
                "?",
                f"Relative reflectance normalized at 0.55 um at wavelength {wv_val} um",
            )
        else:
            fmt, unit, null_flag, desc = ("A32", "---", "?", col)

        rows.append({
            "Label": col,
            "Format": fmt,
            "Units": unit,
            "Null_Flag": null_flag,
            "Explanation": desc,
        })

    pd.DataFrame(rows).to_csv(readme_path, index=False, na_rep="")


def filter_complete_rows(
    data_dir: Path = DEFAULT_DATA_DIR,
    min_channels: int = 60,
    max_vis_start_um: float = 0.75,
    min_nir_end_um: float = 1.60,
    allow_partial_bandpass: bool = False,
) -> None:
    input_csv = resolve_data_file("asteroid_data_3.csv", data_dir)
    if input_csv is None:
        print(f"Error: 'asteroid_data_3.csv' not found in '{data_dir}'. Run all_jpl.py first.")
        return

    out_dir = input_csv.parent
    df = clean_nulls(pd.read_csv(input_csv, low_memory=False))

    # Exclude calibration stars, comets, and Pluto
    exclude_mask = df["Source_File"].apply(is_non_asteroid) | df["Asteroid_Name"].apply(is_non_asteroid)
    if exclude_mask.any():
        df = df[~exclude_mask].copy()

    # Exact canonical key verification against SiMDA_260919.csv
    simda_density_map = load_simda_density_map(out_dir)
    if simda_density_map:
        for idx, row in df.iterrows():
            if pd.isna(row.get("Bulk_Density_gcm3")):
                ck = canonical_asteroid_key(row.get("Source_File")) or canonical_asteroid_key(row.get("Asteroid_Name"))
                if ck in simda_density_map:
                    entry = simda_density_map[ck]
                    df.at[idx, "Bulk_Density_gcm3"] = entry["bd"]
                    df.at[idx, "Bulk_Density_Uncertainty"] = entry["bd_err"]
                    df.at[idx, "Density_Source"] = entry["source"]
                    if "Density_Quality_Rank" in df.columns:
                        df.at[idx, "Density_Quality_Rank"] = entry["rank"]
                    if "Mass_kg" in df.columns:
                        df.at[idx, "Mass_kg"] = np.nan
                    if "Mass_Uncertainty_kg" in df.columns:
                        df.at[idx, "Mass_Uncertainty_kg"] = np.nan

    # Enforce numeric types and sanitize non-finite (+/-inf) values to NaN
    numeric_cols = [
        "Bulk_Density_gcm3",
        "Bulk_Density_Uncertainty",
        "Phase_Angle_deg",
        "Helio_Distance_AU",
        "Albedo",
        "Albedo_Uncertainty",
        "Mass_kg",
        "Mass_Uncertainty_kg",
    ]
    for col in numeric_cols:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            df[col] = vals.where(np.isfinite(vals), np.nan)

    wv_cols = sorted([c for c in df.columns if c.startswith("Wv_")], key=lambda c: float(c.split("_")[1]))
    wv_vals = np.array([float(c.split("_")[1]) for c in wv_cols], dtype=float)
    for col in wv_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        df[col] = vals.where(np.isfinite(vals), np.nan)

    # Compute spectral coverage diagnostics
    spec_matrix = df[wv_cols].to_numpy(dtype=float) if wv_cols else np.empty((len(df), 0))
    finite_mask = np.isfinite(spec_matrix)
    n_channels = finite_mask.sum(axis=1)

    spec_min = np.full(len(df), np.nan)
    spec_max = np.full(len(df), np.nan)
    for i in range(len(df)):
        valid_w = wv_vals[finite_mask[i]]
        if len(valid_w) > 0:
            spec_min[i] = float(valid_w[0])
            spec_max[i] = float(valid_w[-1])

    df["N_Spectral_Channels"] = n_channels.astype(int)
    df["Spectral_Min_um"] = np.round(spec_min, 4)
    df["Spectral_Max_um"] = np.round(spec_max, 4)

    # Retain rows with verified taxonomy, positive albedo, positive bulk density,
    # and rich VNIR spectral coverage
    has_tax = df["Taxonomic_Type"].notna() & (df["Taxonomic_Type"].astype(str).str.strip() != "")
    has_albedo = df["Albedo"].notna() & (df["Albedo"] > 0)
    has_density = df["Bulk_Density_gcm3"].notna() & (df["Bulk_Density_gcm3"] > 0)
    has_rich_channels = df["N_Spectral_Channels"] >= min_channels

    if allow_partial_bandpass:
        has_bandpass = pd.Series(True, index=df.index)
    else:
        has_bandpass = (
            df["Spectral_Min_um"].notna()
            & df["Spectral_Max_um"].notna()
            & (df["Spectral_Min_um"] <= max_vis_start_um)
            & (df["Spectral_Max_um"] >= min_nir_end_um)
        )

    complete_mask = has_tax & has_albedo & has_density & has_rich_channels & has_bandpass
    df_complete = df[complete_mask].copy()

    # Order columns cleanly: core observables -> provenance & quality -> spectral diagnostics -> Wv_*
    lead_cols = [
        "Asteroid_Name",
        "Taxonomic_Type",
        "Bulk_Density_gcm3",
        "Bulk_Density_Uncertainty",
        "Phase_Angle_deg",
        "Helio_Distance_AU",
        "Albedo",
        "Albedo_Uncertainty",
        "Source_File",
        "Mithneos_Id",
        "Taxonomy_Source",
        "Albedo_Source",
        "Density_Source",
        "Density_Quality_Rank",
        "Geometry_Source",
        "Mass_kg",
        "Mass_Uncertainty_kg",
        "N_Spectral_Channels",
        "Spectral_Min_um",
        "Spectral_Max_um",
    ]
    ordered_cols = [c for c in lead_cols if c in df_complete.columns] + wv_cols
    df_complete = df_complete[ordered_cols]

    output_csv = out_dir / "asteroid_data_complete.csv"
    readme_csv = out_dir / "asteroid_data_complete_readme.csv"

    df_complete.to_csv(output_csv, index=False, na_rep="")
    write_aas_mrt_dictionary(list(df_complete.columns), readme_csv)

    print(f"Retained {len(df_complete)} complete, scientifically valid asteroid records out of {len(df)}.")
    print(f"Saved '{output_csv}' and AAS MRT column dictionary '{readme_csv}'.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter compiled asteroid dataset for complete empirical metadata and VNIR coverage."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to the Data directory (defaults to the script directory).",
    )
    parser.add_argument(
        "--min-channels",
        type=int,
        default=60,
        help="Minimum number of valid spectral channels required (default: 60).",
    )
    parser.add_argument(
        "--allow-partial-bandpass",
        action="store_true",
        help="Allow spectra that do not span both visible (<=0.75 um) and NIR (>=1.60 um).",
    )
    args = parser.parse_args()
    filter_complete_rows(
        data_dir=args.data_dir.resolve(),
        min_channels=args.min_channels,
        allow_partial_bandpass=args.allow_partial_bandpass,
    )


if __name__ == "__main__":
    main()