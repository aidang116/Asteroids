"""
all_jpl.py

Enriches single-run MITHNEOS observations with strictly empirical, per-asteroid
measurements from peer-reviewed catalogs and NASA/JPL archives, and selects the
single spectrally richest intact observation run per minor planet without mixing
spectra across runs.

Data & Literature Citations:
1. NASA/JPL Small-Body Database (SBDB) & Direct Radar/Spacecraft GM Density:
   - Giorgini, J. D., Yeomans, D. K., Chamberlin, A. B., et al. 1996, BAAS, 28, 1158
   - Yeomans, D. K., Barriot, J.-P., Dunham, D. W., et al. 1997, Science, 278, 2106
   - CODATA 2018 Newtonian Constant of Gravitation:
     G = 6.67430e-20 km^3 kg^-1 s^-2 (Tiesinga, E., Mohr, P. J., Newell, D. B.,
     & Taylor, B. N. 2021, Rev. Mod. Phys., 93, 025010)
2. SiMDA (Size, Mass and Density of Asteroids) & Carry Compilations:
   - Kretlow, M. 2020, SiMDA: Size, Mass and Density of Asteroids
     (https://astro.kretlow.de/simda/)
   - Carry, B. 2012, Planet. Space Sci., 73, 98
3. NASA PDS NEOWISE Diameters and Albedos V2.0 (Radiometric Fits Only):
   - Mainzer, A. K., Bauer, J. M., Cutri, R. M., et al. 2019, NASA Planetary Data
     System, urn:nasa:pds:neowise_diameters_albedos::2.0
   - neowise_fixed_diameter_fits.csv is excluded because its albedos rely on
     assumed fixed diameters rather than independent thermal-IR radiometry.
4. Peer-Reviewed Asteroid Taxonomies:
   - DeMeo, F. E., Binzel, R. P., Slivan, S. M., & Bus, S. J. 2009, Icarus, 202, 160
     (NASA PDS EAR-A-VARGBDET-5-BUSDEMEOTAX-V1.0; Data/mithneos/demeotax.tab)
"""

import argparse
import json
from pathlib import Path
import re
import ssl
import sys
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

DEFAULT_DATA_DIR = Path(__file__).resolve().parent
if str(DEFAULT_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(DEFAULT_DATA_DIR))

from asteroid_keys import canonical_asteroid_key, clean_nulls, is_non_asteroid, resolve_data_file

# CODATA 2018 Newtonian constant of gravitation in km^3 kg^-1 s^-2
G_KM3_KG_S2 = 6.67430e-20

# Radiometric PDS NEOWISE V2.0 tables (explicitly excludes neowise_fixed_diameter_fits.csv)
NEOWISE_RADIOMETRIC_FILES = [
    "neowise_neos.csv",
    "neowise_mainbelt.csv",
    "neowise_ambos.csv",
    "neowise_hildas.csv",
    "neowise_jupiter_trojans.csv",
    "neowise_centaurs.csv",
    "neowise_irreg_sat.csv",
]

SIMDA_GRADE_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def load_demeotax_lookup(data_dir: Path) -> dict[str, str]:
    """
    Parse DeMeo et al. (2009) Bus-DeMeo classifications from demeotax.tab.
    Format: <number> <name_or_hyphen> <prov_or_hyphen> <BusDeMeo_class> <obs_date> <flag>
    """
    tab_path = resolve_data_file("demeotax.tab", data_dir)
    if tab_path is None:
        return {}

    tax_map: dict[str, str] = {}
    with open(tab_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            num_tok, name_tok, prov_tok, tax_tok = parts[0], parts[1], parts[2], parts[3]
            if not tax_tok or tax_tok == "-":
                continue

            keys = []
            if num_tok.isdigit() and int(num_tok) > 0:
                keys.append(f"num:{int(num_tok)}")
            if name_tok != "-":
                k_name = canonical_asteroid_key(name_tok)
                if k_name:
                    keys.append(k_name)
            if prov_tok != "-":
                k_prov = canonical_asteroid_key(prov_tok)
                if k_prov:
                    keys.append(k_prov)

            for k in dict.fromkeys(keys):
                if k not in tax_map:
                    tax_map[k] = tax_tok

    print(f"Loaded {len(tax_map)} canonical Bus-DeMeo taxonomy keys from '{tab_path.name}'.")
    return tax_map


def load_neowise_radiometric_albedos(data_dir: Path) -> dict[str, tuple[float, float, str]]:
    """
    Parse headerless NASA PDS NEOWISE V2.0 radiometric tables positionally:
      - col 0 / col 2: minor planet number / MPC packed or unpacked designation
      - col 13: visual geometric albedo p_V
      - col 14: 1-sigma uncertainty on p_V
    Skips neowise_fixed_diameter_fits.csv so fixed-diameter model albedos are excluded.
    """
    albedo_map: dict[str, tuple[float, float, str]] = {}

    for fname in NEOWISE_RADIOMETRIC_FILES:
        fpath = resolve_data_file(fname, data_dir)
        if fpath is None:
            continue

        try:
            df_nw = pd.read_csv(fpath, header=None, low_memory=False)
        except Exception as exc:
            print(f"Warning: Could not read '{fpath.name}': {exc}")
            continue

        if df_nw.shape[1] <= 14:
            continue

        for _, row in df_nw.iterrows():
            pv = pd.to_numeric(row.iloc[13], errors="coerce")
            pv_err = pd.to_numeric(row.iloc[14], errors="coerce")
            if pd.isna(pv) or pv <= 0:
                continue

            keys = []
            for id_idx in (0, 2):
                raw_val = row.iloc[id_idx]
                if pd.notna(raw_val):
                    k = canonical_asteroid_key(str(raw_val))
                    if k:
                        keys.append(k)

            err_clean = float(pv_err) if (pd.notna(pv_err) and pv_err > 0) else np.nan
            for k in dict.fromkeys(keys):
                # Prefer records with reported 1-sigma albedo uncertainty
                if k not in albedo_map or (np.isnan(albedo_map[k][1]) and np.isfinite(err_clean)):
                    albedo_map[k] = (float(pv), err_clean, f"PDS NEOWISE V2.0 ({fpath.name})")

    return albedo_map


def parse_triaxial_extent(extent_str) -> tuple[float, float, float] | None:
    """Parse JPL SBDB triaxial extent string 'a x b x c' (in km) into (a, b, c)."""
    if pd.isna(extent_str):
        return None
    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(extent_str))
    if len(nums) >= 3:
        vals = tuple(float(x) for x in nums[:3])
        if all(v > 0 for v in vals):
            return vals
    return None


def compute_ellipsoid_density(
    gm_km3_s2: float,
    gm_sigma: float | None,
    extent_km: tuple[float, float, float],
    extent_sigma_km: tuple[float, float, float] | None,
) -> tuple[float, float, float, float]:
    """
    Compute bulk density (g/cm^3), 1-sigma uncertainty, mass (kg), and mass uncertainty
    from JPL SBDB GM (km^3/s^2) and triaxial ellipsoid axes (a, b, c in km):
      V = (4/3) * pi * (a/2) * (b/2) * (c/2) = (pi / 6) * a * b * c  [km^3]
      M = GM / G  [kg]
      rho = (M / V) * 1e-12  [g/cm^3]
    Propagates first-order relative uncertainties when all component sigmas are present.
    """
    a, b, c = extent_km
    vol_km3 = (np.pi / 6.0) * a * b * c
    mass_kg = gm_km3_s2 / G_KM3_KG_S2
    rho_gcm3 = (mass_kg / vol_km3) * 1e-12

    mass_err_kg = np.nan
    if gm_sigma is not None and np.isfinite(gm_sigma) and gm_sigma > 0:
        mass_err_kg = gm_sigma / G_KM3_KG_S2

    rho_err_gcm3 = np.nan
    if (
        gm_sigma is not None
        and np.isfinite(gm_sigma)
        and gm_sigma > 0
        and extent_sigma_km is not None
        and all(np.isfinite(s) and s > 0 for s in extent_sigma_km)
    ):
        sa, sb, sc = extent_sigma_km
        rel_var = (gm_sigma / gm_km3_s2) ** 2 + (sa / a) ** 2 + (sb / b) ** 2 + (sc / c) ** 2
        rho_err_gcm3 = float(rho_gcm3 * np.sqrt(rel_var))

    return float(rho_gcm3), rho_err_gcm3, float(mass_kg), float(mass_err_kg)


def query_sbdb_physical_uncertainties(
    sstr: str,
    cache: dict,
    offline: bool = False,
    ssl_ctx: ssl.SSLContext | None = None,
) -> dict:
    """
    Fetch JPL SBDB physical parameter uncertainties (GM_sigma, extent_sigma) from
    local cache or live JPL SBDB API using verified TLS certificates.
    """
    if sstr in cache:
        return cache[sstr]
    if offline:
        return {}

    url = f"https://ssd-api.jpl.nasa.gov/sbdb.api?sstr={urllib.parse.quote(sstr)}&phys-par=1"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AAS-Asteroid-Pipeline/1.0"})
        with urllib.request.urlopen(req, timeout=12, context=ssl_ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        phys_par = payload.get("phys_par", [])
        extracted = {}
        for item in phys_par:
            name = item.get("name")
            val = item.get("value")
            sig = item.get("sigma")
            if name in {"GM", "extent", "albedo"}:
                if val is not None:
                    extracted[name] = str(val)
                if sig is not None:
                    extracted[f"{name}_sigma"] = str(sig)
        cache[sstr] = extracted
        return extracted
    except Exception:
        return {}


def build_jpl_lookup(data_dir: Path, offline: bool = False) -> dict[str, dict]:
    """Build canonical lookup from jpl_bulk_pull.csv and cached/live SBDB uncertainties."""
    jpl_path = resolve_data_file("jpl_bulk_pull.csv", data_dir)
    if jpl_path is None:
        print("Warning: 'jpl_bulk_pull.csv' not found.")
        return {}

    print(f"Loading JPL SBDB catalog from '{jpl_path.name}'...")
    df_jpl = clean_nulls(pd.read_csv(jpl_path, low_memory=False))
    df_jpl.columns = [str(c).strip() for c in df_jpl.columns]

    cache_path = jpl_path.parent / "jpl_sbdb_phys_cache.json"
    cache: dict = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    ssl_ctx = ssl.create_default_context()
    jpl_map: dict[str, dict] = {}
    cache_dirty = False

    for _, row in df_jpl.iterrows():
        keys = []
        for col in ("pdes", "full_name"):
            if col in df_jpl.columns and pd.notna(row.get(col)):
                k = canonical_asteroid_key(str(row[col]))
                if k:
                    keys.append(k)
        if not keys:
            continue

        primary_key = keys[0]
        gm_val = pd.to_numeric(row.get("GM"), errors="coerce")
        ext_tuple = parse_triaxial_extent(row.get("extent"))

        rho_val, rho_err, mass_val, mass_err = np.nan, np.nan, np.nan, np.nan
        if pd.notna(gm_val) and gm_val > 0 and ext_tuple is not None:
            sstr = primary_key.split(":", 1)[1]
            was_cached = primary_key in cache or sstr in cache
            phys_extra = cache.get(primary_key) or query_sbdb_physical_uncertainties(
                sstr, cache, offline=offline, ssl_ctx=ssl_ctx
            )
            if not was_cached and phys_extra:
                cache_dirty = True

            gm_sig = pd.to_numeric(phys_extra.get("GM_sigma"), errors="coerce")
            ext_sig = parse_triaxial_extent(phys_extra.get("extent_sigma"))
            rho_val, rho_err, mass_val, mass_err = compute_ellipsoid_density(
                float(gm_val),
                float(gm_sig) if pd.notna(gm_sig) else None,
                ext_tuple,
                ext_sig,
            )

        alb_val = pd.to_numeric(row.get("albedo"), errors="coerce")
        alb_sig = pd.to_numeric(row.get("albedo_sigma"), errors="coerce")

        tax_val = np.nan
        for tcol in ("spec_B", "spec_T"):
            if tcol in df_jpl.columns and pd.notna(row.get(tcol)):
                t_str = str(row[tcol]).strip()
                if t_str:
                    tax_val = t_str
                    break

        entry = {
            "full_name": str(row["full_name"]).strip() if pd.notna(row.get("full_name")) else "",
            "rho": rho_val,
            "rho_err": rho_err,
            "mass": mass_val,
            "mass_err": mass_err,
            "albedo": float(alb_val) if (pd.notna(alb_val) and alb_val > 0) else np.nan,
            "albedo_err": float(alb_sig) if (pd.notna(alb_sig) and alb_sig > 0) else np.nan,
            "tax": tax_val,
        }

        for k in dict.fromkeys(keys):
            if k not in jpl_map:
                jpl_map[k] = entry

    if cache_dirty and not offline:
        try:
            cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
        except Exception:
            pass

    return jpl_map


def build_simda_lookup(data_dir: Path) -> dict[str, dict]:
    """
    Build ranked empirical lookup from SiMDA_260919.csv (excluding comets and
    rejected rank 'X' entries; never fabricating population/taxonomic density priors).
    """
    simda_path = resolve_data_file("SiMDA_260919.csv", data_dir)
    if simda_path is None:
        print("Warning: 'SiMDA_260919.csv' not found.")
        return {}

    df_s = clean_nulls(pd.read_csv(simda_path, low_memory=False))
    df_s.columns = [str(c).strip() for c in df_s.columns]
    if "DYN" in df_s.columns:
        df_s = df_s[df_s["DYN"].astype(str).str.upper() != "COM"].copy()

    simda_map: dict[str, dict] = {}
    for _, row in df_s.iterrows():
        keys = []
        if pd.notna(row.get("NUM")):
            try:
                num_int = int(float(row["NUM"]))
                if num_int > 0 and num_int != 134340:
                    keys.append(f"num:{num_int}")
            except Exception:
                pass
        if pd.notna(row.get("DESIGNATION")):
            k_d = canonical_asteroid_key(str(row["DESIGNATION"]))
            if k_d:
                keys.append(k_d)
        if not keys:
            continue

        rnk = str(row.get("RNK", "")).strip().upper()
        c_rnk = str(row.get("C_RNK", "")).strip().upper()
        bd = pd.to_numeric(row.get("BD"), errors="coerce")
        bd_e = pd.to_numeric(row.get("BD.E"), errors="coerce")
        mass = pd.to_numeric(row.get("MASS"), errors="coerce")
        m_e = pd.to_numeric(row.get("M.E"), errors="coerce")
        c_bd = pd.to_numeric(row.get("C_BD"), errors="coerce")
        c_bd_e = pd.to_numeric(row.get("C_BD.E"), errors="coerce")

        dens_entry = None
        if rnk != "X" and pd.notna(bd) and bd > 0:
            g_score = SIMDA_GRADE_ORDER.get(rnk, 5)
            has_err = 0 if (pd.notna(bd_e) and bd_e > 0) else 1
            rel_err = float(bd_e / bd) if has_err == 0 else np.inf
            dens_entry = {
                "_sort_key": (0, g_score, has_err, rel_err),
                "rho": float(bd),
                "rho_err": float(bd_e) if has_err == 0 else np.nan,
                "mass": float(mass) if (pd.notna(mass) and mass > 0) else np.nan,
                "mass_err": float(m_e) if (pd.notna(m_e) and m_e > 0) else np.nan,
                "source": "SiMDA Kretlow (2020) Direct Compilation (BD)",
                "rank": rnk if rnk else np.nan,
            }
        elif c_rnk != "X" and pd.notna(c_bd) and c_bd > 0:
            g_score = SIMDA_GRADE_ORDER.get(c_rnk, 5)
            has_err = 0 if (pd.notna(c_bd_e) and c_bd_e > 0) else 1
            rel_err = float(c_bd_e / c_bd) if has_err == 0 else np.inf
            dens_entry = {
                "_sort_key": (1, g_score, has_err, rel_err),
                "rho": float(c_bd),
                "rho_err": float(c_bd_e) if has_err == 0 else np.nan,
                "mass": np.nan,
                "mass_err": np.nan,
                "source": "SiMDA Carry (2012) Direct Compilation (C_BD)",
                "rank": c_rnk if c_rnk else np.nan,
            }

        tax_val = np.nan
        for tcol in ("T.B", "T.T", "C_TAX", "T.D"):
            if tcol in df_s.columns and pd.notna(row.get(tcol)):
                t_str = str(row[tcol]).strip()
                if t_str:
                    tax_val = t_str
                    break

        for k in dict.fromkeys(keys):
            existing = simda_map.get(k)
            if existing is None:
                simda_map[k] = {"density": dens_entry, "tax": tax_val}
            else:
                if dens_entry is not None and (
                    existing["density"] is None or dens_entry["_sort_key"] < existing["density"]["_sort_key"]
                ):
                    existing["density"] = dens_entry
                if pd.isna(existing["tax"]) and pd.notna(tax_val):
                    existing["tax"] = tax_val

    return simda_map


def run_enrichment_pipeline(data_dir: Path = DEFAULT_DATA_DIR, offline: bool = False) -> None:
    input_csv = resolve_data_file("asteroid_dataset_2.csv", data_dir)
    if input_csv is None:
        print(f"Error: 'asteroid_dataset_2.csv' not found in '{data_dir}'. Run map_mithneos_files.py first.")
        return

    out_dir = input_csv.parent
    df = clean_nulls(pd.read_csv(input_csv, low_memory=False))

    # Exclude calibration stars, comets, and Pluto
    non_ast = df["Source_File"].apply(is_non_asteroid) | df["Asteroid_Name"].apply(is_non_asteroid)
    if non_ast.any():
        df = df[~non_ast].copy()

    ckeys = df["Source_File"].apply(canonical_asteroid_key)
    missing_k = ckeys == ""
    ckeys.loc[missing_k] = df.loc[missing_k, "Asteroid_Name"].apply(canonical_asteroid_key)
    df["_canonical_key"] = ckeys
    df = df[df["_canonical_key"] != ""].copy()

    demeo_map = load_demeotax_lookup(out_dir)
    jpl_map = build_jpl_lookup(out_dir, offline=offline)
    simda_map = build_simda_lookup(out_dir)
    neowise_map = load_neowise_radiometric_albedos(out_dir)

    wv_cols = sorted(
        [c for c in df.columns if c.startswith("Wv_")],
        key=lambda c: float(c.split("_")[1]),
    )
    for col in wv_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        df[col] = vals.where(np.isfinite(vals), np.nan)

    df["Mithneos_Id"] = df["Asteroid_Name"]
    df["Taxonomy_Source"] = np.nan
    df["Albedo_Uncertainty"] = np.nan
    df["Albedo_Source"] = np.nan
    df["Density_Source"] = np.nan
    df["Density_Quality_Rank"] = np.nan
    df["Mass_kg"] = np.nan
    df["Mass_Uncertainty_kg"] = np.nan
    if "Geometry_Source" not in df.columns:
        df["Geometry_Source"] = np.nan

    for idx, row in df.iterrows():
        ck = row["_canonical_key"]
        j_entry = jpl_map.get(ck, {})
        s_entry = simda_map.get(ck, {})

        # Standardize Asteroid_Name from JPL full_name when available
        if j_entry.get("full_name"):
            df.at[idx, "Asteroid_Name"] = j_entry["full_name"]

        # 1. Taxonomy provenance: DeMeo et al. (2009) -> SiMDA -> JPL SBDB -> existing
        if ck in demeo_map:
            df.at[idx, "Taxonomic_Type"] = demeo_map[ck]
            df.at[idx, "Taxonomy_Source"] = "DeMeo et al. (2009) demeotax.tab"
        elif pd.notna(s_entry.get("tax")):
            df.at[idx, "Taxonomic_Type"] = s_entry["tax"]
            df.at[idx, "Taxonomy_Source"] = "SiMDA Compilation"
        elif pd.notna(j_entry.get("tax")):
            df.at[idx, "Taxonomic_Type"] = j_entry["tax"]
            df.at[idx, "Taxonomy_Source"] = "JPL SBDB"
        elif pd.notna(row.get("Taxonomic_Type")):
            df.at[idx, "Taxonomy_Source"] = "MITHNEOS Header"

        # 2. Albedo provenance (paired strictly from same source): PDS NEOWISE V2.0 -> JPL SBDB -> existing
        if ck in neowise_map:
            pv, pv_err, alb_src = neowise_map[ck]
            df.at[idx, "Albedo"] = pv
            df.at[idx, "Albedo_Uncertainty"] = pv_err
            df.at[idx, "Albedo_Source"] = alb_src
        elif pd.notna(j_entry.get("albedo")):
            df.at[idx, "Albedo"] = j_entry["albedo"]
            df.at[idx, "Albedo_Uncertainty"] = j_entry.get("albedo_err", np.nan)
            df.at[idx, "Albedo_Source"] = "JPL SBDB"
        elif pd.notna(row.get("Albedo")) and float(row["Albedo"]) > 0:
            df.at[idx, "Albedo_Source"] = "MITHNEOS Header"

        # 3. Direct empirical bulk density: JPL SBDB GM+extent -> SiMDA Kretlow BD -> SiMDA Carry C_BD
        s_dens = s_entry.get("density")
        if pd.notna(j_entry.get("rho")) and j_entry["rho"] > 0:
            df.at[idx, "Bulk_Density_gcm3"] = j_entry["rho"]
            df.at[idx, "Bulk_Density_Uncertainty"] = j_entry.get("rho_err", np.nan)
            df.at[idx, "Mass_kg"] = j_entry.get("mass", np.nan)
            df.at[idx, "Mass_Uncertainty_kg"] = j_entry.get("mass_err", np.nan)
            df.at[idx, "Density_Source"] = "JPL SBDB Direct GM & Extent"
        elif s_dens is not None:
            df.at[idx, "Bulk_Density_gcm3"] = s_dens["rho"]
            df.at[idx, "Bulk_Density_Uncertainty"] = s_dens["rho_err"]
            df.at[idx, "Mass_kg"] = s_dens["mass"]
            df.at[idx, "Mass_Uncertainty_kg"] = s_dens["mass_err"]
            df.at[idx, "Density_Source"] = s_dens["source"]
            df.at[idx, "Density_Quality_Rank"] = s_dens["rank"]

    # Deduplicate to one intact observation run per asteroid, prioritizing spectral channel richness
    df["_n_chan"] = df[wv_cols].notna().sum(axis=1) if wv_cols else 0
    df["_has_geom"] = (df["Phase_Angle_deg"].notna() & df["Helio_Distance_AU"].notna()).astype(int)
    df["_has_dens"] = df["Bulk_Density_gcm3"].notna().astype(int)
    df["_has_alb"] = df["Albedo"].notna().astype(int)
    df["_has_tax"] = df["Taxonomic_Type"].notna().astype(int)

    df = df.sort_values(
        by=["_n_chan", "_has_geom", "_has_dens", "_has_alb", "_has_tax", "Source_File"],
        ascending=[False, False, False, False, False, True],
    )
    df_dedup = df.drop_duplicates(subset=["_canonical_key"], keep="first").copy()
    df_dedup = df_dedup.drop(
        columns=["_canonical_key", "_n_chan", "_has_geom", "_has_dens", "_has_alb", "_has_tax"]
    )

    out_csv = out_dir / "asteroid_data_3.csv"
    df_dedup.to_csv(out_csv, index=False, na_rep="")
    print(f"Saved '{out_csv}' ({len(df_dedup)} unique asteroids, one intact spectrum per asteroid).")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Enrich MITHNEOS observations with empirical JPL SBDB, NEOWISE, SiMDA, and Bus-DeMeo data."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to the Data directory (defaults to the script directory).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only local jpl_sbdb_phys_cache.json without making live JPL SBDB API requests.",
    )
    args = parser.parse_args()
    run_enrichment_pipeline(data_dir=args.data_dir.resolve(), offline=args.offline)


if __name__ == "__main__":
    main()