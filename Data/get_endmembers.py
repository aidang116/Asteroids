"""
Compile or validate USGS splib07 and RELAB mineral/meteorite reflectance spectra
on a uniform 161-channel VNIR wavelength grid (0.4000--2.5000 um).

Outputs (written in the same directory as this script):
- endmembers_stony_metallic.csv
- endmembers_primitive_aqueous.csv
- endmembers_library_readme.csv

References:
- Kokaly et al. (2017), USGS Spectral Library Version 7, Data Series 1035
- Pieters & Hiroi (2004), LPSC XXXV, Abstract 1720 (RELAB)
"""

import argparse
import io
import os
from pathlib import Path
import re
import zipfile
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

SCRIPT_DIR = Path(__file__).resolve().parent

SKIP_DIRS = {
    ".git",
    ".Trash",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "mithneos",
    "errorbars",
}

SKIP_SUBSTRINGS = (
    "errorbar",
    "bandpass",
    "readme",
    "license",
    "asteroid_data",
    "asteroid_dataset",
    "asteroid_analysis",
    "jpl_bulk",
    "neowise",
    "simda",
    "endmembers_",
)

BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".pdf",
    ".exe", ".dll", ".so", ".dylib", ".pyc", ".pyo", ".whl",
    ".xlsx", ".xls", ".ods", ".doc", ".docx",
    ".py", ".md", ".m", ".tex", ".bib", ".json", ".html", ".xml", ".cff",
}

RELAB_SAMPLES = {
    "Olivine_Fa50_Fe": r"c1ol02(?![0-9])",
    "Orthopyroxene_En86": r"c1pp01(?![0-9])",
    "Pigeonite_LowCa": r"c1dd155(?![0-9])",
    "Mg_Al_Spinel": r"c1sp01(?![0-9])",
    "Iron Powder": r"casc06(?![0-9])",
    "Troilite_FeS": r"cbea01(?![0-9])",
    "Saponite_Smectite": r"c[12]jb260(?![0-9])",
    "Cronstedtite_FePhyllosilicate": r"cacr21(?![0-9])",
    "Epsomite_Mg_Sulfate": r"c1jb366(?![0-9])",
    "Magnesite_Carbonate": r"cacb06(?![0-9])",
    "Carbonaceous_Matrix": r"caca00(?![0-9])",
}

USGS_SAMPLES = {
    "Diopside_HighCa": r"diopside.*hs15[._]?3b",
    "Dolomite_Carbonate": r"dolomite.*hs102[._]?3b",
    "Magnetite_Fe3O4": r"magnetite.*hs195[._]?3b",
    "Water_Ice_H2O": r"(?:h2o[-_]?ice|frost|snow).*(?:asd|beck|gds136)|(?:gds136).*(?:h2o|ice)",
    "Phyllosilicate_Serpentine": r"serpentine.*hs318[._]?3b",
    "Plagioclase_Anorthite": r"anorthite.*hs201[._]?3b",
    "Clinopyroxene_Augite": r"augite.*ws588|ws588.*augite",
    "Olivine_Fo90_Mg": r"olivine.*gds71|gds71.*olivine",
}

STONY_MINERALS = {
    "Olivine_Fo90_Mg",
    "Olivine_Fa50_Fe",
    "Orthopyroxene_En86",
    "Pigeonite_LowCa",
    "Clinopyroxene_Augite",
    "Diopside_HighCa",
    "Plagioclase_Anorthite",
    "Mg_Al_Spinel",
    "Iron Powder",
    "FeNi_Metal_Kamacite",
    "Troilite_FeS",
    "Dolomite_Carbonate",
    "Magnetite_Fe3O4",
}

WAVELENGTH_COLS = [f"Wv_{w:.4f}" for w in np.linspace(0.4000, 2.5000, 161)]
TARGET_WAVELENGTHS = np.array([float(c[3:]) for c in WAVELENGTH_COLS])


def has_full_vnir_coverage(interp: np.ndarray) -> bool:
    """Verify spectrum spans both visible and near-infrared channels without half-range gaps."""
    finite = np.isfinite(interp)
    if np.sum(finite) < 150:
        return False
    valid_w = TARGET_WAVELENGTHS[finite]
    return bool(valid_w.min() <= 0.45 and valid_w.max() >= 2.40)


def load_existing_endmembers(out_dir: Path) -> tuple[dict[str, dict], dict[str, dict[str, float]]]:
    """Load existing complete endmember rows and mineral densities from CSVs in out_dir."""
    existing_rows: dict[str, dict] = {}
    densities: dict[str, dict[str, float]] = {}

    for fname in ("endmembers_stony_metallic.csv", "endmembers_primitive_aqueous.csv"):
        path = out_dir / fname
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "mineral_name" not in df.columns:
            continue
        for _, row in df.iterrows():
            name = str(row["mineral_name"]).strip()
            if not name:
                continue
            dens = pd.to_numeric(row.get("density_gcm3", np.nan), errors="coerce")
            err = pd.to_numeric(row.get("density_err_gcm3", np.nan), errors="coerce")
            if np.isfinite(dens):
                densities[name] = {
                    "density": float(dens),
                    "err": float(err) if np.isfinite(err) else np.nan,
                }
            spec = np.array([pd.to_numeric(row.get(c, np.nan), errors="coerce") for c in WAVELENGTH_COLS], dtype=float)
            if has_full_vnir_coverage(spec):
                existing_rows[name] = row.to_dict()

    return existing_rows, densities


def iter_candidate_files(search_roots: list[Path]):
    """Yield (source_id, rel_path, open_fn) for candidate files and .zip members."""
    visited = set()

    for root in search_roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for fn in filenames:
                if fn.startswith(("._", ".")):
                    continue
                full_path = Path(dirpath) / fn
                try:
                    real_path = full_path.resolve()
                except OSError:
                    real_path = full_path
                if real_path in visited:
                    continue
                visited.add(real_path)

                fn_lower = fn.lower()
                ext = os.path.splitext(fn_lower)[1]
                if fn_lower.endswith(".zip"):
                    try:
                        with zipfile.ZipFile(full_path, "r") as zf:
                            for info in zf.infolist():
                                if info.is_dir():
                                    continue
                                member_name = os.path.basename(info.filename)
                                if not member_name or member_name.startswith(("._", ".")):
                                    continue
                                m_lower = member_name.lower()
                                if os.path.splitext(m_lower)[1] in BINARY_EXTENSIONS:
                                    continue
                                if any(s in m_lower for s in SKIP_SUBSTRINGS):
                                    continue

                                def make_zip_opener(zp=full_path, mem=info.filename):
                                    def _open():
                                        with zipfile.ZipFile(zp, "r") as zh:
                                            data = zh.read(mem)
                                        return io.StringIO(data.decode("latin-1", errors="ignore"))
                                    return _open

                                yield f"{full_path}::{info.filename}", info.filename, make_zip_opener()
                    except Exception:
                        continue
                else:
                    if ext in BINARY_EXTENSIONS:
                        continue
                    if any(s in fn_lower for s in SKIP_SUBSTRINGS):
                        continue

                    def make_file_opener(fp=full_path):
                        def _open():
                            return open(fp, "r", encoding="latin-1", errors="ignore")
                        return _open

                    yield str(full_path), str(full_path), make_file_opener()


def parse_usgs_wavelengths(open_fn) -> np.ndarray:
    waves = []
    try:
        with open_fn() as f:
            for idx, line in enumerate(f):
                s = line.strip()
                if not s or idx == 0 or s.startswith(("#", ";", "Record=", "Name:")):
                    continue
                try:
                    val = float(s)
                    if val > 0:
                        waves.append(val)
                except ValueError:
                    continue
    except Exception:
        return np.array([], dtype=float)
    return np.array(waves, dtype=float)


def parse_usgs_spectrum(source_id: str, open_fn, wavelength_grids: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse a USGS splib07 single-column reflectance spectrum, preserving channel
    positions of -1.23e34 deleted-band sentinels during wavelength grid matching.
    """
    raw_vals = []
    try:
        with open_fn() as f:
            for idx, line in enumerate(f):
                s = line.strip()
                if not s or idx == 0 or "Record=" in s or "Name:" in s:
                    continue
                try:
                    raw_vals.append(float(s))
                except ValueError:
                    continue
    except Exception:
        return np.array([]), np.array([])

    refl_arr = np.array(raw_vals, dtype=float)
    n_pts = len(refl_arr)
    if n_pts == 0:
        return np.array([]), np.array([])

    fname_upper = os.path.basename(source_id.split("::")[-1]).upper()
    matching_len = [(gname, gvals) for gname, gvals in wavelength_grids if len(gvals) == n_pts]

    matched_grid = None
    for token in re.findall(r"[A-Z0-9]+", fname_upper):
        if len(token) < 3 or token in {"SPLIB07A", "SPLIB07B", "AREF", "RREF", "TXT"}:
            continue
        for gname, gvals in matching_len:
            if token in gname:
                matched_grid = gvals
                break
        if matched_grid is not None:
            break

    if matched_grid is None:
        for family in ("BECK", "ASD", "NIC"):
            if family in fname_upper:
                for gname, gvals in matching_len:
                    if family in gname:
                        matched_grid = gvals
                        break
            if matched_grid is not None:
                break

    if matched_grid is None and len(matching_len) == 1:
        matched_grid = matching_len[0][1]

    if matched_grid is None:
        return np.array([]), np.array([])

    valid = np.isfinite(matched_grid) & np.isfinite(refl_arr) & (matched_grid > 0) & (refl_arr > -1e30)
    return matched_grid[valid], refl_arr[valid]


def parse_relab_spectrum(open_fn) -> tuple[np.ndarray, np.ndarray]:
    waves, refl = [], []
    try:
        with open_fn() as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith(("#", ";", "!", "Name:", "Dataset:", "Description:")):
                    continue
                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
                if len(nums) >= 2:
                    try:
                        w, r = float(nums[0]), float(nums[1])
                        if r > -1e30 and w > 0:
                            waves.append(w)
                            refl.append(r)
                    except ValueError:
                        continue
    except Exception:
        return np.array([]), np.array([])

    w_arr = np.array(waves, dtype=float)
    r_arr = np.array(refl, dtype=float)
    if len(w_arr) > 0 and np.nanmedian(w_arr) > 50.0:
        w_arr = w_arr / 1000.0
    return w_arr, r_arr


def read_header_text(open_fn, max_lines: int = 25) -> str:
    lines = []
    try:
        with open_fn() as f:
            for _ in range(max_lines):
                line = f.readline()
                if not line:
                    break
                lines.append(line.strip().lower())
    except Exception:
        pass
    return " ".join(lines)


def resample_spectrum(raw_w: np.ndarray, raw_r: np.ndarray, target_w: np.ndarray) -> np.ndarray:
    mask = np.isfinite(raw_w) & np.isfinite(raw_r) & (raw_w > 0) & (raw_r >= 0)
    w_clean, r_clean = raw_w[mask], raw_r[mask]
    if len(w_clean) < 4:
        return np.full(len(target_w), np.nan)

    order = np.argsort(w_clean)
    w_sorted, r_sorted = w_clean[order], r_clean[order]
    unique_w, unique_idx = np.unique(w_sorted, return_index=True)
    unique_r = r_sorted[unique_idx]
    if len(unique_w) < 4:
        return np.full(len(target_w), np.nan)

    try:
        spline = CubicSpline(unique_w, unique_r, extrapolate=False)
        interp = spline(target_w)
        in_bounds = (target_w >= unique_w[0]) & (target_w <= unique_w[-1])
        interp[~in_bounds] = np.nan
        interp[in_bounds] = np.clip(interp[in_bounds], 0.0, 1.0)
        return interp
    except Exception:
        return np.full(len(target_w), np.nan)


def combine_relab_segments(segments: list[tuple[str, np.ndarray]]) -> tuple[str, np.ndarray]:
    """
    Select the single RELAB spectrum with full VNIR coverage if available, or
    stitch complementary VIS + NIR segments onto the 161-channel grid.
    """
    ranked = sorted(
        segments,
        key=lambda item: (
            0 if item[0].lower().startswith(("bkr", "c2")) else 1,
            -int(np.sum(np.isfinite(item[1]))),
            item[0],
        ),
    )

    best_id, best_spec = ranked[0]
    if has_full_vnir_coverage(best_spec) or len(ranked) == 1:
        return best_id, best_spec

    stack = np.vstack([spec for _, spec in ranked])
    with np.errstate(all="ignore"):
        merged = np.nanmean(stack, axis=0)
    merged_id = "+".join(sid for sid, _ in ranked)
    return merged_id, merged


def write_column_dictionary(columns: list[str], out_path: Path) -> None:
    meta = {
        "mineral_name": ("A32", "---", "", "Mineral or meteorite endmember identifier"),
        "density_gcm3": ("F8.4", "g/cm3", "?", "Laboratory mineral grain density"),
        "density_err_gcm3": ("F8.4", "g/cm3", "?", "1-sigma uncertainty on grain density"),
        "database_source": ("A16", "---", "", "Source spectral archive (USGS_Splib07 or RELAB)"),
        "sample_id": ("A64", "---", "", "Original archive sample or spectrum identifier"),
    }

    rows = []
    for idx, col in enumerate(columns, start=1):
        if col in meta:
            fmt, unit, null_flag, desc = meta[col]
        elif col.startswith("Wv_"):
            fmt, unit, null_flag = "F10.6", "---", "?"
            desc = f"Laboratory reflectance at {col[3:]} um"
        else:
            fmt, unit, null_flag, desc = "A32", "---", "?", col
        rows.append({
            "Col_Num": idx,
            "Column": col,
            "Format": fmt,
            "Units": unit,
            "Null_Flag": null_flag,
            "Description": desc,
        })

    pd.DataFrame(rows).to_csv(out_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate or rebuild mineral endmember spectral libraries.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recompile endmembers from local USGS splib07 and RELAB spectrum files.",
    )
    parser.add_argument(
        "--usgs-dir",
        type=Path,
        default=SCRIPT_DIR / "ASCIIdata_splib07b",
        help="Path to local USGS splib07 directory or zip (default: Data/ASCIIdata_splib07b).",
    )
    parser.add_argument("--relab-dir", type=Path, default=None, help="Optional path to local RELAB spectra directory.")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR, help="Output directory for endmember CSVs.")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    columns = ["mineral_name", "density_gcm3", "density_err_gcm3", "database_source", "sample_id"] + WAVELENGTH_COLS
    existing_rows, densities = load_existing_endmembers(out_dir)

    if not args.rebuild and args.relab_dir is None and not args.usgs_dir.exists() and existing_rows:
        stony_count = sum(1 for m in existing_rows if m in STONY_MINERALS)
        prim_count = len(existing_rows) - stony_count
        dict_path = out_dir / "endmembers_library_readme.csv"
        write_column_dictionary(columns, dict_path)
        print(
            f"Validated pre-compiled endmember libraries: {stony_count} stony/metallic, "
            f"{prim_count} primitive/aqueous ({len(existing_rows)} total)."
        )
        print(f"Wrote {dict_path.name}.")
        return

    search_roots = []
    for cand in (args.usgs_dir, args.relab_dir, SCRIPT_DIR, SCRIPT_DIR.parent, Path.cwd().resolve()):
        if cand is not None:
            resolved = cand.resolve()
            if resolved.exists() and resolved not in search_roots:
                search_roots.append(resolved)

    compiled: dict[str, dict] = {}

    usgs_spectra = []
    usgs_wave_files = []
    relab_files = []

    for source_id, rel_str, open_fn in iter_candidate_files(search_roots):
        path_lower = rel_str.lower()
        base_lower = os.path.basename(rel_str).lower()

        if "errorbar" in base_lower or "errorbar" in path_lower:
            continue

        if "wavelength" in base_lower:
            if "splib07" in base_lower or "splib07" in path_lower:
                usgs_wave_files.append((base_lower.upper(), open_fn))
            continue

        if base_lower.startswith("splib07"):
            usgs_spectra.append((source_id, base_lower, open_fn))
        elif "asciidata_splib07" not in path_lower:
            relab_files.append((source_id, path_lower, base_lower, open_fn))

    wavelength_grids = []
    for gname, open_fn in usgs_wave_files:
        gvals = parse_usgs_wavelengths(open_fn)
        if len(gvals) > 0:
            wavelength_grids.append((gname, gvals))

    # Prefer _AREF (absolute reflectance) and ASDFR/BECK full-VNIR instruments
    usgs_spectra.sort(
        key=lambda item: (
            0 if "_aref" in item[1] else 1,
            0 if "asd" in item[1] else (1 if "beck" in item[1] else 2),
            item[1],
        )
    )

    for mineral, pattern in USGS_SAMPLES.items():
        if mineral in compiled:
            continue
        for source_id, base_lower, open_fn in usgs_spectra:
            if not re.search(pattern, base_lower):
                continue
            raw_w, raw_r = parse_usgs_spectrum(source_id, open_fn, wavelength_grids)
            if len(raw_w) < 4:
                continue
            interp = resample_spectrum(raw_w, raw_r, TARGET_WAVELENGTHS)
            if not has_full_vnir_coverage(interp):
                continue

            d_info = densities.get(mineral, {"density": np.nan, "err": np.nan})
            sample_id = os.path.splitext(os.path.basename(source_id.split("::")[-1]))[0]
            row = {
                "mineral_name": mineral,
                "density_gcm3": d_info["density"],
                "density_err_gcm3": d_info["err"],
                "database_source": "USGS_Splib07",
                "sample_id": sample_id,
            }
            for col, val in zip(WAVELENGTH_COLS, interp):
                row[col] = float(val) if np.isfinite(val) else np.nan
            compiled[mineral] = row
            print(f"[USGS] {sample_id} -> {mineral}")
            break

    relab_segments: dict[str, list[tuple[str, np.ndarray]]] = {m: [] for m in RELAB_SAMPLES}

    for source_id, path_lower, base_lower, open_fn in relab_files:
        matched_minerals = [
            m for m, pat in RELAB_SAMPLES.items()
            if re.search(pat, base_lower) or re.search(pat, path_lower)
        ]
        if not matched_minerals:
            header = read_header_text(open_fn)
            if header:
                matched_minerals = [m for m, pat in RELAB_SAMPLES.items() if re.search(pat, header)]

        if not matched_minerals:
            continue

        raw_w, raw_r = parse_relab_spectrum(open_fn)
        if len(raw_w) < 4:
            continue

        interp = resample_spectrum(raw_w, raw_r, TARGET_WAVELENGTHS)
        if np.isnan(interp).all():
            continue

        sample_id = os.path.splitext(os.path.basename(source_id.split("::")[-1]))[0]
        for mineral in matched_minerals:
            relab_segments[mineral].append((sample_id, interp))

    for mineral, segments in relab_segments.items():
        if not segments:
            continue
        sample_id, interp = combine_relab_segments(segments)
        if not has_full_vnir_coverage(interp):
            valid_w = TARGET_WAVELENGTHS[np.isfinite(interp)]
            w_span = f"{valid_w.min():.2f}-{valid_w.max():.2f} um" if len(valid_w) else "empty"
            print(f"[WARN RELAB] {sample_id} -> {mineral} covers only {w_span} (need full 0.40-2.50 um).")
            continue

        d_info = densities.get(mineral, {"density": np.nan, "err": np.nan})
        row = {
            "mineral_name": mineral,
            "density_gcm3": d_info["density"],
            "density_err_gcm3": d_info["err"],
            "database_source": "RELAB",
            "sample_id": sample_id,
        }
        for col, val in zip(WAVELENGTH_COLS, interp):
            row[col] = float(val) if np.isfinite(val) else np.nan
        compiled[mineral] = row
        print(f"[RELAB] {sample_id} -> {mineral}")

    preserved = 0
    for mineral, row in existing_rows.items():
        if mineral not in compiled:
            compiled[mineral] = row
            preserved += 1

    stony_rows = [r for m, r in compiled.items() if m in STONY_MINERALS]
    prim_rows = [r for m, r in compiled.items() if m not in STONY_MINERALS]

    if stony_rows:
        stony_path = out_dir / "endmembers_stony_metallic.csv"
        pd.DataFrame(stony_rows, columns=columns).to_csv(stony_path, index=False, na_rep="")
        print(f"Wrote {stony_path.name} ({len(stony_rows)} rows).")

    if prim_rows:
        prim_path = out_dir / "endmembers_primitive_aqueous.csv"
        pd.DataFrame(prim_rows, columns=columns).to_csv(prim_path, index=False, na_rep="")
        print(f"Wrote {prim_path.name} ({len(prim_rows)} rows).")

    dict_path = out_dir / "endmembers_library_readme.csv"
    write_column_dictionary(columns, dict_path)
    print(f"Wrote {dict_path.name}.")

    if preserved:
        print(f"Compiled {len(compiled)} total endmembers ({preserved} preserved from existing CSVs).")
    else:
        print(f"Compiled all {len(compiled)} endmembers from raw spectra.")


if __name__ == "__main__":
    main()