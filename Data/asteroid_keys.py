"""
asteroid_keys.py

Shared minor-planet identifier canonicalization, null-token sanitization,
non-asteroid filtering, and archive-portable path resolution for the Stage 1
MITHNEOS / JPL SBDB / NEOWISE / SiMDA asteroid compilation pipeline.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd


def clean_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize blank strings and literal 'nan'/'None'/'null'/'-' tokens to np.nan."""
    return df.replace(r"^\s*(nan|none|null|unknown|-)?\s*$", np.nan, regex=True)


def is_non_asteroid(identifier: str) -> bool:
    """
    Return True for MITHNEOS solar analog calibration stars (HD, HIP, ANA),
    comets (P/, C/, D/, X/, 10P/...), or dwarf planet 134340 Pluto.
    """
    if not isinstance(identifier, str):
        return False
    s = identifier.strip().lower()
    if not s:
        return False

    core = s[1:] if (s.startswith("a") and not s.startswith("au")) else s
    if re.match(r"^(hd|hip|ana)(?:[-_0-9]|\b)", core):
        return True
    if "pluto" in core or re.match(r"^134340\b", core):
        return True
    if re.match(r"^p\d{4}[a-z0-9]+", s) or re.match(r"^(\d+p|c|d|x)/", core):
        return True
    return False


def canonical_asteroid_key(raw_id) -> str:
    """
    Convert an asteroid filename, catalog label, or provisional designation into
    an exact, collision-free canonical identifier:
      - Numbered minor planets -> 'num:<int>' (e.g., 'a000433.sp15.txt' -> 'num:433')
      - Provisional designations -> 'prov:<year><letters><num>' (e.g., 'au2005JE46n1.sp47.txt' -> 'prov:2005je46')
    Returns '' for missing values, calibration stars, comets, and Pluto.
    """
    if pd.isna(raw_id):
        return ""
    s = str(raw_id).strip()
    if not s or s.lower() in {"nan", "none", "null", "unknown"} or is_non_asteroid(s):
        return ""

    # Strip MITHNEOS spectral run suffixes (.sp68.txt, .dp08.txt, .dm12.txt)
    base = re.sub(r"\.(sp|dp|dm)\d+[a-z0-9]*\.txt$", "", s, flags=re.IGNORECASE)
    base = re.sub(r"\.txt$", "", base, flags=re.IGNORECASE).strip()

    # MITHNEOS unnumbered provisional filename ('au2005JE46n1')
    if re.match(r"^au\d{4}", base, flags=re.IGNORECASE):
        core = re.sub(r"(-obs[a-z0-9]+|subm|[np]\d+)$", "", base[2:], flags=re.IGNORECASE)
        m_prov = re.match(r"^(\d{4})([a-z]{1,2})(\d*)$", core, flags=re.IGNORECASE)
        if m_prov:
            yr, let, num = m_prov.groups()
            num_norm = str(int(num)) if num else ""
            return f"prov:{yr}{let.lower()}{num_norm}"

    # MITHNEOS numbered asteroid filename ('a000006')
    if re.match(r"^a\d+", base, flags=re.IGNORECASE):
        core = re.sub(r"(-obs[a-z0-9]+|subm|[np]\d+)$", "", base[1:], flags=re.IGNORECASE)
        if core.isdigit():
            val = int(core)
            if val > 0 and val != 134340:
                return f"num:{val}"

    # Standard catalog strings: '(433) Eros', '433 Eros (A898 PA)', '433', '1999 RQ36'
    cleaned = re.sub(r"[()]", " ", base).strip()
    tokens = cleaned.split()
    if tokens and tokens[0].isdigit():
        val = int(tokens[0])
        if val > 0 and val != 134340 and (len(tokens) == 1 or val < 1800 or val > 2100):
            return f"num:{val}"

    m_prov_str = re.search(r"\b(\d{4})\s*([a-z]{1,2})(\d*)\b", cleaned, flags=re.IGNORECASE)
    if m_prov_str:
        yr, let, num = m_prov_str.groups()
        num_norm = str(int(num)) if num else ""
        return f"prov:{yr}{let.lower()}{num_norm}"

    return ""


def resolve_data_file(filename: str, data_dir: Path) -> Path | None:
    """
    Locate a data file in Data/, Data/data/, Data/mithneos/, or a flat archive root.
    Returns None if not found.
    """
    candidates = [
        data_dir / filename,
        data_dir / "data" / filename,
        data_dir / "mithneos" / filename,
        data_dir.parent / filename,
    ]
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None