"""
analyzer.py

Radiative-transfer spectral unmixing and macroporosity inversion engine for
visible-to-near-infrared (VNIR, 0.40-2.50 um) asteroid spectrophotometry.

Physical & Statistical Methodology:
1. Solar Phase-Reddening Correction: Applies the empirical albedo-dependent
   phase-reddening relation (Sanchez et al. 2012, Icarus, 220, 36) when solar
   phase angle (alpha) is reported, prior to band diagnostics and unmixing.
2. Continuum-Removed Band Diagnostics: Measures Band I (~0.70-1.35 um) and
   Band II (~1.65-2.45 um) continuum-removed band centers, fractional depths,
   and trapezoidal integrated Band Area Ratio (BAR = A_II / A_I; Cloutis et al.
   1986, JGR, 91, 11641).
3. Absolute Hapke Single-Scattering Albedo (SSA) Transformation: Scales 0.55 um-
   normalized asteroid reflectance spectra by visual geometric albedo (p_V) and
   converts both asteroid and unnormalized laboratory endmember spectra to
   isotropic Hapke SSA (w = 1 - ((1 - R) / (1 + 2R))^2; Hapke 1981, JGR, 86,
   3039, Eq. 37; Hapke 2012), neglecting opposition surge and anisotropic
   single-particle phase functions.
4. Standard Thermal Model (STM) Excess Downweighting: Computes subsolar
   equilibrium temperature T_ss using Bond albedo A_B = q * p_V (q = 0.290 +
   0.684 * G, G = 0.15; Bowell et al. 1989) and downweights NIR channels
   (> 1.8 um) when heliocentric distance is measured and T_ss > 280 K
   (Lebofsky et al. 1986, Icarus, 68, 239).
5. Fully Constrained Least Squares (FCLS) & Model Selection: Solves for
   non-negative endmember areal/volume fractions (sum f_j = 1), regolith-to-lab
   continuum scale c_0, and multiplicative continuum slope exp(+S * (lambda - 0.55))
   via SLSQP with pseudo-Huber loss and exact analytic gradients, evaluating
   goodness-of-fit (RMSE, reduced chi^2 using empirical second-difference
   channel noise, and second-order AICc with k = M + 1 free parameters) from
   true residuals.
6. Grain Density & Macroporosity Inversion: Computes composite grain density
   rho_grain = sum(f_j * rho_j) (under the equal effective grain-diameter
   assumption) and macroporosity Phi = 1 - rho_bulk / rho_grain with N_MC = 1000
   Monte Carlo uncertainty propagation (1-sigma std, P16, P84).
"""

import re
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=RuntimeWarning, module="scipy.optimize._slsqp_py")

_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))

SOLAR_CONSTANT_WM2 = 1361.0
STEFAN_BOLTZMANN = 5.670374419e-8
STM_BEAMING_ETA = 0.756
STM_EMISSIVITY = 0.90
DEFAULT_SLOPE_G = 0.15
PHASE_INTEGRAL_Q = 0.290 + 0.684 * DEFAULT_SLOPE_G

STONY_SILICATE_TAXA = {
    "S", "SA", "SQ", "SR", "SV", "SW",
    "Q", "V", "A", "O", "R", "L", "LD", "K",
}

PRIMITIVE_AQUEOUS_METALLIC_TAXA = {
    "C", "CB", "CG", "CGH", "CH",
    "B", "F", "G", "P", "D", "T",
    "M", "E", "X", "XC", "XE", "XK", "XN",
}


class AsteroidAnalyzer:
    """Spectral unmixing and grain-density / macroporosity analyzer."""

    def __init__(self, df_stony: pd.DataFrame, df_prim: pd.DataFrame) -> None:
        self.df_stony = df_stony.reset_index(drop=True)
        self.df_prim = df_prim.reset_index(drop=True)

        wv_cols = sorted(
            [c for c in self.df_stony.columns if c.startswith("Wv_")],
            key=lambda c: float(c.split("_")[1]),
        )
        self.wv_cols = wv_cols
        self.wavelengths = np.array([float(c.split("_")[1]) for c in wv_cols], dtype=float)
        self.w_shift = self.wavelengths - 0.55
        self.norm_idx = int(np.argmin(np.abs(self.wavelengths - 0.55)))

        # Unnormalized laboratory endmember matrices (n_endmembers, n_channels)
        self.E_stony_refl = self.df_stony[self.wv_cols].to_numpy(dtype=float)
        self.E_prim_refl = self.df_prim[self.wv_cols].to_numpy(dtype=float)

        self.E_stony_ssa = self.reflectance_to_ssa(self.E_stony_refl)
        self.E_prim_ssa = self.reflectance_to_ssa(self.E_prim_refl)

        # Empirical high-pass channel noise for laboratory endmember spectra
        self.E_stony_ssa_err = self._estimate_matrix_channel_noise(self.E_stony_ssa)
        self.E_prim_ssa_err = self._estimate_matrix_channel_noise(self.E_prim_ssa)

        self.dens_stony = pd.to_numeric(self.df_stony["density_gcm3"], errors="coerce").to_numpy(dtype=float)
        self.dens_stony_err = np.nan_to_num(
            pd.to_numeric(self.df_stony["density_err_gcm3"], errors="coerce").to_numpy(dtype=float),
            nan=0.0,
        )
        self.names_stony = self.df_stony["mineral_name"].astype(str).tolist()

        self.dens_prim = pd.to_numeric(self.df_prim["density_gcm3"], errors="coerce").to_numpy(dtype=float)
        self.dens_prim_err = np.nan_to_num(
            pd.to_numeric(self.df_prim["density_err_gcm3"], errors="coerce").to_numpy(dtype=float),
            nan=0.0,
        )
        self.names_prim = self.df_prim["mineral_name"].astype(str).tolist()

    @staticmethod
    def reflectance_to_ssa(R: np.ndarray) -> np.ndarray:
        """
        Convert absolute directional-hemispherical reflectance R to Hapke (1981)
        isotropic single-scattering albedo w = 1 - ((1 - R) / (1 + 2R))^2.
        """
        R_arr = np.asarray(R, dtype=float)
        out = np.full_like(R_arr, np.nan, dtype=float)
        valid = np.isfinite(R_arr)
        R_clip = np.clip(R_arr[valid], 0.0, 0.9999)
        gamma = (1.0 - R_clip) / (1.0 + 2.0 * R_clip)
        out[valid] = 1.0 - gamma ** 2
        return out

    @staticmethod
    def estimate_spectrum_channel_noise(y: np.ndarray, floor: float = 1e-4) -> float:
        """
        Estimate white channel noise via second-difference variance
        sigma^2 = sum((y_{i+2} - 2*y_{i+1} + y_i)^2) / (6 * (N - 2)),
        suppressing broad mineral absorption features.
        """
        valid = y[np.isfinite(y)]
        if len(valid) < 5:
            return floor
        d2 = np.diff(valid, n=2)
        sigma = float(np.sqrt(np.mean(d2 ** 2) / 6.0))
        if not np.isfinite(sigma) or sigma < floor:
            return floor
        return sigma

    def _estimate_matrix_channel_noise(self, mat: np.ndarray, floor: float = 1e-4) -> np.ndarray:
        errs = np.empty(mat.shape[0], dtype=float)
        for idx in range(mat.shape[0]):
            errs[idx] = self.estimate_spectrum_channel_noise(mat[idx], floor=floor)
        return errs

    @staticmethod
    def calculate_phase_reddening_coefficient(albedo: float) -> float:
        """
        Empirical albedo-dependent phase-reddening slope coefficient beta
        (um^-1 deg^-1) calibrated to Sanchez et al. (2012, Icarus, 220, 36).
        """
        if not np.isfinite(albedo) or albedo <= 0.0:
            return 0.0025
        pv_clip = float(np.clip(albedo, 0.04, 0.45))
        frac = (pv_clip - 0.04) / (0.45 - 0.04)
        return float(0.0010 + frac * (0.0045 - 0.0010))

    def apply_phase_reddening_correction(
        self,
        y_norm: np.ndarray,
        albedo: float,
        phase_angle_deg: float,
        norm_idx_used: int,
    ) -> tuple[np.ndarray, int]:
        """Correct normalized reflectance spectrum to zero phase angle (alpha = 0 deg)."""
        if not np.isfinite(phase_angle_deg) or phase_angle_deg <= 0.0:
            return y_norm.copy(), 0

        beta = self.calculate_phase_reddening_coefficient(albedo)
        denom = np.maximum(1.0 + beta * float(phase_angle_deg) * self.w_shift, 0.25)
        y_corr = y_norm / denom

        anchor_val = y_corr[norm_idx_used]
        if np.isfinite(anchor_val) and anchor_val > 0.0:
            y_corr = y_corr / anchor_val
        return y_corr, 1

    def calculate_thermal_emission_weights(
        self,
        albedo: float,
        helio_dist_au: float,
    ) -> tuple[np.ndarray, float, int]:
        """
        Downweight NIR thermal excess (> 1.8 um) under the Standard Thermal Model
        (Lebofsky et al. 1986) when heliocentric distance is measured and T_ss > 280 K.
        """
        weights = np.ones_like(self.wavelengths, dtype=float)
        if not np.isfinite(helio_dist_au) or helio_dist_au <= 0.0 or not np.isfinite(albedo):
            return weights, np.nan, 0

        bond_albedo = float(np.clip(PHASE_INTEGRAL_Q * albedo, 0.0, 0.95))
        t_ss = (
            ((1.0 - bond_albedo) * SOLAR_CONSTANT_WM2)
            / (STM_BEAMING_ETA * STM_EMISSIVITY * STEFAN_BOLTZMANN * (helio_dist_au ** 2))
        ) ** 0.25

        if not np.isfinite(t_ss) or t_ss <= 280.0:
            return weights, float(t_ss), 0

        nir_mask = self.wavelengths > 1.80
        excess_scale = np.clip((t_ss - 280.0) / 140.0, 0.0, 1.0)
        ramp = np.clip((self.wavelengths[nir_mask] - 1.80) / 0.70, 0.0, 1.0)
        weights[nir_mask] = np.maximum(0.15, 1.0 - 0.85 * excess_scale * (ramp ** 2))
        return weights, float(t_ss), 1

    def compute_band_parameters(self, y_norm: np.ndarray) -> tuple[float, float, float, float, float]:
        """
        Compute continuum-removed Band I (~1 um) and Band II (~2 um) centers,
        fractional depths, and integrated Band Area Ratio (BAR = A_II / A_I).
        """
        wv = self.wavelengths
        valid = np.isfinite(y_norm) & (y_norm > 0.0)
        if np.sum(valid) < 10:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        def _measure_band(
            left_rng: tuple[float, float],
            right_rng: tuple[float, float],
            band_rng: tuple[float, float],
        ) -> tuple[float, float, float]:
            m_left = valid & (wv >= left_rng[0]) & (wv <= left_rng[1])
            m_right = valid & (wv >= right_rng[0]) & (wv <= right_rng[1])
            m_band = valid & (wv >= band_rng[0]) & (wv <= band_rng[1])
            if np.sum(m_left) < 1 or np.sum(m_right) < 1 or np.sum(m_band) < 3:
                return np.nan, np.nan, np.nan

            idx_l = np.where(m_left)[0][int(np.nanargmax(y_norm[m_left]))]
            idx_r = np.where(m_right)[0][int(np.nanargmax(y_norm[m_right]))]
            w1, r1 = wv[idx_l], y_norm[idx_l]
            w2, r2 = wv[idx_r], y_norm[idx_r]
            if w2 <= w1:
                return np.nan, np.nan, np.nan

            wb = wv[m_band]
            rb = y_norm[m_band]
            cont = r1 + (r2 - r1) * (wb - w1) / (w2 - w1)
            good_c = cont > 0.0
            if np.sum(good_c) < 3:
                return np.nan, np.nan, np.nan

            wb = wb[good_c]
            ratio = rb[good_c] / cont[good_c]
            min_i = int(np.argmin(ratio))
            center = float(wb[min_i])
            depth = float(max(0.0, 1.0 - ratio[min_i]))
            absorption = np.maximum(0.0, 1.0 - ratio)
            area = float(_TRAPEZOID(absorption, wb))
            return center, depth, area

        c1, d1, a1 = _measure_band((0.66, 0.78), (1.30, 1.56), (0.72, 1.36))
        c2, d2, a2 = _measure_band((1.48, 1.76), (2.34, 2.50), (1.65, 2.46))

        if np.isfinite(d1) and d1 <= 0.01:
            c1 = np.nan
            a1 = 0.0
        if np.isfinite(d2) and d2 <= 0.01:
            c2 = np.nan
            a2 = 0.0

        if np.isfinite(a1) and a1 > 0.002 and np.isfinite(a2):
            bar = float(a2 / a1)
        else:
            bar = np.nan

        return c1, c2, d1, d2, bar

    def fcls_unmix_weathered_ssa(
        self,
        y_ssa: np.ndarray,
        E_ssa: np.ndarray,
        weights: np.ndarray,
        valid_mask: np.ndarray,
        delta: float = 0.015,
        init_guess: tuple[np.ndarray, float, float] | None = None,
    ) -> tuple[np.ndarray, float, float, np.ndarray]:
        """
        Fully Constrained Least Squares (FCLS) unmixing in Hapke SSA space:
          w_model(lambda) = c_0 * (sum_j f_j * E_ssa,j(lambda)) * exp(S * (lambda - 0.55))
        subject to f_j >= 0, sum_j f_j = 1, c_0 in [0.20, 5.00], and S in [-0.30, 1.20] um^-1.
        Uses exact analytic objective and constraint Jacobians for rapid SLSQP convergence.
        """
        y_v = y_ssa[valid_mask]
        E_v = E_ssa[:, valid_mask]
        w_v = weights[valid_mask]
        ws_v = self.w_shift[valid_mask]

        n_endmembers = E_v.shape[0]
        f0 = np.full(n_endmembers, 1.0 / n_endmembers, dtype=float)
        c0_init = float(np.clip(np.nanmedian(y_v) / max(1e-4, np.nanmedian(f0 @ E_v)), 0.25, 4.0))

        bounds = [(0.0, 1.0)] * n_endmembers + [(0.20, 5.00), (-0.30, 1.20)]
        eq_jac = np.concatenate([np.ones(n_endmembers, dtype=float), [0.0, 0.0]])
        constraints = [{
            "type": "eq",
            "fun": lambda p: float(np.sum(p[:n_endmembers]) - 1.0),
            "jac": lambda p: eq_jac,
        }]

        delta_sq = delta * delta

        def obj_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
            f = p[:n_endmembers]
            c0 = p[n_endmembers]
            s_slope = p[n_endmembers + 1]

            mix = f @ E_v
            exponent = s_slope * ws_v
            in_clip = (exponent > -5.0) & (exponent < 5.0)
            exp_term = np.exp(np.clip(exponent, -5.0, 5.0))

            pred = c0 * mix * exp_term
            res = y_v - pred
            denom = np.sqrt(1.0 + (res / delta) ** 2)
            loss = float(np.sum(w_v * delta_sq * (denom - 1.0)))

            # d(loss)/d(pred) = -w_v * res / sqrt(1 + (res / delta)^2)
            d_pred = -w_v * (res / denom)
            grad = np.empty_like(p)
            grad[:n_endmembers] = E_v @ (d_pred * c0 * exp_term)
            grad[n_endmembers] = float(np.sum(d_pred * mix * exp_term))
            grad[n_endmembers + 1] = float(np.sum(d_pred * pred * np.where(in_clip, ws_v, 0.0)))
            return loss, grad

        if init_guess is not None:
            f_init, c_init, s_init = init_guess
            starts = [np.concatenate([f_init, [c_init, s_init]])]
        else:
            starts = [np.concatenate([f0, [c0_init, s]]) for s in (0.0, 0.15, -0.08)]

        best_res = None
        for p0 in starts:
            opt = minimize(
                obj_and_grad,
                p0,
                method="SLSQP",
                jac=True,
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 300, "ftol": 1e-9},
            )
            if best_res is None or (np.isfinite(opt.fun) and opt.fun < best_res.fun):
                best_res = opt

        if best_res is None or not np.all(np.isfinite(best_res.x)):
            f_best = f0.copy()
            c0_best = c0_init
            s_best = 0.0
        else:
            f_best = np.clip(best_res.x[:n_endmembers], 0.0, 1.0)
            f_sum = float(np.sum(f_best))
            f_best = f_best / f_sum if f_sum > 0.0 else f0.copy()
            c0_best = float(np.clip(best_res.x[n_endmembers], 0.20, 5.00))
            s_best = float(np.clip(best_res.x[n_endmembers + 1], -0.30, 1.20))

        full_model = c0_best * (f_best @ E_ssa) * np.exp(np.clip(s_best * self.w_shift, -5.0, 5.0))
        return f_best, c0_best, s_best, full_model

    @staticmethod
    def _compute_aicc(rss_unweighted: float, n_obs: int, k_free: int) -> float:
        """Second-order corrected Akaike Information Criterion (Burnham & Anderson 2002)."""
        if n_obs <= k_free + 1 or rss_unweighted <= 0.0 or not np.isfinite(rss_unweighted):
            return np.nan
        aic = n_obs * np.log(rss_unweighted / n_obs) + 2.0 * k_free
        correction = (2.0 * k_free * (k_free + 1.0)) / (n_obs - k_free - 1.0)
        return float(aic + correction)

    @staticmethod
    def _normalize_taxonomy(raw_tax: object) -> str:
        if raw_tax is None or (isinstance(raw_tax, float) and not np.isfinite(raw_tax)):
            return ""
        s = str(raw_tax).strip().upper()
        if s in {"", "NAN", "NONE", "UNKNOWN", "U", "-"}:
            return ""
        cleaned = re.sub(r"\(.*?\)", "", s).strip()
        return re.sub(r"[^A-Z]", "", cleaned)

    def _empty_result(
        self,
        name: str,
        tax_raw: str,
        dens_source: str,
        reason: str,
        bulk_dens: float = np.nan,
        bulk_err: float = np.nan,
    ) -> dict:
        return {
            "Asteroid_Name": name,
            "Status": "Excluded",
            "Exclusion_Reason": reason,
            "Taxonomic_Type": tax_raw,
            "Density_Source": dens_source,
            "Library_Used": "None",
            "N_Valid_Channels": 0,
            "RMSE_Fit": np.nan,
            "Chi2_Reduced": np.nan,
            "AICc": np.nan,
            "Phase_Correction_Applied": 0,
            "Subsolar_Temp_K": np.nan,
            "Thermal_Downweight_Applied": 0,
            "Albedo_Error_Propagated": 0,
            "Band_I_Center_um": np.nan,
            "Band_II_Center_um": np.nan,
            "Band_I_Depth": np.nan,
            "Band_II_Depth": np.nan,
            "BAR_Approx": np.nan,
            "Space_Weathering_Slope_S": np.nan,
            "Space_Weathering_Slope_Err": np.nan,
            "Space_Weathering_Slope_P16": np.nan,
            "Space_Weathering_Slope_P84": np.nan,
            "Grain_Density_gcm3": np.nan,
            "Grain_Density_Uncertainty": np.nan,
            "Grain_Density_P16": np.nan,
            "Grain_Density_P84": np.nan,
            "Bulk_Density_gcm3": bulk_dens,
            "Bulk_Density_Uncertainty": bulk_err,
            "Macroporosity": np.nan,
            "Macroporosity_Uncertainty": np.nan,
            "Macroporosity_P16": np.nan,
            "Macroporosity_P84": np.nan,
            "Macroporosity_Status": "Excluded",
            "Mineral_Abundances": {},
            "Mineral_Abundance_Errors": {},
            "Mineral_Abundances_P16": {},
            "Mineral_Abundances_P84": {},
        }

    def analyze_asteroid(
        self,
        row: dict,
        n_mc: int = 1000,
        random_seed: int = 42,
    ) -> dict:
        name = str(row.get("Asteroid_Name", "Unknown")).strip()
        tax_raw = "" if pd.isna(row.get("Taxonomic_Type")) else str(row.get("Taxonomic_Type")).strip()
        dens_source = "" if pd.isna(row.get("Density_Source")) else str(row.get("Density_Source")).strip()

        albedo = pd.to_numeric(row.get("Albedo"), errors="coerce")
        albedo_err = pd.to_numeric(row.get("Albedo_Uncertainty"), errors="coerce")
        helio_dist = pd.to_numeric(row.get("Helio_Distance_AU"), errors="coerce")
        phase_angle = pd.to_numeric(row.get("Phase_Angle_deg"), errors="coerce")
        bulk_dens = pd.to_numeric(row.get("Bulk_Density_gcm3"), errors="coerce")
        bulk_err = pd.to_numeric(row.get("Bulk_Density_Uncertainty"), errors="coerce")

        if not np.isfinite(albedo) or albedo <= 0.0 or albedo > 1.0:
            return self._empty_result(
                name, tax_raw, dens_source,
                "Missing or non-physical geometric albedo p_V",
                float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                float(bulk_err) if np.isfinite(bulk_err) else np.nan,
            )

        y_raw = np.array([pd.to_numeric(row.get(c), errors="coerce") for c in self.wv_cols], dtype=float)
        valid_raw = np.isfinite(y_raw) & (y_raw > 0.0)
        if np.sum(valid_raw) < 15:
            return self._empty_result(
                name, tax_raw, dens_source,
                "Insufficient valid spectral channels (< 15)",
                float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                float(bulk_err) if np.isfinite(bulk_err) else np.nan,
            )

        if valid_raw[self.norm_idx]:
            norm_idx_used = self.norm_idx
        else:
            vis_valid = np.where(valid_raw & (self.wavelengths <= 0.70))[0]
            if len(vis_valid) == 0:
                return self._empty_result(
                    name, tax_raw, dens_source,
                    "Missing visible normalization anchor (<= 0.70 um)",
                    float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                    float(bulk_err) if np.isfinite(bulk_err) else np.nan,
                )
            norm_idx_used = int(vis_valid[0])

        y_norm = y_raw / y_raw[norm_idx_used]

        # 1. Solar phase-reddening correction prior to diagnostics & unmixing
        y_corr, phase_applied = self.apply_phase_reddening_correction(
            y_norm, float(albedo), float(phase_angle), norm_idx_used
        )

        # 2. Continuum-removed Band I / Band II parameters and integrated BAR
        c1, c2, d1, d2, bar = self.compute_band_parameters(y_corr)

        # 3. Taxonomy- and bandpass-aware library routing
        tax_clean = self._normalize_taxonomy(tax_raw)
        has_vis = bool(np.any(valid_raw & (self.wavelengths <= 0.75)))
        has_nir = bool(np.any(valid_raw & (self.wavelengths >= 2.15)))

        if tax_clean in STONY_SILICATE_TAXA:
            if not (has_vis and has_nir):
                return self._empty_result(
                    name, tax_raw, dens_source,
                    "Stony silicate class lacks full VNIR coverage (0.75-2.15 um)",
                    float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                    float(bulk_err) if np.isfinite(bulk_err) else np.nan,
                )
            b1_ok = np.isfinite(d1) and d1 >= 0.015
            b2_ok = np.isfinite(d2) and d2 >= 0.015
            if not (b1_ok or b2_ok):
                return self._empty_result(
                    name, tax_raw, dens_source,
                    "Stony silicate spectrum lacks diagnostic 1 um or 2 um absorption band (< 1.5%)",
                    float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                    float(bulk_err) if np.isfinite(bulk_err) else np.nan,
                )
            route_mode = "stony"
        elif tax_clean in PRIMITIVE_AQUEOUS_METALLIC_TAXA:
            route_mode = "primitive"
        else:
            route_mode = "auto"

        # 4. Scale normalized spectrum to absolute reflectance via p_V and convert to Hapke SSA
        y_abs_refl = y_corr * float(albedo)
        y_ssa = self.reflectance_to_ssa(y_abs_refl)
        sigma_obs_ssa = self.estimate_spectrum_channel_noise(y_ssa, floor=1e-4)

        # 5. Compute STM thermal downweighting
        weights, t_ss, thermal_applied = self.calculate_thermal_emission_weights(
            float(albedo), float(helio_dist)
        )

        st_chan_ok = np.all(np.isfinite(self.E_stony_ssa), axis=0)
        pr_chan_ok = np.all(np.isfinite(self.E_prim_ssa), axis=0)
        valid_st = np.isfinite(y_ssa) & st_chan_ok
        valid_pr = np.isfinite(y_ssa) & pr_chan_ok

        # 6. Execute FCLS unmixing (k_free = (M - 1) + 2 = M + 1 free parameters)
        if route_mode == "stony":
            if np.sum(valid_st) < 15:
                return self._empty_result(
                    name, tax_raw, dens_source,
                    "Insufficient overlapping channels with stony endmember library",
                    float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                    float(bulk_err) if np.isfinite(bulk_err) else np.nan,
                )
            lib_used = "stony_metallic"
            f_best, c0_best, s_best, model_ssa = self.fcls_unmix_weathered_ssa(
                y_ssa, self.E_stony_ssa, weights, valid_st
            )
            valid_fit = valid_st
            E_lib = self.E_stony_ssa
            E_lib_err = self.E_stony_ssa_err
            dens_lib = self.dens_stony
            dens_lib_err = self.dens_stony_err
            names_lib = self.names_stony
            k_free = len(names_lib) + 1
            rss_unw = float(np.sum((y_ssa[valid_fit] - model_ssa[valid_fit]) ** 2))
            aicc = self._compute_aicc(rss_unw, int(np.sum(valid_fit)), k_free)

        elif route_mode == "primitive":
            if np.sum(valid_pr) < 15:
                return self._empty_result(
                    name, tax_raw, dens_source,
                    "Insufficient overlapping channels with primitive/aqueous endmember library",
                    float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                    float(bulk_err) if np.isfinite(bulk_err) else np.nan,
                )
            lib_used = "primitive_aqueous"
            f_best, c0_best, s_best, model_ssa = self.fcls_unmix_weathered_ssa(
                y_ssa, self.E_prim_ssa, weights, valid_pr
            )
            valid_fit = valid_pr
            E_lib = self.E_prim_ssa
            E_lib_err = self.E_prim_ssa_err
            dens_lib = self.dens_prim
            dens_lib_err = self.dens_prim_err
            names_lib = self.names_prim
            k_free = len(names_lib) + 1
            rss_unw = float(np.sum((y_ssa[valid_fit] - model_ssa[valid_fit]) ** 2))
            aicc = self._compute_aicc(rss_unw, int(np.sum(valid_fit)), k_free)

        else:
            valid_common = valid_st & valid_pr
            n_common = int(np.sum(valid_common))
            if n_common < 15:
                return self._empty_result(
                    name, tax_raw, dens_source,
                    "Insufficient shared channels for auto-AICc library selection",
                    float(bulk_dens) if np.isfinite(bulk_dens) else np.nan,
                    float(bulk_err) if np.isfinite(bulk_err) else np.nan,
                )
            f_st, c0_st, s_st, mod_st = self.fcls_unmix_weathered_ssa(
                y_ssa, self.E_stony_ssa, weights, valid_common
            )
            f_pr, c0_pr, s_pr, mod_pr = self.fcls_unmix_weathered_ssa(
                y_ssa, self.E_prim_ssa, weights, valid_common
            )
            rss_st = float(np.sum((y_ssa[valid_common] - mod_st[valid_common]) ** 2))
            rss_pr = float(np.sum((y_ssa[valid_common] - mod_pr[valid_common]) ** 2))
            aicc_st = self._compute_aicc(rss_st, n_common, len(self.names_stony) + 1)
            aicc_pr = self._compute_aicc(rss_pr, n_common, len(self.names_prim) + 1)

            choose_stony = np.isfinite(aicc_st) and (not np.isfinite(aicc_pr) or aicc_st <= aicc_pr)
            if choose_stony:
                lib_used = "stony_metallic (Auto-AICc)"
                E_lib = self.E_stony_ssa
                E_lib_err = self.E_stony_ssa_err
                dens_lib = self.dens_stony
                dens_lib_err = self.dens_stony_err
                names_lib = self.names_stony
                valid_fit = valid_st
                if int(np.sum(valid_st)) > n_common:
                    f_best, c0_best, s_best, model_ssa = self.fcls_unmix_weathered_ssa(
                        y_ssa, E_lib, weights, valid_st, init_guess=(f_st, c0_st, s_st)
                    )
                else:
                    f_best, c0_best, s_best, model_ssa = f_st, c0_st, s_st, mod_st
                k_free = len(names_lib) + 1
                rss_unw = float(np.sum((y_ssa[valid_fit] - model_ssa[valid_fit]) ** 2))
                aicc = self._compute_aicc(rss_unw, int(np.sum(valid_fit)), k_free)
            else:
                lib_used = "primitive_aqueous (Auto-AICc)"
                E_lib = self.E_prim_ssa
                E_lib_err = self.E_prim_ssa_err
                dens_lib = self.dens_prim
                dens_lib_err = self.dens_prim_err
                names_lib = self.names_prim
                valid_fit = valid_pr
                if int(np.sum(valid_pr)) > n_common:
                    f_best, c0_best, s_best, model_ssa = self.fcls_unmix_weathered_ssa(
                        y_ssa, E_lib, weights, valid_pr, init_guess=(f_pr, c0_pr, s_pr)
                    )
                else:
                    f_best, c0_best, s_best, model_ssa = f_pr, c0_pr, s_pr, mod_pr
                k_free = len(names_lib) + 1
                rss_unw = float(np.sum((y_ssa[valid_fit] - model_ssa[valid_fit]) ** 2))
                aicc = self._compute_aicc(rss_unw, int(np.sum(valid_fit)), k_free)

        # 7. Goodness-of-fit diagnostics from true SSA residuals
        n_valid_fit = int(np.sum(valid_fit))
        res_fit = y_ssa[valid_fit] - model_ssa[valid_fit]
        w_fit = weights[valid_fit]
        rmse_fit = float(np.sqrt(np.mean(res_fit ** 2)))
        eff_dof = max(1.0, float(np.sum(w_fit)) - float(k_free))
        chi2_red = float(np.sum(w_fit * ((res_fit / sigma_obs_ssa) ** 2)) / eff_dof)

        # 8. Composite grain density & macroporosity
        rho_grain = float(np.sum(f_best * dens_lib))
        has_bulk = np.isfinite(bulk_dens) and bulk_dens > 0.0
        has_bulk_err = np.isfinite(bulk_err) and bulk_err > 0.0
        has_alb_err = np.isfinite(albedo_err) and albedo_err > 0.0

        if not has_bulk:
            macro = np.nan
            macro_status = "No bulk density reported"
        elif bulk_dens > rho_grain:
            macro = np.nan
            macro_status = "Unconstrained (Bulk density exceeds grain density)"
        else:
            macro = float(1.0 - (bulk_dens / rho_grain))
            if has_bulk_err:
                macro_status = "Valid"
            else:
                macro_status = "Valid (Grain-density uncertainty only; bulk error unreported)"

        # 9. Monte Carlo uncertainty propagation (N_MC = 1000, warm-started from best-fit solution)
        rng = np.random.default_rng(random_seed)
        mc_f = np.empty((n_mc, len(names_lib)), dtype=float)
        mc_s = np.empty(n_mc, dtype=float)
        mc_rho_g = np.empty(n_mc, dtype=float)
        mc_macro = np.full(n_mc, np.nan, dtype=float)
        warm_start = (f_best, c0_best, s_best)

        for t in range(n_mc):
            if has_alb_err:
                alb_t = float(np.clip(rng.normal(albedo, albedo_err), 0.005, 0.99))
            else:
                alb_t = float(albedo)

            y_abs_t = y_corr * alb_t
            y_ssa_t = self.reflectance_to_ssa(y_abs_t)
            y_ssa_t[valid_fit] = np.clip(
                y_ssa_t[valid_fit] + rng.normal(0.0, sigma_obs_ssa, size=n_valid_fit),
                0.0,
                0.9999,
            )

            E_t = E_lib.copy()
            E_t[:, valid_fit] = np.clip(
                E_t[:, valid_fit]
                + rng.normal(0.0, E_lib_err[:, None], size=(len(names_lib), n_valid_fit)),
                0.0,
                0.9999,
            )

            f_t, _, s_t, _ = self.fcls_unmix_weathered_ssa(
                y_ssa_t, E_t, weights, valid_fit, init_guess=warm_start
            )
            dens_t = np.maximum(0.5, rng.normal(dens_lib, dens_lib_err))
            rho_g_t = float(np.sum(f_t * dens_t))

            mc_f[t] = f_t
            mc_s[t] = s_t
            mc_rho_g[t] = rho_g_t

            if has_bulk and np.isfinite(macro):
                if has_bulk_err:
                    rho_b_t = float(max(0.05, rng.normal(bulk_dens, bulk_err)))
                else:
                    rho_b_t = float(bulk_dens)
                mc_macro[t] = 1.0 - (rho_b_t / rho_g_t)

        abund_dict = {m: float(val) for m, val in zip(names_lib, f_best)}
        err_dict = {m: float(np.std(mc_f[:, j], ddof=1)) for j, m in enumerate(names_lib)}
        p16_dict = {m: float(np.percentile(mc_f[:, j], 16)) for j, m in enumerate(names_lib)}
        p84_dict = {m: float(np.percentile(mc_f[:, j], 84)) for j, m in enumerate(names_lib)}

        if np.isfinite(macro):
            macro_err = float(np.nanstd(mc_macro, ddof=1))
            macro_p16 = float(np.nanpercentile(mc_macro, 16))
            macro_p84 = float(np.nanpercentile(mc_macro, 84))
        else:
            macro_err = np.nan
            macro_p16 = np.nan
            macro_p84 = np.nan

        return {
            "Asteroid_Name": name,
            "Status": "Analyzed",
            "Exclusion_Reason": "None",
            "Taxonomic_Type": tax_raw,
            "Density_Source": dens_source,
            "Library_Used": lib_used,
            "N_Valid_Channels": n_valid_fit,
            "RMSE_Fit": rmse_fit,
            "Chi2_Reduced": chi2_red,
            "AICc": aicc,
            "Phase_Correction_Applied": phase_applied,
            "Subsolar_Temp_K": t_ss,
            "Thermal_Downweight_Applied": thermal_applied,
            "Albedo_Error_Propagated": 1 if has_alb_err else 0,
            "Band_I_Center_um": c1,
            "Band_II_Center_um": c2,
            "Band_I_Depth": d1,
            "Band_II_Depth": d2,
            "BAR_Approx": bar,
            "Space_Weathering_Slope_S": s_best,
            "Space_Weathering_Slope_Err": float(np.std(mc_s, ddof=1)),
            "Space_Weathering_Slope_P16": float(np.percentile(mc_s, 16)),
            "Space_Weathering_Slope_P84": float(np.percentile(mc_s, 84)),
            "Grain_Density_gcm3": rho_grain,
            "Grain_Density_Uncertainty": float(np.std(mc_rho_g, ddof=1)),
            "Grain_Density_P16": float(np.percentile(mc_rho_g, 16)),
            "Grain_Density_P84": float(np.percentile(mc_rho_g, 84)),
            "Bulk_Density_gcm3": float(bulk_dens) if has_bulk else np.nan,
            "Bulk_Density_Uncertainty": float(bulk_err) if has_bulk_err else np.nan,
            "Macroporosity": macro,
            "Macroporosity_Uncertainty": macro_err,
            "Macroporosity_P16": macro_p16,
            "Macroporosity_P84": macro_p84,
            "Macroporosity_Status": macro_status,
            "Mineral_Abundances": abund_dict,
            "Mineral_Abundance_Errors": err_dict,
            "Mineral_Abundances_P16": p16_dict,
            "Mineral_Abundances_P84": p84_dict,
        }