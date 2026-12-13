# Asteroid Hapke SSA Spectral Unmixing and Macroporosity Pipeline

**Author:** Aidan Gray (ORCID: [0009-0006-7751-0465](https://orcid.org/0009-0006-7751-0465))  
**Repository:** [https://github.com/aidang116/Asteroids](https://github.com/aidang116/Asteroids)  

---

## Overview

This repository implements an end-to-end, reproducible data-compilation and radiative-transfer modeling pipeline for single-run visible–near-infrared (VNIR; $0.40\text{--}2.50\ \mu\text{m}$) asteroid reflectance spectra, Hapke single-scattering albedo ($w$) mineral unmixing, and bulk macroporosity ($\Phi$) inversion.

### Core Scientific Guarantees
1. **Strictly Empirical Physical Properties:** Taxonomic class-average density or porosity priors are never used. Bulk densities are derived exclusively from direct per-asteroid measurements (JPL SBDB $GM$ + triaxial extent or SiMDA/Carry compilations excluding comets and rejected rank `X` entries).
2. **Independent Radiometric Albedos:** Visual geometric albedos ($p_V$) are drawn from thermal-IR radiometric fits in NASA PDS NEOWISE V2.0 and JPL SBDB; fixed-diameter model fits (`neowise_fixed_diameter_fits.csv`) are excluded.
3. **Single-Run Spectral Integrity:** Spectra are never averaged or spliced across distinct observing epochs; one spectrally richest intact observation run is retained per minor planet.

---

## Repository Structure & Execution Order

### Stage 1: Empirical Catalog & Spectral Compilation (`Data/`)

1. **`Data/asteroid_keys.py`**
   * **Role:** Shared canonical minor-planet identifier normalization (`num:<int>` and `prov:<year><letters><num>`), null-token sanitization, archive-portable path resolution, and non-asteroid filtering (excluding solar-analog calibration stars `HD`/`HIP`/`ANA`, comets, and `134340 Pluto`).
2. **`Data/build_asteroid_data.py`**
   * **Role:** Raw MITHNEOS spectral ingestion (`Data/mithneos/*.txt`) onto a standardized 161-channel wavelength grid (`Wv_0.4000` to `Wv_2.5000` $\mu\text{m}$), producing `Data/asteroid_dataset.csv`.
3. **`Data/map_mithneos_files.py`**
   * **Role:** Maps epoch-specific solar phase angle (`Phase_Angle_deg`) and heliocentric distance (`Helio_Distance_AU`) from local MITHNEOS circumstance tables by `(ObsRun, Canonical_Key)` without cross-epoch mixing, producing `Data/asteroid_dataset_2.csv`.
4. **`Data/all_jpl.py`**
   * **Role:** Enriches observations with peer-reviewed physical parameters and deduplicates to the single spectrally richest intact observation run per asteroid, producing `Data/asteroid_data_3.csv`:
     * **Taxonomy:** Bus–DeMeo (`Data/mithneos/demeotax.tab`) $\rightarrow$ SiMDA (`T.B`, `T.T`, `C_TAX`, `T.D`) $\rightarrow$ JPL SBDB (`spec_B`, `spec_T`).
     * **Bulk Density & Mass:** Direct JPL SBDB $GM$ + triaxial `extent` (using CODATA 2018 $G = 6.67430 \times 10^{-20}\ \text{km}^3\,\text{kg}^{-1}\,\text{s}^{-2}$ and cached API uncertainties in `Data/jpl_sbdb_phys_cache.json`) $\rightarrow$ SiMDA Kretlow (`BD`, ranked `A`–`E`) $\rightarrow$ SiMDA Carry (`C_BD`, ranked `A`–`E`).
     * **Geometric Albedo ($p_V$):** NASA PDS NEOWISE V2.0 radiometric tables (`neowise_*.csv`) $\rightarrow$ JPL SBDB `albedo`.
5. **`Data/complete_rows.py`**
   * **Role:** Applies final quality-control filters (`Taxonomic_Type`, `Albedo > 0`, `Bulk_Density_gcm3 > 0`, and $\ge 60$ valid VNIR channels spanning $\le 0.75\ \mu\text{m}$ to $\ge 1.60\ \mu\text{m}$) while allowing unreported measurement uncertainties and observing geometry to remain `NaN`. Exports `Data/asteroid_data_complete.csv` and its AAS/CDS Machine-Readable Table (MRT) column dictionary `Data/asteroid_data_complete_readme.csv`.

### Stage 2: Radiative-Transfer Unmixing & Macroporosity Inversion (Root)

6. **`get_endmembers.py`** *(optional)*
   * **Role:** Rebuilds `endmembers_stony_metallic.csv` and `endmembers_primitive_aqueous.csv` onto the 161-channel grid (`0.4000`–`2.5000` $\mu\text{m}$) when local USGS Spectral Library Version 7 (`usgs_splib07`) and RELAB ASCII archives are present; pre-compiled endmember CSVs are already included.
7. **`analyzer.py`**
   * **Role:** Core radiative-transfer spectral unmixing, band-parameter extraction, and Monte Carlo macroporosity inversion engine (`AsteroidAnalyzer`).
8. **`driver.py`**
   * **Role:** Multi-core execution driver (`ProcessPoolExecutor`) running `AsteroidAnalyzer` across `Data/asteroid_data_complete.csv` and exporting:
     * `asteroid_analysis_results.csv` (full tabular catalog)
     * `asteroid_analysis_results_readme.csv` (byte-by-byte schema metadata dictionary)

---

## Radiative Transfer & Statistical Methodology (`analyzer.py`)

1. **Solar Phase-Reddening Correction:** When `Phase_Angle_deg` ($\alpha$) is finite, normalized spectra are corrected to $\alpha = 0^\circ$ prior to band diagnostics and unmixing via $R_{\text{corr}}(\lambda) = R_{\text{norm}}(\lambda) / \max[1 + \beta(p_V)\,\alpha\,(\lambda - 0.55),\, 0.25]$ and re-normalized at $0.55\ \mu\text{m}$, where $\beta(p_V)$ scales linearly with geometric albedo from $0.0010\ \mu\text{m}^{-1}\,\text{deg}^{-1}$ ($p_V \le 0.04$) to $0.0045\ \mu\text{m}^{-1}\,\text{deg}^{-1}$ ($p_V \ge 0.45$) (Sanchez et al. 2012).
2. **Continuum-Removed Band Diagnostics:** Measures continuum-removed Band I ($0.72\text{--}1.36\ \mu\text{m}$; shoulders $0.66\text{--}0.78$ and $1.30\text{--}1.56\ \mu\text{m}$) and Band II ($1.65\text{--}2.46\ \mu\text{m}$; shoulders $1.48\text{--}1.76$ and $2.34\text{--}2.50\ \mu\text{m}$) centers, fractional depths, and trapezoidal Band Area Ratio ($\text{BAR} = A_{\text{II}}/A_{\text{I}}$; Cloutis et al. 1986).
3. **Taxonomy- and Bandpass-Aware Library Routing:**
   * Stony silicate classes (`S`, `Sa`, `Sq`, `Sr`, `Sv`, `Sw`, `Q`, `V`, `A`, `O`, `R`, `L`, `Ld`, `K`) require coverage across $\le 0.75\ \mu\text{m}$ and $\ge 2.15\ \mu\text{m}$ plus a diagnostic Band I or Band II depth $\ge 1.5\%$, and are unmixed against `endmembers_stony_metallic.csv`.
   * Primitive, aqueous, and metallic classes (`C`, `Cb`, `Cg`, `Cgh`, `Ch`, `B`, `F`, `G`, `P`, `D`, `T`, `M`, `E`, `X`, `Xc`, `Xe`, `Xk`, `Xn`) are unmixed against `endmembers_primitive_aqueous.csv`.
   * Unclassified or ambiguous taxa are fit against both libraries over shared channels and routed via second-order Akaike Information Criterion ($\text{AIC}_c$, with $k = M + 1$ free parameters).
4. **Absolute Hapke Single-Scattering Albedo ($w$) Transformation:** Phase-corrected, $0.55\ \mu\text{m}$-normalized asteroid reflectance spectra are scaled to absolute reflectance $R(\lambda) = p_V\,R_{\text{corr}}(\lambda)$ and inverted—alongside unnormalized laboratory endmember reflectances—into isotropic Hapke single-scattering albedo under the normal-incidence directional-hemispherical approximation of Hapke (1981, Eq. 37):
   $$\gamma = \frac{1 - R}{1 + 2R}, \qquad w = 1 - \gamma^2$$
5. **Standard Thermal Model (STM) Excess Downweighting:** Subsolar equilibrium temperature $T_{\text{ss}} = \left[(1 - A_B) S_0 / (\eta \varepsilon \sigma r_h^2)\right]^{1/4}$ is evaluated using $S_0 = 1361\ \text{W}\,\text{m}^{-2}$, Bond albedo $A_B = q\,p_V$ ($q = 0.290 + 0.684 G$, $G = 0.15$; Bowell et al. 1989), beaming parameter $\eta = 0.756$, and bolometric emissivity $\varepsilon = 0.90$ (Lebofsky et al. 1986). When `Helio_Distance_AU` is finite and $T_{\text{ss}} > 280\ \text{K}$, channels at $\lambda > 1.80\ \mu\text{m}$ are smoothly downweighted (floor $0.15$).
6. **Fully Constrained Least Squares (FCLS) Unmixing:** Solves
   $$w_{\text{model}}(\lambda) = c_0 \left(\sum_{j=1}^{M} f_j\,w_{\text{lab},j}(\lambda)\right)\exp\!\left[S(\lambda - 0.55)\right]$$
   via multi-start SLSQP with pseudo-Huber loss ($\delta = 0.015$) subject to $f_j \ge 0$, $\sum_j f_j = 1$, $c_0 \in [0.20, 5.00]$, and continuum slope $S \in [-0.30, 1.20]\ \mu\text{m}^{-1}$. Channel noise $\sigma_w$ is estimated empirically via second-difference high-pass filtering.
7. **Grain Density, Macroporosity & Monte Carlo Propagation ($N_{\text{MC}} = 1000$):** Composite mineral grain density $\rho_{\text{grain}} = \sum_j f_j\,\rho_j$ and bulk macroporosity $\Phi = 1 - \rho_{\text{bulk}} / \rho_{\text{grain}}$ (marked `Unconstrained` when $\rho_{\text{bulk}} > \rho_{\text{grain}}$) are propagated across $N_{\text{MC}} = 1000$ realizations perturbing $p_V$, asteroid and laboratory SSA channels, laboratory endmember grain densities, and empirical bulk density into $\pm 1\sigma$ standard deviations and 16th/84th percentiles (`P16`, `P84`).

---

## Reproducible Execution

```bash
pip install -r requirements.txt

# Stage 1: Compile and quality-filter the empirical asteroid dataset
python3 Data/build_asteroid_data.py
python3 Data/map_mithneos_files.py
python3 Data/all_jpl.py --offline
python3 Data/complete_rows.py

# Stage 2: Run Hapke SSA unmixing & macroporosity inversion (uses pre-compiled endmember CSVs)
# python3 get_endmembers.py  # Optional: only needed if rebuilding from local USGS splib07 / RELAB archives
python3 driver.py
```

---

## Literature & Archival Dataset Citations

* **MITHNEOS Survey:** Binzel et al. (2019, *Icarus*, 324, 41); Marsset et al. (2022, *AJ*, 163, 165)
* **Bus–DeMeo Taxonomy:** DeMeo et al. (2009, *Icarus*, 202, 160), NASA PDS `EAR-A-VARGBDET-5-BUSDEMEOTAX-V1.0`
* **NEOWISE Radiometric Albedos:** Mainzer et al. (2019), NASA PDS `urn:nasa:pds:neowise_diameters_albedos::2.0`
* **JPL Small-Body Database:** Giorgini et al. (1996, *BAAS*, 28, 1158); Yeomans et al. (1997, *Science*, 278, 2106)
* **Asteroid Bulk Densities & Masses:** Kretlow (2020, SiMDA); Carry (2012, *Planet. Space Sci.*, 73, 98)
* **Radiative Transfer & Spectral Libraries:** Hapke (1981, *JGR*, 86, 3039); Bowell et al. (1989, *Asteroids II*); Lebofsky et al. (1986, *Icarus*, 68, 239); Cloutis et al. (1986, *JGR*, 91, 11641); Sanchez et al. (2012, *Icarus*, 220, 36); Kokaly et al. (2017, USGS `splib07`); Pieters & Hiroi (2004, RELAB)