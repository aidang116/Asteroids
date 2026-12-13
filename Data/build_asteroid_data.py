import os
import csv
import numpy as np

# Exact 161 target wavelength grid requested (0.4000 to 2.5000 µm)
WAVELENGTH_GRID = np.linspace(0.4000, 2.5000, 161)
TOLERANCE_UM = 0.0053  # Strict matching window for raw observations

HEADER = [
    "Asteroid_Name", "Taxonomic_Type", "Bulk_Density_gcm3", "Bulk_Density_Uncertainty",
    "Phase_Angle_deg", "Helio_Distance_AU", "Albedo", "Source_File"
] + [f"Wv_{w:.4f}" for w in WAVELENGTH_GRID]

def parse_raw_spectrum_file(file_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Reads raw observed (wavelength, reflectance) pairs from an individual MITHNEOS text file."""
    raw_wv, raw_ref = [], []
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            # Format: Wavelength, Reflectance, Uncertainty, Quality Flag
            if len(parts) >= 2:
                try:
                    w, r = float(parts[0]), float(parts[1])
                    # Exclude negative dropouts or bad quality flags (like -1.0000)
                    if r > 0 and w > 0:
                        raw_wv.append(w)
                        raw_ref.append(r)
                except ValueError:
                    continue
    return np.array(raw_wv), np.array(raw_ref)

def assemble_raw_observational_csv(data_dir: str = "mithneos", output_file: str = "asteroid_dataset.csv"):
    if not os.path.exists(data_dir):
        print(f"Error: Directory '{data_dir}' not found. Create a folder named '{data_dir}' and place your downloaded .txt files inside.")
        return

    # Find all individual spectrum files
    files = [f for f in os.listdir(data_dir) if f.endswith((".txt", ".tab", ".sp01", ".sp9"))]
    print(f"Found {len(files)} raw observational files in '{data_dir}'. Processing...\n")

    rows = []
    for filename in files:
        file_path = os.path.join(data_dir, filename)
        raw_wv, raw_ref = parse_raw_spectrum_file(file_path)

        if len(raw_wv) == 0:
            print(f"Skipping {filename}: No valid data points found.")
            continue

        # Extract asteroid name/identifier from filename (e.g., au1993QP.sp01.txt -> 1993 QP)
        ast_name = filename.split(".")[0]

        # Map raw instrument observations to the 161-column grid using strict proximity matching
        grid_ref = []
        for target_w in WAVELENGTH_GRID:
            distances = np.abs(raw_wv - target_w)
            min_idx = np.argmin(distances)
            
            # Write value ONLY if a real observation exists within tolerance; otherwise blank
            if distances[min_idx] <= TOLERANCE_UM:
                grid_ref.append(f"{raw_ref[min_idx]:.4f}")
            else:
                grid_ref.append("")  # Blank cell if that exact wavelength wasn't observed

        row = [
            ast_name,
            "",  # Taxonomic type can be mapped if cross-referenced
            "", "", 0.0, "", "",
            filename
        ] + grid_ref
        
        rows.append(row)
        print(f"Parsed real observations for: {ast_name} ({filename})")

    # Write out the final CSV
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)

    print(f"\nSuccess! Assembled {len(rows)} real observational records into '{output_file}'.")

if __name__ == "__main__":
    assemble_raw_observational_csv()