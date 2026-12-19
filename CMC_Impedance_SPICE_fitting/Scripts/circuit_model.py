"""Pure S1P parsing and RL-ladder circuit modeling math (no GUI dependencies)."""

import numpy as np

from config import (
    GUI_CALCULATION_COIL_TYPE,
    DEFAULT_RL_STAGE_COUNT_CM,
    DEFAULT_RL_STAGE_COUNT_DM,
    DEFAULT_MULTI_RES_STAGE_COUNT_CM,
    DEFAULT_MULTI_RES_STAGE_COUNT_DM,
)


def parse_s1p(file_path, freq_min=None, freq_max=None):
    """
    Parses a Touchstone .s1p file and converts S11 data to complex impedance Z.
    Z = Z0 * (1 + S11) / (1 - S11) assuming Z0 = 50 Ohms.
    """
    freqs = []
    s11_list = []
    z0 = 50.0  # Default reference impedance
    
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
            
        data_lines = []
        freq_unit_mult = 1.0
        format_type = "MA" # Magnitude-Angle by default or RI (Real-Imaginary) or DB
        
        for line in lines:
            line_str = line.strip()
            if not line_str or line_str.startswith('!'):
                continue
            if line_str.startswith('#'):
                tokens = line_str.upper().split()
                if 'HZ' in tokens: freq_unit_mult = 1.0
                elif 'KHZ' in tokens: freq_unit_mult = 1e3
                elif 'MHZ' in tokens: freq_unit_mult = 1e6
                elif 'GHZ' in tokens: freq_unit_mult = 1e9
                
                if 'RI' in tokens: format_type = 'RI'
                elif 'MA' in tokens: format_type = 'MA'
                elif 'DB' in tokens: format_type = 'DB'
                
                if '50' in tokens: z0 = 50.0
                continue
            
            parts = line_str.split()
            if len(parts) >= 3:
                f_val = float(parts[0]) * freq_unit_mult
                if freq_min is not None and f_val < freq_min:
                    continue
                if freq_max is not None and f_val > freq_max:
                    continue
                v1, v2 = float(parts[1]), float(parts[2])
                
                if format_type == 'RI':
                    s11 = complex(v1, v2)
                elif format_type == 'MA':
                    mag = v1
                    ang_rad = np.radians(v2)
                    s11 = mag * (np.cos(ang_rad) + 1j * np.sin(ang_rad))
                elif format_type == 'DB':
                    mag = 10.0 ** (v1 / 20.0)
                    ang_rad = np.radians(v2)
                    s11 = mag * (np.cos(ang_rad) + 1j * np.sin(ang_rad))
                else:
                    s11 = complex(v1, v2)
                    
                freqs.append(f_val)
                s11_list.append(s11)
                
        freqs = np.array(freqs)
        s11_arr = np.array(s11_list)
        # Convert S11 to Impedance Z
        Z_meas = z0 * (1.0 + s11_arr) / (1.0 - s11_arr)
        if freqs.size == 0:
            return np.array([]), np.array([])

        return freqs, Z_meas

    except Exception as e:
        print(f"Could not load file '{file_path}': {e}")
        return np.array([]), np.array([])


def estimate_base_rl(freqs, Z_meas):
    """Estimate the starting RL branch from the low-frequency measurement data."""
    omega = 2 * np.pi * freqs
    low_count = max(3, min(10, len(freqs) // 10))
    low_slice = slice(0, low_count)

    with np.errstate(divide='ignore', invalid='ignore'):
        low_inductance = np.imag(Z_meas[low_slice]) / np.maximum(omega[low_slice], 1e-30)

    finite_low_inductance = low_inductance[np.isfinite(low_inductance)]
    if finite_low_inductance.size:
        L0 = float(np.mean(finite_low_inductance))
    else:
        L0 = 0.0

    R0 = float(np.max(np.abs(Z_meas)))
    return R0, L0


def estimate_capacitance(freqs, Z_meas):
    """Estimate a starting capacitance from the high-frequency measurement data."""
    omega = 2 * np.pi * freqs
    high_count = max(3, min(10, len(freqs) // 10))
    high_slice = slice(-high_count, None)

    with np.errstate(divide='ignore', invalid='ignore'):
        imag_part = np.imag(Z_meas[high_slice])
        valid = np.isfinite(imag_part) & (imag_part < 0.0) & (omega[high_slice] > 0.0)
        if np.any(valid):
            c_vals = -1.0 / (omega[high_slice][valid] * imag_part[valid])
            c_vals = c_vals[np.isfinite(c_vals) & (c_vals > 0.0)]
            if c_vals.size:
                return float(np.median(c_vals))

    return 1e-12


def detect_local_extrema(freqs, values, mode="max", min_frequency=None):
    if freqs.size == 0 or values.size == 0:
        return np.array([], dtype=int)

    candidate_indices = []
    for index in range(1, len(values) - 1):
        if min_frequency is not None and freqs[index] < min_frequency:
            continue
        if mode == "max" and values[index] >= values[index - 1] and values[index] >= values[index + 1]:
            candidate_indices.append(index)
        elif mode == "min" and values[index] <= values[index - 1] and values[index] <= values[index + 1]:
            candidate_indices.append(index)

    if candidate_indices:
        return np.array(candidate_indices, dtype=int)

    if min_frequency is not None:
        mask = freqs >= min_frequency
    else:
        mask = np.ones_like(freqs, dtype=bool)

    if not np.any(mask):
        return np.array([], dtype=int)

    region_indices = np.flatnonzero(mask)
    region_values = values[region_indices]
    fallback_index = region_indices[np.argmax(region_values) if mode == "max" else np.argmin(region_values)]
    return np.array([int(fallback_index)], dtype=int)


def get_mode_scales(coil_type, model_type):
    if coil_type == "1~":
        if model_type == "CM":
            return {"r0": 1.0, "l": 1.0 / (2.0 * np.pi), "c": 1.0 / 8.0, "r": 2.0}
        return {"r0": 4.0, "l": 1.0 / (8.0 * np.pi), "c": 1.0 / 8.0, "r": 0.5}

    if model_type == "CM":
        return {"r0": 1.5, "l": 1.0 / (2.0 * np.pi), "c": 1.0 / 12.0, "r": 3.0}
    return {"r0": 1.0 / 3.0, "l": 2.0 / (9.0 * np.pi), "c": 1.0 / 6.0, "r": 2.0 / 3.0}


def get_resonance_resistance_factor(coil_type, model_type):
    return get_mode_scales(coil_type, model_type)["r"]


def get_gui_calculation_coil_type():
    # GUI always shows single-coil parameter values independent of 1~/3~ export mode.
    return GUI_CALCULATION_COIL_TYPE


def get_default_stage_counts(model_type):
    if model_type == "CM":
        return DEFAULT_RL_STAGE_COUNT_CM, DEFAULT_MULTI_RES_STAGE_COUNT_CM
    return DEFAULT_RL_STAGE_COUNT_DM, DEFAULT_MULTI_RES_STAGE_COUNT_DM


def estimate_rlc_branch(freqs, magnitudes, resonance_index, coil_type, model_type):
    if freqs.size == 0 or magnitudes.size == 0 or resonance_index >= len(freqs):
        return None

    scales = get_mode_scales(coil_type, model_type)
    resonance_frequency = float(freqs[resonance_index])
    impedance_at_resonance = float(np.abs(magnitudes[resonance_index]))
    if resonance_frequency <= 0.0 or impedance_at_resonance <= 0.0:
        return None

    resistance = scales["r"] * impedance_at_resonance
    inductance = scales["l"] * impedance_at_resonance / resonance_frequency
    capacitance = scales["c"] / ((np.pi ** 2) * (resonance_frequency ** 2) * inductance)
    return {
        "frequency": resonance_frequency,
        "R": resistance,
        "L": inductance,
        "C": capacitance,
    }


def detect_resonance_points(freqs, z_magnitude, minimum_frequency=None):
    peak_indices = detect_local_extrema(freqs, z_magnitude, mode="max", min_frequency=minimum_frequency)
    dip_indices = detect_local_extrema(freqs, z_magnitude, mode="min", min_frequency=minimum_frequency)

    resonance_points = [index for index in peak_indices.tolist()]
    resonance_points.sort(key=lambda index: freqs[index])

    antiresonance_points = [index for index in dip_indices.tolist()]
    antiresonance_points.sort(key=lambda index: freqs[index])

    return resonance_points, antiresonance_points


def compute_display_parallel_rlc_impedance(frequencies, resistance, inductance, capacitance):
    omega = 2 * np.pi * frequencies
    numerator = 1j * omega * resistance * inductance
    denominator = resistance - (omega ** 2) * resistance * inductance * capacitance + 1j * omega * inductance
    return numerator / denominator


def compute_parallel_rlc_impedance(frequencies, resistance, inductance, capacitance, model_type, coil_type):
    omega = 2 * np.pi * frequencies
    if coil_type == "1~" and model_type == "CM":
        numerator = 1j * omega * resistance * inductance
        denominator = resistance - 2.0 * (omega ** 2) * resistance * inductance * capacitance + 2.0 * 1j * omega * inductance
        return numerator / denominator
    if coil_type == "1~" and model_type == "DM":
        numerator = 4.0 * 1j * omega * resistance * inductance
        denominator = resistance - 2.0 * (omega ** 2) * resistance * inductance * capacitance + 2.0 * 1j * omega * inductance
        return numerator / denominator
    if coil_type == "3~" and model_type == "CM":
        numerator = 1j * omega * resistance * inductance
        denominator = resistance - 3.0 * (omega ** 2) * resistance * inductance * capacitance + 3.0 * 1j * omega * inductance
        return numerator / denominator
    numerator = 3.0 * 1j * omega * resistance * inductance
    denominator = 2.0 * resistance - 3.0 * (omega ** 2) * resistance * inductance * capacitance + 3.0 * 1j * omega * inductance
    return (3.0 / 2.0) * numerator / denominator


def safe_positive_range(value, fallback_min, fallback_max):
    if value is not None and value > 0.0:
        return max(value / 1000.0, fallback_min), min(value * 1000.0, fallback_max)
    return fallback_min, fallback_max


def log10_clamped(value, lower, upper):
    value = max(lower, min(upper, value))
    return float(np.log10(value))

# ==============================================================================
# COMPLEX PERMEABILITY MODELING LOGIC (Nomura et al. Circuit Dividing)
# ==============================================================================
def compute_circuit_stages(f, R0, L0, C0, Rs, k_vals, l_vals, stage_count):
    """
    Calculates the ladder parameters (R_i, L_i, R_diff_i, L_diff_i) and the 
    total modeled impedance Z_fit up to the selected number of dividing stages.
    """
    omega = 2 * np.pi * f
    
    R_stages = []
    L_stages = []
    
    R_diff = R0
    L_diff = L0
    
    Z_series = np.zeros_like(f, dtype=complex)

    for i in range(stage_count):
        k_i = k_vals[i]
        l_i = l_vals[i]
        
        # Nomura Circuit Dividing Equations (18) and (19):
        # R_i = R_diff_{i-1} * (1 - k_i) / 2
        # R_diff_i = R_diff_{i-1} * (1 + k_i) / 2
        # L_i = L_diff_{i-1} * (1 + l_i) / 2
        # L_diff_i = L_diff_{i-1} * (1 - l_i) / 2
        R_i = R_diff * (1.0 - k_i) / 2.0
        R_diff_next = R_diff * (1.0 + k_i) / 2.0
        
        L_i = L_diff * (1.0 + l_i) / 2.0
        L_diff_next = L_diff * (1.0 - l_i) / 2.0
        
        R_stages.append(R_i)
        L_stages.append(L_i)
        
        # Parallel RL stage impedance
        Z_stage = (R_i * 1j * omega * L_i) / (R_i + 1j * omega * L_i)
        Z_series += Z_stage
        
        R_diff = R_diff_next
        L_diff = L_diff_next
        
    # Append final remainder differential values (R_diff4, L_diff4)
    R_stages.append(R_diff)
    L_stages.append(L_diff)
    
    # Final residual parallel RL stage
    Z_stage_rem = (R_diff * 1j * omega * L_diff) / (R_diff + 1j * omega * L_diff)
    Z_series += Z_stage_rem

    if Rs > 0.0:
        Z_series += Rs

    # C0 is a shunt branch across the full series RL ladder.
    if C0 > 0.0:
        Y_total = np.zeros_like(f, dtype=complex)
        with np.errstate(divide='ignore', invalid='ignore'):
            Y_total = np.where(Z_series != 0.0, 1.0 / Z_series, 0.0) + 1j * omega * C0
            Z_fit = np.where(Y_total != 0.0, 1.0 / Y_total, 0.0)
    else:
        Z_fit = Z_series
    
    return Z_fit, R_stages, L_stages
