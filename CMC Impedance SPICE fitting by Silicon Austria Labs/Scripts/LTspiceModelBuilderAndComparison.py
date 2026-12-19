"""LTspice model generation and comparison helper.

This module can be run directly or imported by another script.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np

from circuit_model import parse_s1p as parse_measurement_s1p


MAIN_PATH = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent.parent
SCRIPT_PATH = MAIN_PATH / "Scripts"
TEMPLATE_DIR = MAIN_PATH / "Templates"
CM_S1P_PATH = ""
DM_S1P_PATH = ""
# Fallback LTspice executable path, used only for standalone CLI runs of this
# script; the GUI (main.py) passes its own configured path via ltspice_exe.
LTSPICE_EXE = str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ADI" / "LTspice" / "LTspice.exe")
TEMPLATE_FILES = {
    "1~": ("CMC_CI_1~.asc", "CMC_CI_1~.asy"),
    "3~": ("CMC_CI_3~.asc", "CMC_CI_3~.asy"),
    "Single": ("Single.asc", "Single.asy"),
}
CIR_TEMPLATE_FILES = {
    "1~": "CMC_CI_1~.cir",
    "3~": "CMC_CI_3~.cir",
    "Single": "Single.cir",
}
TESTBENCH_FILES = {
    "1~": "CMC_CI_Test_1~.asc",
    "3~": "CMC_CI_Test_3~.asc",
    "Single": "Single_Test.asc",
}
SCRIPT_TITLE = "LTspice Model Builder and Comparison"
DISABLED_R_VALUE = 1e-6
DISABLED_L_VALUE = 0.0
DISABLED_C_VALUE = 0.0
COMPARISON_FIGURE_SIZE = (7, 6)

DEFAULT_SETTINGS = {
    "model_name": "TEST",
    "coil_type": "1~",
    "cm": {
        "rl_stages": 3,
        "multi_res_stages": 2,
    },
    "dm": {
        "rl_stages": 0,
        "multi_res_stages": 2,
    },
}

PARAMETER_KEYS = [
    "C_CM_1",
    "R1",
    "R2",
    "R3",
    "Rdiff3",
    "L1",
    "L2",
    "L3",
    "Ldiff3",
    "R_CM_2",
    "L_CM_2",
    "C_CM_2",
    "R_CM_3",
    "L_CM_3",
    "C_CM_3",
    "R_0",
    "R_DM_1",
    "R_DM_2",
    "R_DM_3",
    "L_DM_1",
    "L_DM_2",
    "L_DM_3",
    "C_DM_1",
    "C_DM_2",
    "C_DM_3",
]

DEFAULT_PARAMETER_VALUES = {
    "C_CM_1": 1.7665e-12,
    "R1": 18504.786356,
    "R2": 38325.312209,
    "R3": 44836.8734591,
    "Rdiff3": 91039.0279759,
    "L1": 0.0313440225828,
    "L2": 0.022236503974,
    "L3": 0.00397506242822,
    "Ldiff3": 0.001584411015,
    "R_CM_2": 5260.53598379,
    "L_CM_2": 6.07295411827e-07,
    "C_CM_2": 2.9483972967e-12,
    "R_CM_3": 1.0,
    "L_CM_3": 1.0,
    "C_CM_3": 1.0,
    "R_0": 0.024,
    "R_DM_1": 20040.0,
    "R_DM_2": 6011.32217309,
    "R_DM_3": 3220.7758602,
    "L_DM_1": 2.78e-05,
    "L_DM_2": 1.17535609472e-06,
    "L_DM_3": 2e-07,
    "C_DM_1": 6.48e-12,
    "C_DM_2": 5.614e-12,
    "C_DM_3": 7.9950757102e-12,
}

def parse_params_from_asc(path: Path) -> Dict[str, float]:
    values: Dict[str, float] = {key: DEFAULT_PARAMETER_VALUES[key] for key in PARAMETER_KEYS}
    return values


def normalize_model_name(model_name: str, coil_type: str) -> str:
    name = model_name.strip()
    if not name:
        name = "LTspiceModel"
    return name.removesuffix(".asc").removesuffix(".asy")


def determine_scale(key: str, coil_type: str) -> float:
    if coil_type == "Single":
        return 1.0

    is_one_phase = coil_type == "1~"

    if key in {"R1", "R2", "R3", "Rdiff3", "R_CM_2", "R_CM_3"}:
        return 2.0 if is_one_phase else 3.0
    if key in {"L1", "L2", "L3", "Ldiff3", "L_CM_2", "L_CM_3"}:
        return 1.0
    if key in {"C_CM_1", "C_CM_2", "C_CM_3"}:
        return 0.5 if is_one_phase else 1.0 / 3.0

    if key == "R_0":
        return 0.25 if is_one_phase else 1.0 / 3.0
    if key in {"R_DM_1", "R_DM_2", "R_DM_3"}:
        return 0.5 if is_one_phase else 2.0 / 3.0
    if key in {"L_DM_1", "L_DM_2", "L_DM_3"}:
        return 0.25 if is_one_phase else 4.0 / 9.0
    if key in {"C_DM_1", "C_DM_2", "C_DM_3"}:
        return 2.0 if is_one_phase else 1.5
    return 1.0


def should_apply_scaling(key: str, value: float) -> bool:
    # Keep disabled resistor sentinel values at exactly 1u regardless of coil scaling.
    if key.startswith("R") and abs(value - DISABLED_R_VALUE) <= 1e-18:
        return False
    return True


def apply_stage_constraints(values: Dict[str, float], rl_stages: int, multi_res_stages: int, model_type: str) -> Dict[str, float]:
    updated = dict(values)
    effective_rl_stages = 0 if model_type.upper() == "DM" else rl_stages

    if effective_rl_stages <= 0:
        updated["R2"] = DISABLED_R_VALUE
        updated["R3"] = DISABLED_R_VALUE
        updated["Rdiff3"] = DISABLED_R_VALUE
        updated["L2"] = DISABLED_L_VALUE
        updated["L3"] = DISABLED_L_VALUE
        updated["Ldiff3"] = DISABLED_L_VALUE
    elif effective_rl_stages == 1:
        updated["R3"] = DISABLED_R_VALUE
        updated["Rdiff3"] = DISABLED_R_VALUE
        updated["L3"] = DISABLED_L_VALUE
        updated["Ldiff3"] = DISABLED_L_VALUE
    elif effective_rl_stages == 2:
        updated["Rdiff3"] = DISABLED_R_VALUE
        updated["Ldiff3"] = DISABLED_L_VALUE

    if multi_res_stages <= 0:
        updated["R_CM_2"] = DISABLED_R_VALUE
        updated["L_CM_2"] = DISABLED_L_VALUE
        updated["C_CM_2"] = DISABLED_C_VALUE
        updated["R_CM_3"] = DISABLED_R_VALUE
        updated["L_CM_3"] = DISABLED_L_VALUE
        updated["C_CM_3"] = DISABLED_C_VALUE
        updated["R_DM_2"] = DISABLED_R_VALUE
        updated["L_DM_2"] = DISABLED_L_VALUE
        updated["C_DM_2"] = DISABLED_C_VALUE
        updated["R_DM_3"] = DISABLED_R_VALUE
        updated["L_DM_3"] = DISABLED_L_VALUE
        updated["C_DM_3"] = DISABLED_C_VALUE
    elif multi_res_stages == 1:
        updated["R_CM_3"] = DISABLED_R_VALUE
        updated["L_CM_3"] = DISABLED_L_VALUE
        updated["C_CM_3"] = DISABLED_C_VALUE
        updated["R_DM_3"] = DISABLED_R_VALUE
        updated["L_DM_3"] = DISABLED_L_VALUE
        updated["C_DM_3"] = DISABLED_C_VALUE

    return updated


def compute_modified_values(
    original_values: Dict[str, float],
    coil_type: str,
    rl_stages: int,
    multi_res_stages: int,
    model_type: str,
    parameter_values: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    modified = {key: float(original_values.get(key, DEFAULT_PARAMETER_VALUES[key])) for key in PARAMETER_KEYS}
    has_explicit_parameter_values = parameter_values is not None
    if has_explicit_parameter_values:
        for key in PARAMETER_KEYS:
            if key in parameter_values:
                modified[key] = float(parameter_values[key])

    for key in PARAMETER_KEYS:
        if should_apply_scaling(key, modified[key]):
            modified[key] = modified[key] * determine_scale(key, coil_type)

    # GUI export already provides all parameters including disabled stages.
    # Avoid overriding those explicit values with model-type specific constraints.
    if has_explicit_parameter_values:
        return modified

    return apply_stage_constraints(modified, rl_stages, multi_res_stages, model_type)


def format_value(value: float) -> str:
    return format(value, ".15g")


def replace_parameter_values(asc_text: str, values: Dict[str, float]) -> str:
    updated_text = asc_text
    for key, value in values.items():
        pattern = re.compile(
            rf"(?P<prefix>!?\s*\.param\s+){re.escape(key)}(?P<suffix>\s*=\s*)(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:[A-Za-z]+)?)",
            re.MULTILINE,
        )
        updated_text, count = pattern.subn(
            lambda match: f"{match.group('prefix')}{key}{match.group('suffix')}{format_value(value)}",
            updated_text,
            count=1,
        )
    return updated_text


def replace_symbol_name(asy_text: str, model_name: str) -> str:
    return asy_text.replace("DUT_NAME", model_name)


def replace_testbench_model_name(testbench_text: str, model_symbol_name: str, coil_type: str) -> str:
    lines = testbench_text.splitlines()
    updated_lines = []

    if coil_type == "Single":
        original_symbol = "Single"
    else:
        original_symbol = "CMC_CI_1~" if coil_type == "1~" else "CMC_CI_3~"
    for line in lines:
        if line.startswith(f"SYMBOL {original_symbol} "):
            line = line.replace(f"SYMBOL {original_symbol} ", f"SYMBOL {model_symbol_name} ", 1)

        updated_lines.append(line)

    return "\n".join(updated_lines) + ("\n" if testbench_text.endswith("\n") else "")


def create_temp_testbench(model_symbol_name: str, coil_type: str, destination_dir: Path) -> Path:
    source_name = TESTBENCH_FILES[coil_type]
    source_path = TEMPLATE_DIR / source_name
    if not source_path.exists():
        raise FileNotFoundError(f"Could not find testbench {source_path}")

    destination_dir.mkdir(parents=True, exist_ok=True)
    testbench_text = source_path.read_text(encoding="utf-8")
    updated_testbench = replace_testbench_model_name(testbench_text, model_symbol_name, coil_type)
    temp_name = f"{model_symbol_name}_tmp_testbench.asc"
    temp_testbench_path = destination_dir / temp_name
    temp_testbench_path.write_text(updated_testbench, encoding="utf-8")
    return temp_testbench_path


def run_ltspice_simulation(testbench_path: Path, ltspice_exe: Optional[str] = None) -> Optional[Path]:
    exe_path = Path(ltspice_exe or LTSPICE_EXE).expanduser()
    if not exe_path.exists():
        print(f"LTspice executable not found at {exe_path}; skipping simulation.")
        return None

    command = [str(exe_path), "-b", str(testbench_path)]
    print(f"Running LTspice batch simulation: {' '.join(command)}")
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode != 0:
            if completed.stderr:
                print(completed.stderr)
            if completed.stdout:
                print(completed.stdout)
            print("LTspice batch simulation failed; skipping plot generation.")
            return None

        raw_path = testbench_path.with_suffix(".raw")
        if raw_path.exists():
            print(f"Simulation produced: {raw_path}")
            return raw_path

        alt_raw_path = testbench_path.with_suffix(".op.raw")
        if alt_raw_path.exists():
            print(f"Simulation produced: {alt_raw_path}")
            return alt_raw_path

        print("LTspice finished but no raw output was produced.")
    except FileNotFoundError:
        print(f"Could not start LTspice from {exe_path}")
    except Exception as exc:
        print(f"Failed to run LTspice: {exc}")

    return None


def parse_ltspice_raw(raw_path: Path):
    if not raw_path.exists():
        raise FileNotFoundError(f"LTspice raw file not found: {raw_path}")

    data = raw_path.read_bytes()
    header_text = data.decode("utf-16", errors="replace")

    if "Binary:" not in header_text:
        raise ValueError(f"No binary section found in {raw_path}")

    marker = "Binary:\n".encode("utf-16-le")
    offset = data.find(marker) + len(marker)
    if offset <= len(marker):
        raise ValueError(f"Could not locate binary data in {raw_path}")

    match_vars = re.search(r"No\. Variables:\s*(\d+)", header_text)
    match_points = re.search(r"No\. Points:\s*(\d+)", header_text)
    if not match_vars or not match_points:
        raise ValueError(f"Could not parse variable/point count from {raw_path}")

    n_vars = int(match_vars.group(1))
    n_points = int(match_points.group(1))

    values = np.frombuffer(data[offset:], dtype="<f8")
    expected = 2 * n_vars * n_points
    if len(values) < expected:
        raise ValueError(f"Expected at least {expected} float values, got {len(values)}")

    values = values[:expected].reshape(n_points, n_vars, 2)

    variable_names = []
    for line in header_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("Variables:"):
            continue
        if re.match(r"^\d+\s+", stripped):
            parts = stripped.split()
            if len(parts) >= 2:
                variable_names.append(parts[1])

    if len(variable_names) < n_vars:
        variable_names = [f"var_{idx}" for idx in range(n_vars)]

    frequency = values[:, 0, 0]
    complex_values = values[:, 1:, 0] + 1j * values[:, 1:, 1]

    return frequency, variable_names[1:], complex_values


def find_signal_index(names, name: str) -> int:
    lowered = {entry.lower(): idx for idx, entry in enumerate(names)}
    if name.lower() not in lowered:
        raise KeyError(f"Signal not found: {name}")
    return lowered[name.lower()]


def engineering_scale(values: np.ndarray, unit: str = "H") -> tuple[np.ndarray, str]:
    if values.size == 0:
        return values, unit
    max_abs = float(np.max(np.abs(values)))
    if max_abs >= 1e-3:
        return values * 1e3, f"m{unit}"
    if max_abs >= 1e-6:
        return values * 1e6, f"µ{unit}"
    if max_abs >= 1e-9:
        return values * 1e9, f"n{unit}"
    return values, unit


def compute_impedance_series(raw_path: Path, voltage_name: str, current_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequency, names, complex_values = parse_ltspice_raw(raw_path)

    voltage_idx = find_signal_index(names, voltage_name)
    current_idx = find_signal_index(names, current_name)

    voltage = complex_values[:, voltage_idx]
    current = complex_values[:, current_idx]

    impedance = voltage / current
    zmag = np.abs(impedance)
    inductance = np.imag(impedance) / (2 * np.pi * frequency)

    mask = np.isfinite(frequency) & np.isfinite(zmag) & np.isfinite(inductance) & (frequency > 0)
    frequency = frequency[mask]
    zmag = zmag[mask]
    inductance = inductance[mask]

    order = np.argsort(frequency)
    return frequency[order], zmag[order], inductance[order]


def plot_impedance_comparison(
    raw_path: Path,
    voltage_name: str,
    current_name: str,
    title: str,
    measurement_path: Optional[Path] = None,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
):
    freq_sim, zmag_sim, ind_sim = compute_impedance_series(raw_path, voltage_name, current_name)

    meas_freq = None
    meas_zmag = None
    meas_inductance = None
    if measurement_path is not None and measurement_path.exists():
        meas_freq, meas_impedance = parse_measurement_s1p(
            measurement_path,
            freq_min=freq_min,
            freq_max=freq_max,
        )
        meas_zmag = np.abs(meas_impedance)
        meas_inductance = np.imag(meas_impedance) / (2 * np.pi * meas_freq)

        meas_mask = np.isfinite(meas_freq) & np.isfinite(meas_zmag) & np.isfinite(meas_inductance) & (meas_freq > 0)
        meas_freq = meas_freq[meas_mask]
        meas_zmag = meas_zmag[meas_mask]
        meas_inductance = meas_inductance[meas_mask]
        meas_order = np.argsort(meas_freq)
        meas_freq = meas_freq[meas_order]
        meas_zmag = meas_zmag[meas_order]
        meas_inductance = meas_inductance[meas_order]
        if meas_freq.size:
            in_measurement_range = (freq_sim >= meas_freq[0]) & (freq_sim <= meas_freq[-1])
            freq_sim = freq_sim[in_measurement_range]
            zmag_sim = zmag_sim[in_measurement_range]
            ind_sim = ind_sim[in_measurement_range]

    scaled_ind_sim, unit_label = engineering_scale(ind_sim, "H")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=COMPARISON_FIGURE_SIZE, sharex=True)
    ax1.loglog(freq_sim, zmag_sim, color="r", linestyle="-", label="LTspice Simulation |Z|")
    if meas_freq is not None and meas_zmag is not None:
        ax1.loglog(meas_freq, meas_zmag, color="k", linestyle="--", label="Measured |Z|")
    ax1.set_ylabel("Zmag [ohm]")
    ax1.set_title(title)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="best")

    ax2.semilogx(freq_sim, np.maximum(scaled_ind_sim, 0), color="r", linestyle="-", label="LTspice Simulation Ls")
    if meas_freq is not None and meas_inductance is not None:
        meas_scaled_ind, meas_unit_label = engineering_scale(meas_inductance, "H")
        ax2.semilogx(meas_freq, np.maximum(meas_scaled_ind, 0), color="k", linestyle="--", label="Measured Ls")
        if meas_unit_label != unit_label:
            unit_label = meas_unit_label
    ax2.set_xlabel("Frequency [Hz]")
    ax2.set_ylabel(f"Series inductance [{unit_label}]")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="best")

    fig.tight_layout()
    return fig


def build_model_files(
    model_name: str,
    coil_type: str,
    model_type: str,
    rl_stages: int,
    multi_res_stages: int,
    destination_dir: Optional[Path] = None,
    ltspice_exe: Optional[str] = None,
    parameter_values: Optional[Dict[str, float]] = None,
    cm_s1p_path: Optional[str] = None,
    dm_s1p_path: Optional[str] = None,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
) -> Dict[str, list[Path]]:
    destination_dir = destination_dir or TEMPLATE_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)

    selected_coil_type = coil_type

    written_paths: list[Path] = []
    source_asc, source_asy = TEMPLATE_FILES[selected_coil_type]
    source_asc_path = TEMPLATE_DIR / source_asc
    source_asy_path = TEMPLATE_DIR / source_asy
    source_cir_name = CIR_TEMPLATE_FILES[selected_coil_type]
    source_cir_path = TEMPLATE_DIR / source_cir_name

    if not source_asc_path.exists() or not source_asy_path.exists() or not source_cir_path.exists():
        raise FileNotFoundError(f"Could not find LTspice templates for {selected_coil_type} in {TEMPLATE_DIR}")

    output_name = normalize_model_name(model_name, selected_coil_type)
    output_asc_path = destination_dir / f"{output_name}.asc"
    output_asy_path = destination_dir / f"{output_name}.asy"
    output_cir_path = destination_dir / f"{output_name}.cir"

    original_values = parse_params_from_asc(source_asc_path)
    modified_values = compute_modified_values(
        original_values,
        selected_coil_type,
        rl_stages,
        multi_res_stages,
        model_type,
        parameter_values=parameter_values,
    )

    print(f"Generating {selected_coil_type} model: {output_name}")
    print("Original values:")
    for key in sorted(original_values):
        if key in PARAMETER_KEYS:
            print(f"  {key} = {original_values[key]}")

    print("Modified values:")
    for key in sorted(modified_values):
        if key in PARAMETER_KEYS:
            print(f"  {key} = {modified_values[key]}")

    asc_text = source_asc_path.read_text(encoding="utf-8")
    asy_text = source_asy_path.read_text(encoding="utf-8")
    cir_text = source_cir_path.read_text(encoding="utf-8")

    updated_asc = replace_parameter_values(asc_text, modified_values)
    updated_asy = replace_symbol_name(asy_text, output_name)
    updated_cir = replace_parameter_values(cir_text, modified_values)

    output_asc_path.write_text(updated_asc, encoding="utf-8")
    output_asy_path.write_text(updated_asy, encoding="utf-8")
    output_cir_path.write_text(updated_cir, encoding="utf-8")
    written_paths.extend([output_asc_path, output_asy_path, output_cir_path])

    testbench_path = create_temp_testbench(output_name, selected_coil_type, destination_dir)
    print(f"Created temporary testbench: {testbench_path}")

    simulation_path = None
    cleanup_paths = [testbench_path]
    try:
        simulation_path = run_ltspice_simulation(testbench_path, ltspice_exe=ltspice_exe)
        if simulation_path is not None:
            cleanup_paths.append(simulation_path)
            cleanup_paths.append(testbench_path.with_suffix(".log"))
            cleanup_paths.append(testbench_path.with_suffix(".op"))
            cleanup_paths.append(testbench_path.with_suffix(".op.raw"))
            cleanup_paths.append(testbench_path.with_suffix(".net"))

            cm_measurement_path = Path(cm_s1p_path) if cm_s1p_path else Path(CM_S1P_PATH)
            dm_measurement_path = Path(dm_s1p_path) if dm_s1p_path else Path(DM_S1P_PATH)
            if cm_measurement_path.exists():
                print(f"Comparing LTspice results with CM measurement: {cm_measurement_path}")
            else:
                cm_measurement_path = None
            if dm_measurement_path.exists():
                print(f"Comparing LTspice results with DM measurement: {dm_measurement_path}")
            else:
                dm_measurement_path = None

            signal_map = {
                "1~": {
                    "cm": ("V(V_CM_1phase)", "I(I_CM_1phase)"),
                    "dm": ("V(V_DM_1phase)", "I(I_DM_1phase)"),
                },
                "3~": {
                    "cm": ("V(V_CM_3phase)", "I(I_CM_3phase)"),
                    "dm": ("V(V_DM_3phase)", "I(I_DM_3phase)"),
                },
                "Single": {
                    "cm": ("V(V_CM_1phase)", "I(I_CM_1phase)"),
                },
            }

            if selected_coil_type == "Single":
                cm_voltage, cm_current = signal_map["Single"]["cm"]
                single_fig = plot_impedance_comparison(
                    simulation_path,
                    cm_voltage,
                    cm_current,
                    title=f"Impedance Comparison (Single) - {output_name}",
                    measurement_path=cm_measurement_path,
                    freq_min=freq_min,
                    freq_max=freq_max,
                )
                single_fig.show()
            else:
                selected_signals = signal_map.get(selected_coil_type)
                if selected_signals is None:
                    print(f"No signal mapping available for coil type {selected_coil_type}; skipping comparison plots.")
                else:
                    cm_voltage, cm_current = selected_signals["cm"]
                    dm_voltage, dm_current = selected_signals["dm"]

                    cm_fig = plot_impedance_comparison(
                        simulation_path,
                        cm_voltage,
                        cm_current,
                        title=f"CM Comparison ({selected_coil_type}) - {output_name}",
                        measurement_path=cm_measurement_path,
                        freq_min=freq_min,
                        freq_max=freq_max,
                    )
                    dm_fig = plot_impedance_comparison(
                        simulation_path,
                        dm_voltage,
                        dm_current,
                        title=f"DM Comparison ({selected_coil_type}) - {output_name}",
                        measurement_path=dm_measurement_path,
                        freq_min=freq_min,
                        freq_max=freq_max,
                    )

                    # Only show the two newly generated comparison figures.
                    cm_fig.show()
                    dm_fig.show()
    finally:
        for artifact in cleanup_paths:
            try:
                if artifact.exists() and artifact.is_file():
                    artifact.unlink()
            except OSError:
                pass

    return {"asc": [output_asc_path], "asy": [output_asy_path], "cir": [output_cir_path]}


def run_generation(
    model_name: Optional[str] = None,
    coil_type: Optional[str] = None,
    model_type: str = "CM",
    rl_stages: Optional[int] = None,
    multi_res_stages: Optional[int] = None,
    output_dir: Optional[Path | str] = None,
    ltspice_exe: Optional[str] = None,
    parameter_values: Optional[Dict[str, float]] = None,
    cm_s1p_path: Optional[str] = None,
    dm_s1p_path: Optional[str] = None,
    freq_min: Optional[float] = None,
    freq_max: Optional[float] = None,
) -> Dict[str, list[Path]]:
    effective_model_name = model_name or DEFAULT_SETTINGS["model_name"]
    effective_coil_type = coil_type or DEFAULT_SETTINGS["coil_type"]
    effective_model_type = model_type.upper()

    model_type_key = effective_model_type.lower()
    defaults_for_model = DEFAULT_SETTINGS[model_type_key]
    effective_rl_stages = rl_stages if rl_stages is not None else defaults_for_model["rl_stages"]
    effective_multi_res_stages = (
        multi_res_stages if multi_res_stages is not None else defaults_for_model["multi_res_stages"]
    )

    effective_output_dir = Path(output_dir).resolve() if output_dir is not None else TEMPLATE_DIR
    return build_model_files(
        effective_model_name,
        effective_coil_type,
        effective_model_type,
        int(effective_rl_stages),
        int(effective_multi_res_stages),
        effective_output_dir,
        ltspice_exe=ltspice_exe,
        parameter_values=parameter_values,
        cm_s1p_path=cm_s1p_path,
        dm_s1p_path=dm_s1p_path,
        freq_min=freq_min,
        freq_max=freq_max,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=SCRIPT_TITLE)
    parser.add_argument("--model-name", default=DEFAULT_SETTINGS["model_name"])
    parser.add_argument("--coil-type", choices=["1~", "3~", "Single"], default=DEFAULT_SETTINGS["coil_type"])
    parser.add_argument("--model-type", choices=["CM", "DM"], default="CM")
    parser.add_argument("--rl-stages", type=int, default=None)
    parser.add_argument("--multi-res-stages", type=int, default=None)
    parser.add_argument("--output-dir", default=str(TEMPLATE_DIR))
    parser.add_argument("--ltspice-exe", default=LTSPICE_EXE)
    args = parser.parse_args()

    result = run_generation(
        model_name=args.model_name,
        coil_type=args.coil_type,
        model_type=args.model_type,
        rl_stages=args.rl_stages,
        multi_res_stages=args.multi_res_stages,
        output_dir=args.output_dir,
        ltspice_exe=args.ltspice_exe,
    )
    print(f"Created files: {result['asc']} and {result['asy']} and {result['cir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())