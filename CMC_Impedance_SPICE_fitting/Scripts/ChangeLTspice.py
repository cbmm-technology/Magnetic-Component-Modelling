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


MAIN_PATH = Path(__file__).resolve().parent.parent
SCRIPT_PATH = MAIN_PATH / "Scripts"
TEMPLATE_DIR = MAIN_PATH / "Templates"
CM_S1P_PATH = ""
DM_S1P_PATH = ""
LTSPICE_EXE = str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ADI" / "LTspice" / "LTspice.exe")
TEMPLATE_FILES = {
    "1~": ("CMC_CI_1~.asc", "CMC_CI_1~.asy"),
    "3~": ("CMC_CI_3~.asc", "CMC_CI_3~.asy"),
}
TESTBENCH_FILES = {
    "1~": "CMC_CI_Test_1~.asc",
    "3~": "CMC_CI_Test_3~.asc",
}

DEFAULT_SETTINGS = {
    "model_name": "TEST_TEST222",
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


def apply_stage_constraints(values: Dict[str, float], rl_stages: int, multi_res_stages: int) -> Dict[str, float]:
    updated = dict(values)

    if rl_stages <= 0:
        updated["R2"] = 0.0
        updated["R3"] = 0.0
        updated["Rdiff3"] = 0.0
        updated["L2"] = 0.0
        updated["L3"] = 0.0
        updated["Ldiff3"] = 0.0
    elif rl_stages == 1:
        updated["R3"] = 0.0
        updated["Rdiff3"] = 0.0
        updated["L3"] = 0.0
        updated["Ldiff3"] = 0.0
    elif rl_stages == 2:
        updated["Rdiff3"] = 0.0
        updated["Ldiff3"] = 0.0

    if multi_res_stages <= 0:
        updated["R_CM_2"] = 0.0
        updated["L_CM_2"] = 0.0
        updated["C_CM_2"] = 1e-15
        updated["R_CM_3"] = 0.0
        updated["L_CM_3"] = 0.0
        updated["C_CM_3"] = 1e-15
        updated["R_DM_2"] = 0.0
        updated["L_DM_2"] = 0.0
        updated["C_DM_2"] = 1e-15
        updated["R_DM_3"] = 0.0
        updated["L_DM_3"] = 0.0
        updated["C_DM_3"] = 1e-15
    elif multi_res_stages == 1:
        updated["R_CM_3"] = 0.0
        updated["L_CM_3"] = 0.0
        updated["C_CM_3"] = 1e-15
        updated["R_DM_3"] = 0.0
        updated["L_DM_3"] = 0.0
        updated["C_DM_3"] = 1e-15

    return updated


def compute_modified_values(original_values: Dict[str, float], coil_type: str, rl_stages: int, multi_res_stages: int) -> Dict[str, float]:
    modified = {}
    for key in PARAMETER_KEYS:
        if key in original_values:
            scale = determine_scale(key, coil_type)
            modified[key] = original_values[key] * scale
        else:
            modified[key] = 0.0

    modified = apply_stage_constraints(modified, rl_stages, multi_res_stages)
    return modified


def format_value(value: float) -> str:
    return format(value, ".15g")


def replace_parameter_values(asc_text: str, values: Dict[str, float]) -> str:
    updated_text = asc_text
    for key, value in values.items():
        pattern = re.compile(
            rf"(?P<prefix>!?\s*\.param\s+){re.escape(key)}(?P<suffix>\s*=\s*)([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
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


def replace_testbench_model_name(testbench_text: str, model_name: str, coil_type: str) -> str:
    lines = testbench_text.splitlines()
    updated_lines = []
    original_symbol = "CMC_CI_1~" if coil_type == "1~" else "CMC_CI_3~"

    for line in lines:
        if line.startswith(f"SYMBOL {original_symbol} "):
            line = line.replace(f"SYMBOL {original_symbol} ", f"SYMBOL {model_name} ", 1)
        updated_lines.append(line)

    return "\n".join(updated_lines) + ("\n" if testbench_text.endswith("\n") else "")


def update_testbench_model_symbols(model_name: str, coil_type: str) -> Path:
    testbench_path = TEMPLATE_DIR / TESTBENCH_FILES[coil_type]
    if not testbench_path.exists():
        raise FileNotFoundError(f"Could not find testbench {testbench_path}")

    testbench_text = testbench_path.read_text(encoding="utf-8")
    updated_testbench = replace_testbench_model_name(testbench_text, model_name, coil_type)
    testbench_path.write_text(updated_testbench, encoding="utf-8")
    return testbench_path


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


def parse_s1p(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    freqs: list[float] = []
    vals: list[complex] = []
    header = ""
    reference_impedance = 50.0
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                header = stripped.lower()
                match_ref = re.search(r"\br\s+([0-9.]+)", stripped, flags=re.IGNORECASE)
                if match_ref:
                    reference_impedance = float(match_ref.group(1))
                continue
            if stripped.startswith("!"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                continue
            try:
                freq = float(parts[0])
            except ValueError:
                continue

            if "db" in header:
                if len(parts) < 3:
                    continue
                try:
                    mag_db = float(parts[1])
                    phase_deg = float(parts[2])
                except ValueError:
                    continue
                mag_lin = 10 ** (mag_db / 20.0)
                phase_rad = np.deg2rad(phase_deg)
                value = mag_lin * np.exp(1j * phase_rad)
            elif len(parts) >= 3:
                try:
                    real_part = float(parts[1])
                    imag_part = float(parts[2])
                except ValueError:
                    continue
                value = real_part + 1j * imag_part
            else:
                try:
                    value = complex(float(parts[1]))
                except ValueError:
                    continue

            freqs.append(freq)
            vals.append(value)

    if not freqs:
        raise ValueError(f"No usable S-parameter data found in {path}")
    return np.array(freqs), np.array(vals), float(reference_impedance)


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
    one_phase_voltage_name: str,
    one_phase_current_name: str,
    three_phase_voltage_name: str,
    three_phase_current_name: str,
    title: str,
    measurement_path: Optional[Path] = None,
):
    freq_1, zmag_1, ind_1 = compute_impedance_series(raw_path, one_phase_voltage_name, one_phase_current_name)
    freq_3, zmag_3, ind_3 = compute_impedance_series(raw_path, three_phase_voltage_name, three_phase_current_name)

    meas_freq = None
    meas_zmag = None
    meas_inductance = None
    if measurement_path is not None and measurement_path.exists():
        meas_freq, meas_s11, z0 = parse_s1p(measurement_path)
        meas_impedance = z0 * (1 + meas_s11) / (1 - meas_s11)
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

    scaled_ind_1, unit_label = engineering_scale(ind_1, "H")
    scaled_ind_3, _ = engineering_scale(ind_3, "H")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.loglog(freq_1, zmag_1, color="tab:blue", label="LTspice 1~")
    ax1.loglog(freq_3, zmag_3, color="tab:red", label="LTspice 3~")
    if meas_freq is not None and meas_zmag is not None:
        ax1.loglog(meas_freq, meas_zmag, color="tab:green", linestyle="--", label="Measurement")
    ax1.set_ylabel("Zmag [ohm]")
    ax1.set_title(title)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="best")

    ax2.semilogx(freq_1, np.maximum(scaled_ind_1, 0), color="tab:blue", label="LTspice 1~")
    ax2.semilogx(freq_3, np.maximum(scaled_ind_3, 0), color="tab:red", label="LTspice 3~")
    if meas_freq is not None and meas_inductance is not None:
        meas_scaled_ind, meas_unit_label = engineering_scale(meas_inductance, "H")
        ax2.semilogx(meas_freq, np.maximum(meas_scaled_ind, 0), color="tab:green", linestyle="--", label="Measurement")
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
) -> Dict[str, list[Path]]:
    destination_dir = destination_dir or TEMPLATE_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)

    selected_coil_type = coil_type
    other_coil_type = "3~" if selected_coil_type == "1~" else "1~"
    coil_types = [selected_coil_type, other_coil_type]

    written_paths: list[Path] = []
    output_names: dict[str, str] = {}

    for variant_coil_type in coil_types:
        source_asc, source_asy = TEMPLATE_FILES[variant_coil_type]
        source_asc_path = TEMPLATE_DIR / source_asc
        source_asy_path = TEMPLATE_DIR / source_asy

        if not source_asc_path.exists() or not source_asy_path.exists():
            raise FileNotFoundError(f"Could not find LTspice templates for {variant_coil_type} in {TEMPLATE_DIR}")

        output_name = normalize_model_name(model_name, variant_coil_type)
        output_name = f"{output_name}_{'1phase' if variant_coil_type == '1~' else '3phase'}"
        output_names[variant_coil_type] = output_name
        output_asc_path = destination_dir / f"{output_name}.asc"
        output_asy_path = destination_dir / f"{output_name}.asy"

        effective_rl_stages = 0 if model_type == "DM" else rl_stages
        original_values = parse_params_from_asc(source_asc_path)
        modified_values = compute_modified_values(original_values, variant_coil_type, effective_rl_stages, multi_res_stages)

        print(f"Generating {variant_coil_type} model: {output_name}")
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

        updated_asc = replace_parameter_values(asc_text, modified_values)
        updated_asy = replace_symbol_name(asy_text, output_name)

        output_asc_path.write_text(updated_asc, encoding="utf-8")
        output_asy_path.write_text(updated_asy, encoding="utf-8")
        written_paths.extend([output_asc_path, output_asy_path])

    testbench_path = update_testbench_model_symbols(output_names[selected_coil_type], selected_coil_type)
    print(f"Updated testbench: {testbench_path}")

    simulation_path = run_ltspice_simulation(testbench_path, ltspice_exe=ltspice_exe)
    if simulation_path is not None:
        cm_measurement_path = Path(CM_S1P_PATH)
        dm_measurement_path = Path(DM_S1P_PATH)
        if cm_measurement_path.exists():
            print(f"Comparing LTspice results with CM measurement: {cm_measurement_path}")
        else:
            cm_measurement_path = None
        if dm_measurement_path.exists():
            print(f"Comparing LTspice results with DM measurement: {dm_measurement_path}")
        else:
            dm_measurement_path = None

        try:
            figures = []
            figures.append(
                plot_impedance_comparison(
                    simulation_path,
                    "V(v_cm_1phase)",
                    "I(I_CM_1phase)",
                    "V(v_cm_3phase)",
                    "I(I_CM_3phase)",
                    "CM",
                    cm_measurement_path,
                )
            )
            figures.append(
                plot_impedance_comparison(
                    simulation_path,
                    "V(v_dm_1phase)",
                    "I(I_DM_1phase)",
                    "V(v_dm_3phase)",
                    "I(I_DM_3phase)",
                    "DM",
                    dm_measurement_path,
                )
            )
            if figures:
                plt.show()
        except Exception as exc:
            print(f"Failed to create LTspice comparison plot: {exc}")

    return {"asc": [destination_dir / f"{output_names['1~']}.asc", destination_dir / f"{output_names['3~']}.asc"], "asy": [destination_dir / f"{output_names['1~']}.asy", destination_dir / f"{output_names['3~']}.asy"]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LTspice model files from the fitting UI settings")
    parser.add_argument("--model-name", default=DEFAULT_SETTINGS["model_name"])
    parser.add_argument("--coil-type", choices=["1~", "3~"], default=DEFAULT_SETTINGS["coil_type"])
    parser.add_argument("--model-type", choices=["CM", "DM"], default="CM")
    parser.add_argument("--rl-stages", type=int, default=None)
    parser.add_argument("--multi-res-stages", type=int, default=None)
    parser.add_argument("--output-dir", default=str(TEMPLATE_DIR))
    parser.add_argument("--ltspice-exe", default=LTSPICE_EXE)
    args = parser.parse_args()

    model_type_key = args.model_type.lower()
    defaults_for_model = DEFAULT_SETTINGS[model_type_key]
    rl_stages = args.rl_stages if args.rl_stages is not None else defaults_for_model["rl_stages"]
    multi_res_stages = args.multi_res_stages if args.multi_res_stages is not None else defaults_for_model["multi_res_stages"]

    settings = {
        "model_name": args.model_name or DEFAULT_SETTINGS["model_name"],
        "coil_type": args.coil_type,
        "model_type": args.model_type,
        "rl_stages": rl_stages,
        "multi_res_stages": multi_res_stages,
    }

    output_dir = Path(args.output_dir).resolve()
    result = build_model_files(
        settings["model_name"],
        settings["coil_type"],
        settings["model_type"],
        int(settings["rl_stages"]),
        int(settings["multi_res_stages"]),
        output_dir,
        ltspice_exe=args.ltspice_exe,
    )
    print(f"Created files: {result['asc']} and {result['asy']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())