"""Entry point for the Complex Permeability RL Ladder Fitting Tool."""

import os
import sys
from pathlib import Path

import numpy as np
import tkinter as tk

MAIN_PATH = Path(__file__).resolve().parent
SCRIPT_PATH = MAIN_PATH / "Scripts"
if str(SCRIPT_PATH) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH))

from gui_app import PermeabilityFitterGUI  # noqa: E402  (import needs sys.path set up first)
# ==============================================================================
# CONSTANTS & FILE INPUT
# ==============================================================================

DEFAULT_CM_S1P_FILE_PATH = ""
DEFAULT_DM_S1P_FILE_PATH = ""

# Path to the LTspice executable; edit this if LTspice is installed elsewhere.
DEFAULT_LTSPICE_EXE_PATH = str(Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "ADI" / "LTspice" / "LTspice.exe")

DEFAULT_OUTPUT_FILE_PATH = str(MAIN_PATH / "Models" / "ltspice_model.txt")
CM_S1P_FILE_PATH = os.environ.get("CM_S1P_FILE_PATH", DEFAULT_CM_S1P_FILE_PATH)
DM_S1P_FILE_PATH = os.environ.get("DM_S1P_FILE_PATH", DEFAULT_DM_S1P_FILE_PATH)
LTSPICE_EXE_PATH = os.environ.get("LTSPICE_EXE_PATH", DEFAULT_LTSPICE_EXE_PATH)
OUTPUT_FILE_PATH = os.environ.get("LTSPICE_MODEL_OUTPUT_PATH", DEFAULT_OUTPUT_FILE_PATH)

def cleanup_temporary_ltspice_files(base_dir):
    patterns = [
        "*_tmp_testbench.asc",
        "*_tmp_testbench.raw",
        "*_tmp_testbench.log",
        "*_tmp_testbench.op",
        "*_tmp_testbench.op.raw",
        "*_tmp_testbench.net",
        "*.raw",
        "*.log",
        "*.op",
        "*.op.raw",
    ]
    for pattern in patterns:
        for candidate in base_dir.glob(pattern):
            try:
                if candidate.is_file():
                    candidate.unlink()
            except OSError:
                pass


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    workspace_dir = MAIN_PATH

    # Launch GUI
    root = tk.Tk()
    app = PermeabilityFitterGUI(
        root,
        np.array([]),
        np.array([]),
        cm_s1p_path=CM_S1P_FILE_PATH,
        dm_s1p_path=DM_S1P_FILE_PATH,
        ltspice_exe_path=LTSPICE_EXE_PATH,
    )

    # Run application
    root.mainloop()

    cleanup_temporary_ltspice_files(workspace_dir)
    cleanup_temporary_ltspice_files(workspace_dir / "Models")

    # Print results on exit
    app.print_final_parameters()