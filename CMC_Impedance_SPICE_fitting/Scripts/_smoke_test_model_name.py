import os
import sys
import tempfile
import tkinter as tk

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from gui_app import PermeabilityFitterGUI

tmp_dir = os.path.join(tempfile.gettempdir(), "Nanomacs_CMC_Design8")
os.makedirs(tmp_dir, exist_ok=True)
s1p_path = os.path.join(tmp_dir, "CM.s1p")
with open(s1p_path, "w") as f:
    f.write("# Hz S RI R 50\n1e6 0.1 0.0\n2e6 0.1 0.0\n")

root = tk.Tk()
app = PermeabilityFitterGUI(root, np.array([]), np.array([]), cm_s1p_path="", dm_s1p_path="")
app.cm_s1p_path_var.set(s1p_path)
app.on_s1p_path_changed("CM")
print("Model name:", app.model_name_var.get())
root.destroy()
