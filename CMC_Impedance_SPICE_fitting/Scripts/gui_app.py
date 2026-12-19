"""Tkinter GUI application for the RL ladder permeability fitting tool."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

MAIN_PATH = Path(__file__).resolve().parent.parent

from config import (
    MIN_STAGE_COUNT,
    MAX_STAGE_COUNT,
    MULTI_RES_STAGE_OPTIONS,
    PARAM_MIN,
    PARAM_MAX,
    RESONANCE_STAGE_COUNT,
    DEFAULT_RESONANCE_R,
    DEFAULT_RESONANCE_L,
    DEFAULT_RESONANCE_C,
    DISABLED_R_VALUE,
    DISABLED_L_VALUE,
    DISABLED_C_VALUE,
    DEFAULT_NO_DATA_R0,
    DEFAULT_NO_DATA_L0,
    DEFAULT_NO_DATA_C0,
)
from circuit_model import (
    parse_s1p,
    estimate_base_rl,
    estimate_capacitance,
    get_default_stage_counts,
    log10_clamped,
    get_resonance_resistance_factor,
    get_gui_calculation_coil_type,
    safe_positive_range,
    detect_local_extrema,
    detect_resonance_points,
    estimate_rlc_branch,
    compute_circuit_stages,
    compute_display_parallel_rlc_impedance,
)

class PermeabilityFitterGUI:
    def __init__(self, root, freqs, Z_meas, cm_s1p_path="", dm_s1p_path="", ltspice_exe_path=""):
        self.root = root
        self.root.title("Complex Permeability RL Ladder Fitting Tool")
        try:
            # Windows fullscreen for immediate fitting workflow.
            self.root.state("zoomed")
        except tk.TclError:
            try:
                self.root.attributes("-zoomed", True)
            except tk.TclError:
                pass
        self.default_freqs = freqs
        self.default_Z_meas = Z_meas
        self.default_file_path = cm_s1p_path
        self.ltspice_exe_path = ltspice_exe_path
        self.max_stage_count = MAX_STAGE_COUNT
        self.stage_groups = []
        self._plot_update_job = None
        self._layout_initialized = False
        self._single_rs_initialized = False
        self.model_states = {
            "CM": self._create_model_state("CM", cm_s1p_path),
            "DM": self._create_model_state("DM", dm_s1p_path),
        }

        if self.model_states["CM"]["has_data"]:
            self.current_model_type = "CM"
        elif self.model_states["DM"]["has_data"]:
            self.current_model_type = "DM"
        else:
            self.current_model_type = "CM"

        active_state = self.model_states[self.current_model_type]
        self.freqs = active_state["freqs"]
        self.Z_meas = active_state["Z_meas"]
        self.omega = 2 * np.pi * self.freqs
        self.rl_stage_count = active_state["rl_stage_count"]
        self.multi_res_stage_count = active_state["multi_res_stage_count"]
        self.total_stage_count = 1 + self.rl_stage_count + self.multi_res_stage_count
        self.active_stage = active_state["active_stage"]

        self.R0 = active_state["base_r0"]
        self.L0 = active_state["base_l0"]
        self.C0 = active_state["base_c0"]
        self.Rs = active_state["rs"]
        self.r0_var = tk.DoubleVar(value=active_state["r0"])
        self.l0_var = tk.DoubleVar(value=active_state["l0"])
        self.c0_var = tk.DoubleVar(value=active_state["c0"])
        self.rs_var = tk.DoubleVar(value=active_state["rs"])
        
        # Slider Variables (k1, l1 to k4, l4) bounded between 0.0001 and 0.9999
        self.k_vars = [tk.DoubleVar(value=val) for val in active_state["k_vals"]]
        self.l_vars = [tk.DoubleVar(value=val) for val in active_state["l_vals"]]
        
        # Output stored parameters
        self.final_R = []
        self.final_L = []
        self.final_r0 = self.R0
        self.final_l0 = self.L0
        self.final_c0 = self.C0
        self.final_rs = self.Rs
        self.resonance_marker_lines = {}
        self.active_marker_target = None
        self.dragging_resonance_marker = None
        
        self.setup_ui()
        self.apply_model_state(self.current_model_type)
        self.update_plots()

    def _create_model_state(self, model_type, file_path):
        freq_min, freq_max = None, None
        freqs, Z_meas = parse_s1p(file_path, freq_min=freq_min, freq_max=freq_max)
        has_data = bool(freqs.size and Z_meas.size)
        if has_data:
            base_r0, base_l0 = estimate_base_rl(freqs, Z_meas)
            base_c0 = estimate_capacitance(freqs, Z_meas)
        else:
            base_r0, base_l0, base_c0 = DEFAULT_NO_DATA_R0, DEFAULT_NO_DATA_L0, DEFAULT_NO_DATA_C0
        return {
            "model_type": model_type,
            "file_path": file_path,
            "freqs": freqs,
            "Z_meas": Z_meas,
            "has_data": has_data,
            "base_r0": base_r0,
            "base_l0": base_l0,
            "base_c0": base_c0,
            "r0": base_r0,
            "l0": base_l0,
            "c0": base_c0,
            "c0_min": None,
            "c0_max": None,
            "rs": 1e-3 if model_type == "DM" else 0.0,
            "k_vals": [PARAM_MIN for _ in range(self.max_stage_count)],
            "l_vals": [PARAM_MIN for _ in range(self.max_stage_count)],
            "rl_stage_count": get_default_stage_counts(model_type)[0],
            "multi_res_stage_count": get_default_stage_counts(model_type)[1],
            "active_stage": 0,
            "resonance_stages": [None for _ in range(RESONANCE_STAGE_COUNT)],
            "resonance_seeded": [False for _ in range(RESONANCE_STAGE_COUNT)],
            "resonance_freqs": [None for _ in range(RESONANCE_STAGE_COUNT)],
            "resonance_freqs_ant": [None for _ in range(RESONANCE_STAGE_COUNT)],
            "resonance_freqs_prev": [None for _ in range(RESONANCE_STAGE_COUNT)],
            "final_R": [],
            "final_L": [],
        }

    def setup_ui(self):
        # Frame Layout
        control_outer = ttk.Frame(self.root)
        control_outer.pack(side=tk.LEFT, fill=tk.Y)

        control_frame = ttk.Frame(control_outer, padding="10")
        self.control_frame = control_frame
        control_frame.pack(side=tk.LEFT, fill=tk.Y)

        plot_frame = ttk.Frame(self.root, padding="10")
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Title/Info
        ttk.Label(control_frame, text="Stage Dividing Parameters", font=("Helvetica", 12, "bold")).pack(anchor=tk.W, pady=5)
        ttk.Separator(control_frame, orient='horizontal').pack(fill='x', pady=10)

        settings_frame = ttk.Frame(control_frame)
        settings_frame.pack(fill=tk.X, pady=(0, 8))
        settings_frame.columnconfigure(1, weight=1)
        settings_frame.columnconfigure(4, weight=1)

        self.model_name_var = tk.StringVar(value="")
        self.cm_s1p_path_var = tk.StringVar(value=self.model_states["CM"]["file_path"])
        self.dm_s1p_path_var = tk.StringVar(value=self.model_states["DM"]["file_path"])
        self.freq_min_var = tk.StringVar(value="")
        self.freq_max_var = tk.StringVar(value="")
        self.model_type_var = tk.StringVar(value=self.current_model_type)
        self.coil_type_var = tk.StringVar(value="1~")
        self.rl_stage_count_var = tk.StringVar(value=str(self.rl_stage_count))
        self.multi_res_stage_count_var = tk.StringVar(value=str(self.multi_res_stage_count))

        ttk.Label(settings_frame, text="Model name:").grid(row=0, column=0, sticky=tk.W, padx=(0, 8), pady=2)
        self.model_name_entry = ttk.Entry(settings_frame, textvariable=self.model_name_var)
        self.model_name_entry.grid(row=0, column=1, sticky="ew", pady=2)

        self.cm_s1p_label = ttk.Label(settings_frame, text="CM S1P File:")
        self.cm_s1p_label.grid(row=1, column=0, sticky=tk.W, padx=(0, 8), pady=2)
        self.cm_s1p_entry = ttk.Entry(settings_frame, textvariable=self.cm_s1p_path_var)
        self.cm_s1p_entry.grid(row=1, column=1, columnspan=4, sticky="ew", pady=2)
        self.cm_s1p_button = ttk.Button(settings_frame, text="Browse...", command=lambda: self._browse_s1p_file("CM"))
        self.cm_s1p_button.grid(row=1, column=5, sticky=tk.W, padx=(6, 0), pady=2)

        self.dm_s1p_label = ttk.Label(settings_frame, text="DM S1P File:")
        self.dm_s1p_label.grid(row=2, column=0, sticky=tk.W, padx=(0, 8), pady=2)
        self.dm_s1p_entry = ttk.Entry(settings_frame, textvariable=self.dm_s1p_path_var)
        self.dm_s1p_entry.grid(row=2, column=1, columnspan=4, sticky="ew", pady=2)
        self.dm_s1p_button = ttk.Button(settings_frame, text="Browse...", command=lambda: self._browse_s1p_file("DM"))
        self.dm_s1p_button.grid(row=2, column=5, sticky=tk.W, padx=(6, 0), pady=2)

        ttk.Label(settings_frame, text="Freq range (Hz):").grid(row=3, column=0, sticky=tk.W, padx=(0, 8), pady=2)
        freq_range_row = ttk.Frame(settings_frame)
        freq_range_row.grid(row=3, column=1, sticky="ew", pady=2)
        freq_range_row.columnconfigure(1, weight=1)
        freq_range_row.columnconfigure(3, weight=1)
        ttk.Label(freq_range_row, text="from").grid(row=0, column=0, sticky=tk.W)
        self.freq_min_entry = ttk.Entry(freq_range_row, textvariable=self.freq_min_var, width=10)
        self.freq_min_entry.grid(row=0, column=1, sticky=tk.W, padx=(6, 12))
        ttk.Label(freq_range_row, text="to").grid(row=0, column=2, sticky=tk.W)
        self.freq_max_entry = ttk.Entry(freq_range_row, textvariable=self.freq_max_var, width=10)
        self.freq_max_entry.grid(row=0, column=3, sticky=tk.W, padx=(6, 0))

        self.model_type_label = ttk.Label(settings_frame, text="Model:")
        self.model_type_label.grid(row=4, column=0, sticky=tk.W, padx=(0, 8), pady=2)
        self.model_type_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.model_type_var,
            values=["CM", "DM"],
            state="readonly",
            width=8,
        )
        self.model_type_combo.grid(row=4, column=1, sticky=tk.W, pady=2)

        ttk.Label(settings_frame, text="RL Stages:").grid(row=4, column=3, sticky=tk.W, padx=(18, 8), pady=2)
        self.rl_stage_count_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.rl_stage_count_var,
            values=[str(i) for i in range(MIN_STAGE_COUNT, MAX_STAGE_COUNT + 1)],
            state="readonly",
            width=8,
        )
        self.rl_stage_count_combo.grid(row=4, column=4, sticky=tk.W, pady=2)

        ttk.Label(settings_frame, text="Coil Type:").grid(row=5, column=0, sticky=tk.W, padx=(0, 8), pady=2)
        self.coil_type_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.coil_type_var,
            values=["1~", "3~", "Single"],
            state="readonly",
            width=8,
        )
        self.coil_type_combo.grid(row=5, column=1, sticky=tk.W, pady=2)

        ttk.Label(settings_frame, text="Multi-Res Stages:").grid(row=5, column=3, sticky=tk.W, padx=(18, 8), pady=2)
        self.multi_res_stage_count_combo = ttk.Combobox(
            settings_frame,
            textvariable=self.multi_res_stage_count_var,
            values=[str(option) for option in MULTI_RES_STAGE_OPTIONS],
            state="readonly",
            width=8,
        )
        self.multi_res_stage_count_combo.grid(row=5, column=4, sticky=tk.W, pady=2)

        self.rl_stage_count_combo.bind("<<ComboboxSelected>>", self.on_stage_count_changed)
        self.multi_res_stage_count_combo.bind("<<ComboboxSelected>>", self.on_stage_count_changed)
        self.model_type_combo.bind("<<ComboboxSelected>>", self.on_model_type_changed)
        self.coil_type_combo.bind("<<ComboboxSelected>>", self.on_coil_type_changed)
        for entry, model_type in ((self.cm_s1p_entry, "CM"), (self.dm_s1p_entry, "DM")):
            entry.bind("<FocusOut>", lambda event, selected_model=model_type: self.on_s1p_path_changed(selected_model))
            entry.bind("<Return>", lambda event, selected_model=model_type: self.on_s1p_path_changed(selected_model))
        for entry in (self.freq_min_entry, self.freq_max_entry):
            entry.bind("<FocusOut>", self.on_source_settings_changed)
            entry.bind("<Return>", self.on_source_settings_changed)

        self.status_var = tk.StringVar(value="Adjust stage 0 first, then lock it to continue with stage 1.")

        button_row = ttk.Frame(control_frame)
        button_row.pack(fill=tk.X, pady=(0, 10))
        ttk.Button(button_row, text="Lock stage & next", command=self.lock_current_stage).pack(side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(button_row, text="Reset", command=self.reset_stages).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(6, 0))

        stage_scroll_frame = ttk.Frame(control_frame)
        stage_scroll_frame.pack(fill=tk.BOTH, expand=True)
        self.control_canvas = tk.Canvas(stage_scroll_frame, highlightthickness=0, borderwidth=0)
        self.control_scrollbar = ttk.Scrollbar(stage_scroll_frame, orient=tk.VERTICAL, command=self.control_canvas.yview)
        self.control_canvas.configure(yscrollcommand=self.control_scrollbar.set)
        self.control_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.control_scrollbar.place(relx=1.0, y=0, relheight=1.0, anchor="ne")
        self._control_scrollbar_visible = True

        self.stage_container = ttk.Frame(self.control_canvas)
        self._control_canvas_window = self.control_canvas.create_window((0, 0), window=self.stage_container, anchor="nw")
        self.stage_container.bind("<Configure>", self._on_control_frame_configure)
        self.control_canvas.bind("<Configure>", self._on_control_canvas_configure)
        for widget in (self.control_canvas, self.stage_container):
            widget.bind("<Enter>", lambda event: self._bind_control_mousewheel())
            widget.bind("<Leave>", lambda event: self._unbind_control_mousewheel())

        # Stage 0 and all later stages scroll together below the fixed settings.
        self.stage0_group = ttk.LabelFrame(self.stage_container, text=" Stage 0 ", padding="5")
        self.stage0_group.pack(fill=tk.X, pady=5)
        ttk.Label(self.stage0_group, text="Value", font=("Helvetica", 9, "bold")).grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        ttk.Label(self.stage0_group, text="Min", font=("Helvetica", 9, "bold")).grid(row=0, column=3, sticky=tk.W, padx=(0, 4))
        ttk.Label(self.stage0_group, text="Max", font=("Helvetica", 9, "bold")).grid(row=0, column=4, sticky=tk.W, padx=(0, 6))
        rs_min = 0.0
        rs_max = max(1.0, 1e-3 * 1000.0)
        self.stage0_controls = {}
        self.stage0_controls["rs"] = self._create_linear_slider_row(
            self.stage0_group,
            3,
            "Rs:",
            self.rs_var,
            lambda value: f"{value:.6e}",
            rs_min,
            rs_max,
            self.schedule_plot_update,
        )
        self.rs_slider = self.stage0_controls["rs"]["slider"]

        r0_min = max(PARAM_MIN, abs(self.R0) * 0.01 if abs(self.R0) > 0 else 1e-6)
        r0_max = max(r0_min * 10.0, abs(self.R0) * 10.0 if abs(self.R0) > 0 else 1.0)
        self.stage0_controls["r0"] = self._create_linear_slider_row(
            self.stage0_group,
            2,
            "R0:",
            self.r0_var,
            lambda value: f"{value:.2f}",
            r0_min,
            r0_max,
            self.schedule_plot_update,
        )
        self.r0_slider = self.stage0_controls["r0"]["slider"]
        self.r0_label = ttk.Label(self.stage0_group, text="")
        self.r0_label.grid_forget()
        self.r0_var.trace_add("write", lambda *args, lb=self.r0_label, v=self.r0_var: lb.config(text=f"{v.get():.2f}"))

        l0_min = max(PARAM_MIN, abs(self.L0) * 0.01 if abs(self.L0) > 0 else 1e-9)
        l0_max = max(l0_min * 10.0, abs(self.L0) * 10.0 if abs(self.L0) > 0 else 1.0)
        self.stage0_controls["l0"] = self._create_linear_slider_row(
            self.stage0_group,
            1,
            "L0:",
            self.l0_var,
            lambda value: f"{value:.6e}",
            l0_min,
            l0_max,
            self.schedule_plot_update,
        )
        self.l0_slider = self.stage0_controls["l0"]["slider"]
        self.l0_label = ttk.Label(self.stage0_group, text="")
        self.l0_label.grid_forget()
        self.l0_var.trace_add("write", lambda *args, lb=self.l0_label, v=self.l0_var: lb.config(text=f"{v.get():.6e}"))

        c0_min = max(1e-15, abs(self.C0) * 0.01 if abs(self.C0) > 0 else 1e-15)
        c0_max = max(c0_min * 10.0, abs(self.C0) * 10.0 if abs(self.C0) > 0 else 1e-9)
        self.stage0_controls["c0"] = self._create_linear_slider_row(
            self.stage0_group,
            4,
            "C0:",
            self.c0_var,
            lambda value: f"{value:.6e}",
            c0_min,
            c0_max,
            self.schedule_plot_update,
        )
        self.c0_slider = self.stage0_controls["c0"]["slider"]
        self.c0_label = ttk.Label(self.stage0_group, text="")
        self.c0_label.grid_forget()
        self.c0_var.trace_add("write", lambda *args, lb=self.c0_label, v=self.c0_var: lb.config(text=f"{v.get():.6e}"))
        self.stage0_group.columnconfigure(1, weight=1)

        self.stage_frames_container = ttk.Frame(self.stage_container)
        self.stage_frames_container.pack(fill=tk.X)

        # Create all possible dividing stages once, then hide the unused ones.
        for i in range(self.max_stage_count):
            stage_number = i + 1
            stage_group = ttk.LabelFrame(self.stage_frames_container, text=f" Stage {stage_number} ", padding="5")
            stage_group.pack(fill=tk.X, pady=5)

            self.stage_groups.append({
                "stage_number": stage_number,
                "frame": stage_group,
            })
            self.stage_groups[-1]["k_controls"] = self._create_linear_slider_row(
                stage_group,
                0,
                f"k{stage_number}:",
                self.k_vars[i],
                lambda value: f"{value:.4f}",
                PARAM_MIN,
                PARAM_MAX,
                self.schedule_plot_update,
                editable_bounds=False,
            )
            k_slider = self.stage_groups[-1]["k_controls"]["slider"]

            self.stage_groups[-1]["l_controls"] = self._create_linear_slider_row(
                stage_group,
                1,
                f"l{stage_number}:",
                self.l_vars[i],
                lambda value: f"{value:.4f}",
                PARAM_MIN,
                PARAM_MAX,
                self.schedule_plot_update,
                editable_bounds=False,
            )
            l_slider = self.stage_groups[-1]["l_controls"]["slider"]

            c0_row = ttk.Frame(stage_group)
            c0_row.grid(row=2, column=0, columnspan=5, sticky="ew")
            c0_row.columnconfigure(1, weight=1)
            self.stage_groups[-1]["c0_controls"] = self._create_linear_slider_row(
                c0_row,
                0,
                "C0:",
                self.c0_var,
                lambda value: f"{value:.6e}",
                c0_min,
                c0_max,
                self.schedule_plot_update,
            )
            c0_stage_slider = self.stage_groups[-1]["c0_controls"]["slider"]

            stage_group.columnconfigure(1, weight=1)
            self.stage_groups[-1].update({
                "k_slider": k_slider,
                "l_slider": l_slider,
                "c0_row": c0_row,
                "c0_slider": c0_stage_slider,
            })

        self.resonance_stage_groups = []
        self.resonance_stage_vars = [
            {
                "f_prev": tk.StringVar(value=""),
                "f": tk.StringVar(value=""),
                "f_ant": tk.StringVar(value=""),
                "r": tk.DoubleVar(value=DEFAULT_RESONANCE_R),
                "l": tk.DoubleVar(value=DEFAULT_RESONANCE_L),
                "c": tk.DoubleVar(value=DEFAULT_RESONANCE_C),
                "r_pos": tk.DoubleVar(value=0.0),
                "l_pos": tk.DoubleVar(value=0.0),
                "c_pos": tk.DoubleVar(value=0.0),
                "r_label": tk.StringVar(value="R(2nd): -"),
                "l_label": tk.StringVar(value="L(2nd): -"),
                "c_label": tk.StringVar(value="C(2nd): -"),
            },
            {
                "f_prev": tk.StringVar(value=""),
                "f": tk.StringVar(value=""),
                "f_ant": tk.StringVar(value=""),
                "r": tk.DoubleVar(value=DEFAULT_RESONANCE_R),
                "l": tk.DoubleVar(value=DEFAULT_RESONANCE_L),
                "c": tk.DoubleVar(value=DEFAULT_RESONANCE_C),
                "r_pos": tk.DoubleVar(value=0.0),
                "l_pos": tk.DoubleVar(value=0.0),
                "c_pos": tk.DoubleVar(value=0.0),
                "r_label": tk.StringVar(value="R(3rd): -"),
                "l_label": tk.StringVar(value="L(3rd): -"),
                "c_label": tk.StringVar(value="C(3rd): -"),
            },
        ]

        resonance_titles = [" Stage Second Resonance ", " Stage Third Resonance "]
        marker_palette = {"f_prev": "#d62728", "f_ant": "#1f77b4", "f": "#2ca02c"}
        for index, title in enumerate(resonance_titles):
            stage_frame = ttk.LabelFrame(self.stage_container, text=title, padding="5")
            stage_frame.pack(fill=tk.X, pady=5)
            stage_frame.columnconfigure(1, weight=1)
            stage_vars = self.resonance_stage_vars[index]
            if index == 0:
                freq_specs = [
                    ("f_prev", "f_Zmax,1 [Hz]:", True),
                    ("f_ant", "f_Zmin,1 [Hz]:", True),
                    ("f", "f_Zmax,2 [Hz]:", True),
                ]
            else:
                freq_specs = [
                    ("f_prev", "f_Zmax,2 [Hz]:", False),
                    ("f_ant", "f_Zmin,2 [Hz]:", True),
                    ("f", "f_Zmax,3 [Hz]:", True),
                ]

            stage_ui = {"frame": stage_frame}
            for row_idx, (freq_key, freq_label, marker_enabled) in enumerate(freq_specs):
                ttk.Label(stage_frame, text=freq_label).grid(row=row_idx + 1, column=0, sticky=tk.W, padx=(0, 6), pady=2)

                freq_entry = ttk.Entry(stage_frame, textvariable=stage_vars[freq_key], width=9)
                if not marker_enabled:
                    freq_entry.configure(state="readonly")
                freq_entry.grid(row=row_idx + 1, column=1, sticky="ew", padx=(0, 6), pady=2)

                marker_color = marker_palette[freq_key]
                marker_widget = tk.Label(
                    stage_frame,
                    text="Link",
                    width=8,
                    bg=marker_color,
                    fg="white",
                    relief=tk.RIDGE,
                    bd=1,
                )
                if marker_enabled:
                    marker_widget = tk.Button(
                        stage_frame,
                        text="Marker",
                        width=8,
                        bg=marker_color,
                        fg="white",
                        activebackground=marker_color,
                        activeforeground="white",
                        command=lambda stage_index=index, key=freq_key: self.on_resonance_marker(stage_index, key),
                    )
                marker_widget.grid(row=row_idx + 1, column=2, sticky="ew", padx=(0, 6), pady=2)

                stage_ui[f"{freq_key}_entry"] = freq_entry
                stage_ui[f"{freq_key}_marker"] = marker_widget

            calc_button = ttk.Button(
                stage_frame,
                text="Calc\nRLC",
                command=lambda stage_index=index: self.on_compute_resonance_stage(stage_index),
            )
            calc_button.grid(row=1, column=3, rowspan=3, sticky="nsew", padx=(8, 4), pady=(2, 0))

            default_button = ttk.Button(
                stage_frame,
                text="Use\ndefault values",
                command=lambda stage_index=index: self.on_use_default_resonance_values(stage_index),
            )
            default_button.grid(row=1, column=4, rowspan=3, sticky="nsew", padx=(0, 4), pady=(2, 0))

            stage_ui["default_button"] = default_button
            stage_ui["calc_button"] = calc_button
            stage_vars.update(stage_ui)

            self.resonance_stage_groups.append(stage_ui)
            slider_frame = ttk.Frame(stage_frame)
            slider_frame.grid(row=5, column=0, columnspan=6, sticky="ew", pady=(8, 0))
            slider_frame.columnconfigure(1, weight=1)
            self.resonance_stage_groups[-1]["r_controls"] = self._create_log_slider_row(
                slider_frame,
                0,
                f"R{index + 2}:",
                stage_vars["r"],
                stage_vars["r_pos"],
                lambda value: f"{value:.6g}",
                1.0,
                1e9,
                lambda stage_index=index: self.on_resonance_slider_changed(stage_index),
            )
            r_slider = self.resonance_stage_groups[-1]["r_controls"]["slider"]

            self.resonance_stage_groups[-1]["l_controls"] = self._create_log_slider_row(
                slider_frame,
                1,
                f"L{index + 2}:",
                stage_vars["l"],
                stage_vars["l_pos"],
                lambda value: f"{value:.6e}",
                1e-15,
                1e-3,
                lambda stage_index=index: self.on_resonance_slider_changed(stage_index),
            )
            l_slider = self.resonance_stage_groups[-1]["l_controls"]["slider"]

            self.resonance_stage_groups[-1]["c_controls"] = self._create_log_slider_row(
                slider_frame,
                2,
                f"C{index + 2}:",
                stage_vars["c"],
                stage_vars["c_pos"],
                lambda value: f"{value:.6e}",
                1e-15,
                1e-3,
                lambda stage_index=index: self.on_resonance_slider_changed(stage_index),
            )
            c_slider = self.resonance_stage_groups[-1]["c_controls"]["slider"]

            self.resonance_stage_groups[-1].update({
                "frame": stage_frame,
                "slider_frame": slider_frame,
                "r_slider": r_slider,
                "l_slider": l_slider,
                "c_slider": c_slider,
            })

        self.refresh_stage_visibility()
        self._apply_coil_type_visibility()

        bottom_button_row = ttk.Frame(control_frame)
        bottom_button_row.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(bottom_button_row, text="Create & Verify LTspice model", command=self.create_ltspice_model).pack(fill=tk.X)

        # Debug/status output stays at the bottom of the left (input) column so the
        # layout keeps exactly two columns: input on the left, plot on the right.
        self.status_label = ttk.Label(control_frame, textvariable=self.status_var, anchor=tk.W, justify=tk.LEFT, wraplength=280)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))

        # Matplotlib Figure Setup
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect("button_press_event", self.on_plot_click)

    def on_stage_count_changed(self, event=None):
        self._apply_stage_count_validation()
        self.refresh_stage_visibility()
        self.refresh_stage_states()
        self.schedule_plot_update(0)

    def _apply_stage_count_validation(self):
        model_type = self.model_type_var.get()
        rl_stage_count = self.get_selected_rl_stage_count()
        multi_res_stage_count = self.get_selected_multi_res_stage_count()

        if model_type == "DM" and rl_stage_count != 0:
            rl_stage_count = 0
            self.rl_stage_count_var.set("0")

        if model_type == "CM" and rl_stage_count > 3:
            rl_stage_count = 3
            self.rl_stage_count_var.set("3")

        self.rl_stage_count = rl_stage_count
        self.multi_res_stage_count = multi_res_stage_count
        self.total_stage_count = 1 + self.rl_stage_count + self.multi_res_stage_count
        if self.active_stage > self.total_stage_count - 1:
            self.active_stage = self.total_stage_count - 1

    def get_selected_rl_stage_count(self):
        try:
            value = int(self.rl_stage_count_var.get())
        except (TypeError, ValueError):
            value = get_default_stage_counts(self.current_model_type)[0]
        return max(MIN_STAGE_COUNT, min(MAX_STAGE_COUNT, value))

    def get_selected_multi_res_stage_count(self):
        try:
            value = int(self.multi_res_stage_count_var.get())
        except (TypeError, ValueError):
            value = get_default_stage_counts(self.current_model_type)[1]
        return max(0, min(RESONANCE_STAGE_COUNT, value))

    def refresh_stage_visibility(self):
        self.rl_stage_count = self.get_selected_rl_stage_count()
        self.multi_res_stage_count = self.get_selected_multi_res_stage_count()
        self.total_stage_count = 1 + self.rl_stage_count + self.multi_res_stage_count

        last_visible_widget = None

        for stage_info in self.stage_groups:
            stage_number = stage_info["stage_number"]
            frame = stage_info["frame"]
            if stage_number <= self.rl_stage_count:
                frame.pack(fill=tk.X, pady=5)
                last_visible_widget = frame
            else:
                frame.pack_forget()

            if stage_number == self.rl_stage_count:
                stage_info["c0_row"].grid()
            else:
                stage_info["c0_row"].grid_remove()

        if self.rl_stage_count == 0:
            self.stage_frames_container.pack_forget()
        else:
            self.stage_frames_container.pack(fill=tk.X)
            last_visible_widget = self.stage_frames_container

        for index, stage_info in enumerate(self.resonance_stage_groups):
            if index < self.multi_res_stage_count:
                stage_info["frame"].pack(fill=tk.X, pady=5)
                if last_visible_widget is not None:
                    stage_info["frame"].pack_configure(after=last_visible_widget)
                last_visible_widget = stage_info["frame"]
            else:
                stage_info["frame"].pack_forget()

    def _on_root_configure(self, event=None):
        if event is None:
            return
        width = max(150, int(event.width) - 20)
        self.status_label.configure(wraplength=width)

    def _on_control_frame_configure(self, event=None):
        self.control_canvas.configure(scrollregion=self.control_canvas.bbox("all"))
        self._on_root_configure(event)

    def _on_control_canvas_configure(self, event):
        required_width = max(self.stage0_group.winfo_reqwidth(), self.stage_container.winfo_reqwidth())
        self.control_canvas.itemconfigure(self._control_canvas_window, width=max(required_width, event.width))

    def _bind_control_mousewheel(self):
        self.control_canvas.bind_all("<MouseWheel>", self._on_control_mousewheel)
        self.control_canvas.bind_all("<Button-4>", self._on_control_mousewheel)
        self.control_canvas.bind_all("<Button-5>", self._on_control_mousewheel)

    def _unbind_control_mousewheel(self):
        self.control_canvas.unbind_all("<MouseWheel>")
        self.control_canvas.unbind_all("<Button-4>")
        self.control_canvas.unbind_all("<Button-5>")

    def _on_control_mousewheel(self, event):
        if not self._control_scrollbar_visible:
            return
        if event.num == 4:
            delta = -1
        elif event.num == 5:
            delta = 1
        else:
            delta = -1 if event.delta > 0 else 1
        self.control_canvas.yview_scroll(delta, "units")

    def set_widget_state(self, widget, enabled):
        try:
            widget.state(["!disabled"] if enabled else ["disabled"])
            return
        except (tk.TclError, AttributeError):
            pass
        try:
            widget.configure(state=tk.NORMAL if enabled else tk.DISABLED)
        except tk.TclError:
            pass

    def _marker_color_for_key(self, marker_key):
        parts = str(marker_key).split("_", 1)
        freq_key = parts[1] if len(parts) == 2 else ""
        if freq_key == "f_prev":
            return "#d62728"
        if freq_key == "f_ant":
            return "#1f77b4"
        return "#2ca02c"

    def _debug_resonance(self, message):
        if getattr(self, "debug_resonance_var", None) is not None and self.debug_resonance_var.get():
            print(f"[Calc RLC debug] {message}")

    def _snap_marker_frequency_to_extremum(self, x_value, freq_key):
        if x_value is None or self.freqs.size == 0:
            return x_value

        if freq_key in ("f", "f_prev"):
            mode = "max"
        elif freq_key == "f_ant":
            mode = "min"
        else:
            return x_value

        extrema = detect_local_extrema(self.freqs, np.abs(self.Z_meas), mode=mode)
        if extrema.size == 0:
            self._debug_resonance(f"snap({freq_key}): no {mode} extrema found; keeping raw value {x_value:.6g} Hz")
            return x_value

        candidate_freqs = self.freqs[extrema]
        nearest_index = int(np.argmin(np.abs(candidate_freqs - float(x_value))))
        snapped = float(candidate_freqs[nearest_index])
        self._debug_resonance(
            f"snap({freq_key}, mode={mode}): input={x_value:.6g} Hz -> nearest {mode} extremum={snapped:.6g} Hz "
            f"(candidates: {', '.join(f'{f:.6g}' for f in candidate_freqs)})"
        )
        return snapped

    def _initial_marker_frequency_for_key(self, stage_index, freq_key):
        stage_vars = self.resonance_stage_vars[stage_index]
        current_value = self._parse_optional_float(stage_vars[freq_key].get())
        if current_value is not None and current_value > 0.0:
            return float(current_value)

        if self.freqs.size == 0:
            return None

        mode = "max" if freq_key in ("f", "f_prev") else "min"
        extrema = detect_local_extrema(self.freqs, np.abs(self.Z_meas), mode=mode)
        if extrema.size == 0:
            return float(np.median(self.freqs)) if self.freqs.size else None

        candidate_freqs = self.freqs[extrema]
        nearest_index = int(np.argmin(np.abs(candidate_freqs - np.median(self.freqs))))
        return float(candidate_freqs[nearest_index])

    def _set_row_visible(self, controls, visible):
        for key in ("label", "slider_holder", "current_entry", "min_entry", "max_entry"):
            widget = controls.get(key)
            if widget is None:
                continue
            try:
                if visible:
                    widget.grid()
                else:
                    widget.grid_remove()
            except tk.TclError:
                pass

    def _format_slider_bound(self, value):
        return f"{value:.6g}"

    def _create_range_entry(self, parent, default_value, width=10):
        return tk.StringVar(value=self._format_slider_bound(default_value)), ttk.Entry(parent, width=width)

    def _apply_linear_slider_bounds(self, slider, value_var, min_var, max_var, fallback_min, fallback_max, force_linear=False):
        min_value = self._parse_optional_float(min_var.get())
        max_value = self._parse_optional_float(max_var.get())
        if min_value is None:
            min_value = fallback_min
            min_var.set(self._format_slider_bound(min_value))
        if max_value is None:
            max_value = fallback_max
            max_var.set(self._format_slider_bound(max_value))
        if min_value > max_value:
            min_value, max_value = max_value, min_value
            min_var.set(self._format_slider_bound(min_value))
            max_var.set(self._format_slider_bound(max_value))

        use_log_mapping = not force_linear and min_value > 0.0 and max_value > 0.0 and (max_value / min_value) >= 100.0
        setattr(slider, "_is_log_mapped", use_log_mapping)
        position_var = getattr(slider, "_position_var", None)
        if use_log_mapping:
            slider.configure(from_=log10_clamped(min_value, 1e-18, 1e18), to=log10_clamped(max_value, 1e-18, 1e18))
        else:
            slider.configure(from_=min_value, to=max_value)

        current_value = value_var.get()
        if current_value < min_value:
            value_var.set(min_value)
            current_value = min_value
        elif current_value > max_value:
            value_var.set(max_value)
            current_value = max_value

        if position_var is not None:
            if use_log_mapping:
                position_var.set(log10_clamped(max(min_value, min(max_value, current_value)), min_value, max_value))
            else:
                position_var.set(current_value)

    def _apply_log_slider_bounds(self, slider, actual_var, position_var, min_var, max_var, fallback_min, fallback_max):
        min_value = self._parse_optional_float(min_var.get())
        max_value = self._parse_optional_float(max_var.get())
        if min_value is None or min_value <= 0.0:
            min_value = fallback_min
            min_var.set(self._format_slider_bound(min_value))
        if max_value is None or max_value <= 0.0:
            max_value = fallback_max
            max_var.set(self._format_slider_bound(max_value))
        if min_value > max_value:
            min_value, max_value = max_value, min_value
            min_var.set(self._format_slider_bound(min_value))
            max_var.set(self._format_slider_bound(max_value))

        slider.configure(from_=log10_clamped(min_value, 1e-18, 1e18), to=log10_clamped(max_value, 1e-18, 1e18))
        current_value = actual_var.get()
        if current_value <= 0.0:
            current_value = float(np.sqrt(min_value * max_value))
        current_value = max(min_value, min(max_value, current_value))
        actual_var.set(current_value)
        position_var.set(log10_clamped(current_value, min_value, max_value))

    def _bind_range_commit(self, widget, callback):
        widget.bind("<FocusOut>", callback)
        widget.bind("<Return>", callback)

    def _create_linear_slider_row(self, parent, row, label_text, value_var, value_format, default_min, default_max, command, editable_bounds=True, force_linear=False):
        label = ttk.Label(parent, text=label_text)
        label.grid(row=row, column=0, sticky=tk.W)
        slider_holder = ttk.Frame(parent)
        slider_holder.grid(row=row, column=1, sticky="ew", padx=(5, 5))
        slider_holder.columnconfigure(1, weight=1)
        slider_position_var = tk.DoubleVar(value=value_var.get())
        dec_button = ttk.Button(slider_holder, text="<", width=2)
        dec_button.grid(row=0, column=0, sticky=tk.W)
        slider = ttk.Scale(slider_holder, from_=default_min, to=default_max, variable=slider_position_var)
        slider.grid(row=0, column=1, sticky="ew", padx=(2, 2))
        inc_button = ttk.Button(slider_holder, text=">", width=2)
        inc_button.grid(row=0, column=2, sticky=tk.E)
        setattr(slider, "_position_var", slider_position_var)
        setattr(slider, "_is_log_mapped", False)
        setattr(slider, "_force_linear", force_linear)

        current_var = tk.StringVar(value=value_format(value_var.get()))
        current_entry = ttk.Entry(parent, textvariable=current_var, width=12)
        current_entry.grid(row=row, column=2, sticky=tk.W, padx=(0, 4))

        min_var = tk.StringVar(value=self._format_slider_bound(default_min))
        min_entry = ttk.Entry(parent, textvariable=min_var, width=10)
        min_entry.grid(row=row, column=3, sticky=tk.W, padx=(0, 4))

        max_var = tk.StringVar(value=self._format_slider_bound(default_max))
        max_entry = ttk.Entry(parent, textvariable=max_var, width=10)
        max_entry.grid(row=row, column=4, sticky=tk.W, padx=(0, 6))

        if not editable_bounds:
            min_entry.configure(state="readonly")
            max_entry.configure(state="readonly")

        def on_value_var_changed(*args):
            current_value = value_var.get()
            current_var.set(value_format(current_value))
            min_value = self._parse_optional_float(min_var.get())
            max_value = self._parse_optional_float(max_var.get())
            if min_value is None or max_value is None:
                return
            if min_value > max_value:
                min_value, max_value = max_value, min_value
            if getattr(slider, "_is_log_mapped", False) and min_value > 0.0 and max_value > 0.0:
                slider_position_var.set(log10_clamped(current_value, min_value, max_value))
            else:
                slider_position_var.set(current_value)

        value_var.trace_add("write", on_value_var_changed)

        def on_slider_changed(_=None):
            min_value = self._parse_optional_float(min_var.get()) if editable_bounds else default_min
            max_value = self._parse_optional_float(max_var.get()) if editable_bounds else default_max
            if min_value is None:
                min_value = default_min
            if max_value is None:
                max_value = default_max
            if min_value > max_value:
                min_value, max_value = max_value, min_value
            slider_value = slider_position_var.get()
            if getattr(slider, "_is_log_mapped", False) and min_value > 0.0 and max_value > 0.0:
                mapped_value = 10.0 ** slider_value
            else:
                mapped_value = slider_value
            mapped_value = max(min_value, min(max_value, mapped_value))
            value_var.set(mapped_value)
            command()

        slider.configure(command=on_slider_changed)

        def step_slider(direction):
            slider_from = float(slider.cget("from"))
            slider_to = float(slider.cget("to"))
            step = (slider_to - slider_from) / 50.0
            new_position = max(slider_from, min(slider_to, slider_position_var.get() + direction * step))
            slider_position_var.set(new_position)
            on_slider_changed()

        dec_button.configure(command=lambda: step_slider(-1))
        inc_button.configure(command=lambda: step_slider(1))

        def apply_bounds(event=None):
            self._apply_linear_slider_bounds(slider, value_var, min_var, max_var, default_min, default_max)
            command()

        def apply_current_value(event=None):
            value = self._parse_optional_float(current_var.get())
            if value is None:
                current_var.set(value_format(value_var.get()))
                return
            min_value = self._parse_optional_float(min_var.get()) if editable_bounds else default_min
            max_value = self._parse_optional_float(max_var.get()) if editable_bounds else default_max
            if min_value is None:
                min_value = default_min
            if max_value is None:
                max_value = default_max
            if min_value > max_value:
                min_value, max_value = max_value, min_value
            if editable_bounds:
                if value < min_value:
                    min_value = value
                    min_var.set(self._format_slider_bound(min_value))
                if value > max_value:
                    max_value = value
                    max_var.set(self._format_slider_bound(max_value))
            else:
                value = max(min_value, min(max_value, value))
            value_var.set(value)
            current_var.set(value_format(value))
            self._apply_linear_slider_bounds(slider, value_var, min_var, max_var, default_min, default_max)
            command()

        if editable_bounds:
            self._bind_range_commit(min_entry, apply_bounds)
            self._bind_range_commit(max_entry, apply_bounds)
        self._bind_range_commit(current_entry, apply_current_value)
        self._apply_linear_slider_bounds(slider, value_var, min_var, max_var, default_min, default_max)

        return {
            "label": label,
            "slider_holder": slider_holder,
            "slider": slider,
            "dec_button": dec_button,
            "inc_button": inc_button,
            "current_var": current_var,
            "current_entry": current_entry,
            "min_var": min_var,
            "max_var": max_var,
            "min_entry": min_entry,
            "max_entry": max_entry,
        }

    def _create_log_slider_row(self, parent, row, label_text, actual_var, position_var, value_format, default_min, default_max, command, editable_bounds=True):
        label = ttk.Label(parent, text=label_text)
        label.grid(row=row, column=0, sticky=tk.W)
        slider_holder = ttk.Frame(parent)
        slider_holder.grid(row=row, column=1, sticky="ew", padx=(5, 5))
        slider_holder.columnconfigure(1, weight=1)
        dec_button = ttk.Button(slider_holder, text="<", width=2)
        dec_button.grid(row=0, column=0, sticky=tk.W)
        slider = ttk.Scale(slider_holder, variable=position_var, command=lambda val: command())
        slider.grid(row=0, column=1, sticky="ew", padx=(2, 2))
        inc_button = ttk.Button(slider_holder, text=">", width=2)
        inc_button.grid(row=0, column=2, sticky=tk.E)

        def step_slider(direction):
            slider_from = float(slider.cget("from"))
            slider_to = float(slider.cget("to"))
            step = (slider_to - slider_from) / 50.0
            new_position = max(slider_from, min(slider_to, position_var.get() + direction * step))
            position_var.set(new_position)
            command()

        dec_button.configure(command=lambda: step_slider(-1))
        inc_button.configure(command=lambda: step_slider(1))

        current_var = tk.StringVar(value=value_format(actual_var.get()))
        current_entry = ttk.Entry(parent, textvariable=current_var, width=12)
        current_entry.grid(row=row, column=2, sticky=tk.W, padx=(0, 4))

        min_var = tk.StringVar(value=self._format_slider_bound(default_min))
        min_entry = ttk.Entry(parent, textvariable=min_var, width=10)
        min_entry.grid(row=row, column=3, sticky=tk.W, padx=(0, 4))

        max_var = tk.StringVar(value=self._format_slider_bound(default_max))
        max_entry = ttk.Entry(parent, textvariable=max_var, width=10)
        max_entry.grid(row=row, column=4, sticky=tk.W, padx=(0, 6))

        if not editable_bounds:
            min_entry.configure(state="readonly")
            max_entry.configure(state="readonly")

        actual_var.trace_add("write", lambda *args, v=current_var, src=actual_var: v.set(value_format(src.get())))

        def apply_bounds(event=None):
            self._apply_log_slider_bounds(slider, actual_var, position_var, min_var, max_var, default_min, default_max)
            command()

        def apply_current_value(event=None):
            value = self._parse_optional_float(current_var.get())
            if value is None or value <= 0.0:
                current_var.set(value_format(actual_var.get()))
                return
            min_value = self._parse_optional_float(min_var.get()) if editable_bounds else default_min
            max_value = self._parse_optional_float(max_var.get()) if editable_bounds else default_max
            if min_value is None or min_value <= 0.0:
                min_value = default_min
            if max_value is None or max_value <= 0.0:
                max_value = default_max
            if min_value > max_value:
                min_value, max_value = max_value, min_value
            if editable_bounds:
                if value < min_value:
                    min_value = value
                    min_var.set(self._format_slider_bound(min_value))
                if value > max_value:
                    max_value = value
                    max_var.set(self._format_slider_bound(max_value))
            else:
                value = max(min_value, min(max_value, value))
            actual_var.set(value)
            position_var.set(log10_clamped(value, min_value, max_value))
            current_var.set(value_format(value))
            self._apply_log_slider_bounds(slider, actual_var, position_var, min_var, max_var, default_min, default_max)
            command()

        if editable_bounds:
            self._bind_range_commit(min_entry, apply_bounds)
            self._bind_range_commit(max_entry, apply_bounds)
        self._bind_range_commit(current_entry, apply_current_value)

        return {
            "label": label,
            "slider_holder": slider_holder,
            "slider": slider,
            "dec_button": dec_button,
            "inc_button": inc_button,
            "current_var": current_var,
            "current_entry": current_entry,
            "min_var": min_var,
            "max_var": max_var,
            "min_entry": min_entry,
            "max_entry": max_entry,
        }

    def _parse_optional_float(self, value):
        text = str(value).strip()
        if not text:
            return None
        engineering_value = self._parse_engineering_value(text)
        if engineering_value is not None:
            return engineering_value
        try:
            return float(text)
        except ValueError:
            return None

    def _parse_engineering_value(self, text):
        stripped = text.strip()
        if not stripped:
            return None

        import re
        match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-z]+)?", stripped)
        if not match:
            return None

        number = float(match.group(1))
        suffix = match.group(2)
        if not suffix:
            return number

        if suffix == "P":
            return number * 1e15

        suffix_lower = suffix.lower()
        suffix_map = {
            "peta": 1e15,
            "t": 1e12,
            "g": 1e9,
            "meg": 1e6,
            "k": 1e3,
            "m": 1e-3,
            "u": 1e-6,
            "n": 1e-9,
            "p": 1e-12,
            "f": 1e-15,
        }
        if suffix_lower not in suffix_map:
            return None
        return number * suffix_map[suffix_lower]

    def _get_requested_frequency_limits(self):
        freq_min = self._parse_optional_float(self.freq_min_var.get())
        freq_max = self._parse_optional_float(self.freq_max_var.get())
        if freq_min is not None and freq_max is not None and freq_min > freq_max:
            freq_min, freq_max = freq_max, freq_min
        return freq_min, freq_max

    def _find_nearest_frequency_index(self, freqs, frequency_hz):
        if freqs.size == 0 or frequency_hz is None or frequency_hz <= 0.0:
            return None
        return int(np.argmin(np.abs(freqs - frequency_hz)))

    def _load_model_measurement(self, model_type):
        state = self.model_states[model_type]
        file_path = state.get("file_path", "")
        if model_type == "CM":
            self.cm_s1p_path_var.set(file_path)
        else:
            self.dm_s1p_path_var.set(file_path)
        freq_min, freq_max = self._get_requested_frequency_limits()
        try:
            freqs, Z_meas = parse_s1p(file_path, freq_min=freq_min, freq_max=freq_max)
        except Exception:
            freqs, Z_meas = np.array([]), np.array([])
        state["freqs"] = freqs
        state["Z_meas"] = Z_meas
        state["has_data"] = bool(freqs.size and Z_meas.size)
        if state["has_data"]:
            base_r0, base_l0 = estimate_base_rl(freqs, Z_meas)
            base_c0 = estimate_capacitance(freqs, Z_meas)
        else:
            base_r0, base_l0, base_c0 = DEFAULT_NO_DATA_R0, DEFAULT_NO_DATA_L0, DEFAULT_NO_DATA_C0
        state["base_r0"] = base_r0
        state["base_l0"] = base_l0
        state["base_c0"] = base_c0
        return state

    def _browse_s1p_file(self, model_type):
        variable = self.cm_s1p_path_var if model_type == "CM" else self.dm_s1p_path_var
        initial_path = Path(variable.get().strip()) if variable.get().strip() else None
        initial_dir = ""
        if initial_path is not None:
            if initial_path.exists() and initial_path.is_file():
                initial_dir = str(initial_path.parent)
            elif initial_path.parent.exists():
                initial_dir = str(initial_path.parent)

        selected_path = filedialog.askopenfilename(
            title=f"Select {model_type} S1P file",
            initialdir=initial_dir,
            filetypes=(("Touchstone S1P", "*.s1p"), ("All files", "*.*")),
        )
        if not selected_path:
            return
        variable.set(selected_path)
        self.on_s1p_path_changed(model_type)

    def on_s1p_path_changed(self, model_type):
        variable = self.cm_s1p_path_var if model_type == "CM" else self.dm_s1p_path_var
        selected_path = variable.get().strip()
        if not selected_path:
            self.status_var.set(f"{model_type} S1P path is empty.")
            return

        candidate = Path(selected_path).expanduser()
        if not candidate.exists() or not candidate.is_file():
            self.status_var.set(f"{model_type} S1P file not found: {candidate}")
            return

        self.capture_current_model_state()
        resolved_path = str(candidate.resolve())
        self.model_states[model_type]["file_path"] = resolved_path

        if not self.model_name_var.get().strip():
            self.model_name_var.set(candidate.resolve().parent.name)

        self._load_model_measurement(model_type)
        if model_type == self.current_model_type:
            self.apply_model_state(model_type)
            self.schedule_plot_update(0)
        self.status_var.set(f"Loaded {model_type} S1P file: {resolved_path}")

    def capture_current_model_state(self):
        state = self.model_states[self.current_model_type]
        state["r0"] = self.r0_var.get()
        state["l0"] = self.l0_var.get()
        state["c0"] = self.c0_var.get()
        state["c0_min"] = self._parse_optional_float(self.stage0_controls["c0"]["min_var"].get())
        state["c0_max"] = self._parse_optional_float(self.stage0_controls["c0"]["max_var"].get())
        state["rs"] = self.rs_var.get()
        state["k_vals"] = [var.get() for var in self.k_vars]
        state["l_vals"] = [var.get() for var in self.l_vars]
        state["rl_stage_count"] = self.get_selected_rl_stage_count()
        state["multi_res_stage_count"] = self.get_selected_multi_res_stage_count()
        state["active_stage"] = self.active_stage
        state["final_R"] = list(self.final_R)
        state["final_L"] = list(self.final_L)
        for index, stage_vars in enumerate(self.resonance_stage_vars):
            state["resonance_freqs_prev"][index] = self._parse_optional_float(stage_vars["f_prev"].get())
            state["resonance_freqs"][index] = self._parse_optional_float(stage_vars["f"].get())
            state["resonance_freqs_ant"][index] = self._parse_optional_float(stage_vars["f_ant"].get())
        if state["resonance_freqs"][0] is not None:
            state["resonance_freqs_prev"][1] = state["resonance_freqs"][0]
        self.sync_state_from_resonance_vars(self.current_model_type)

    def apply_model_state(self, model_type):
        state = self.model_states[model_type]
        self.current_model_type = model_type
        self.model_type_var.set(model_type)

        self.freqs = state["freqs"]
        self.Z_meas = state["Z_meas"]
        self.omega = 2 * np.pi * self.freqs

        self.R0 = state["base_r0"]
        self.L0 = state["base_l0"]
        self.C0 = state["base_c0"]
        self.Rs = state["rs"]

        self.r0_var.set(state["r0"])
        self.l0_var.set(state["l0"])
        self.c0_var.set(state["c0"])
        self.rs_var.set(state["rs"])
        self.final_rs = state["rs"]

        self.rl_stage_count_var.set(str(state["rl_stage_count"]))
        self.multi_res_stage_count_var.set(str(state["multi_res_stage_count"]))
        self.rl_stage_count = state["rl_stage_count"]
        self.multi_res_stage_count = state["multi_res_stage_count"]
        self.total_stage_count = 1 + self.rl_stage_count + self.multi_res_stage_count
        self.active_stage = min(state["active_stage"], self.total_stage_count - 1)

        for index, var in enumerate(self.k_vars):
            var.set(state["k_vals"][index])
        for index, var in enumerate(self.l_vars):
            var.set(state["l_vals"][index])

        self.final_R = list(state["final_R"])
        self.final_L = list(state["final_L"])

        # The C0 min/max entry boxes are shared widgets, so they still hold the
        # other model's bounds at this point; restore this model's own bounds
        # (or clear them to force a fresh auto-computed fallback the first time)
        # instead of leaving the previous model's bounds in place.
        c0_min_text = self._format_slider_bound(state["c0_min"]) if state.get("c0_min") is not None else ""
        c0_max_text = self._format_slider_bound(state["c0_max"]) if state.get("c0_max") is not None else ""
        self.stage0_controls["c0"]["min_var"].set(c0_min_text)
        self.stage0_controls["c0"]["max_var"].set(c0_max_text)
        for stage_info in self.stage_groups:
            stage_info["c0_controls"]["min_var"].set(c0_min_text)
            stage_info["c0_controls"]["max_var"].set(c0_max_text)

        self._update_slider_ranges()
        self.refresh_stage_visibility()
        self.refresh_stage_states()
        self._set_row_visible(self.stage0_controls["rs"], model_type == "DM" or self.coil_type_var.get() == "Single")
        self.refresh_resonance_estimates(model_type)
        self.sync_resonance_vars_from_state(model_type)

    def _update_slider_ranges(self):
        self._apply_linear_slider_bounds(
            self.rs_slider,
            self.rs_var,
            self.stage0_controls["rs"]["min_var"],
            self.stage0_controls["rs"]["max_var"],
            0.0,
            max(1.0, 1e-3 * 1000.0),
        )
        self._apply_linear_slider_bounds(
            self.r0_slider,
            self.r0_var,
            self.stage0_controls["r0"]["min_var"],
            self.stage0_controls["r0"]["max_var"],
            max(PARAM_MIN, abs(self.R0) * 0.01 if abs(self.R0) > 0 else 1e-6),
            max(max(PARAM_MIN, abs(self.R0) * 0.01 if abs(self.R0) > 0 else 1e-6) * 10.0, abs(self.R0) * 10.0 if abs(self.R0) > 0 else 1.0),
        )
        self._apply_linear_slider_bounds(
            self.l0_slider,
            self.l0_var,
            self.stage0_controls["l0"]["min_var"],
            self.stage0_controls["l0"]["max_var"],
            max(PARAM_MIN, abs(self.L0) * 0.01 if abs(self.L0) > 0 else 1e-9),
            max(max(PARAM_MIN, abs(self.L0) * 0.01 if abs(self.L0) > 0 else 1e-9) * 10.0, abs(self.L0) * 10.0 if abs(self.L0) > 0 else 1.0),
        )
        self._apply_linear_slider_bounds(
            self.c0_slider,
            self.c0_var,
            self.stage0_controls["c0"]["min_var"],
            self.stage0_controls["c0"]["max_var"],
            max(1e-15, abs(self.C0) * 0.01 if abs(self.C0) > 0 else 1e-15),
            max(max(1e-15, abs(self.C0) * 0.01 if abs(self.C0) > 0 else 1e-15) * 10.0, abs(self.C0) * 10.0 if abs(self.C0) > 0 else 1e-9),
        )

        for stage_info in self.stage_groups:
            self._apply_linear_slider_bounds(
                stage_info["k_slider"],
                self.k_vars[stage_info["stage_number"] - 1],
                stage_info["k_controls"]["min_var"],
                stage_info["k_controls"]["max_var"],
                PARAM_MIN,
                PARAM_MAX,
                force_linear=True,
            )
            self._apply_linear_slider_bounds(
                stage_info["l_slider"],
                self.l_vars[stage_info["stage_number"] - 1],
                stage_info["l_controls"]["min_var"],
                stage_info["l_controls"]["max_var"],
                PARAM_MIN,
                PARAM_MAX,
                force_linear=True,
            )
            self._apply_linear_slider_bounds(
                stage_info["c0_slider"],
                self.c0_var,
                stage_info["c0_controls"]["min_var"],
                stage_info["c0_controls"]["max_var"],
                max(1e-15, abs(self.C0) * 0.01 if abs(self.C0) > 0 else 1e-15),
                max(max(1e-15, abs(self.C0) * 0.01 if abs(self.C0) > 0 else 1e-15) * 10.0, abs(self.C0) * 10.0 if abs(self.C0) > 0 else 1e-9),
            )

        for index, stage_info in enumerate(self.resonance_stage_groups):
            stage_vars = self.resonance_stage_vars[index]
            self._apply_log_slider_bounds(
                stage_info["r_slider"],
                stage_vars["r"],
                stage_vars["r_pos"],
                stage_info["r_controls"]["min_var"],
                stage_info["r_controls"]["max_var"],
                1.0,
                1e9,
            )
            self._apply_log_slider_bounds(
                stage_info["l_slider"],
                stage_vars["l"],
                stage_vars["l_pos"],
                stage_info["l_controls"]["min_var"],
                stage_info["l_controls"]["max_var"],
                1e-15,
                1e-3,
            )
            self._apply_log_slider_bounds(
                stage_info["c_slider"],
                stage_vars["c"],
                stage_vars["c_pos"],
                stage_info["c_controls"]["min_var"],
                stage_info["c_controls"]["max_var"],
                1e-15,
                1e-3,
            )

    def refresh_resonance_estimates(self, model_type, force=False):
        state = self.model_states[model_type]
        for slot in range(RESONANCE_STAGE_COUNT):
            if slot >= state["multi_res_stage_count"]:
                state["resonance_stages"][slot] = None
                state["resonance_seeded"][slot] = False
        if state["resonance_freqs"][0] is not None:
            state["resonance_freqs_prev"][1] = state["resonance_freqs"][0]
        return state["resonance_stages"]

    def _get_z_magnitude_at_frequency(self, freqs, z_values, frequency_hz):
        index = self._find_nearest_frequency_index(freqs, frequency_hz)
        if index is None:
            return None
        magnitude = float(np.abs(z_values[index]))
        if not np.isfinite(magnitude) or magnitude <= 0.0:
            return None
        return magnitude

    def _get_reference_stage0_lc(self):
        if self.current_model_type == "DM" and self.model_states["CM"]["has_data"]:
            cm_state = self.model_states["CM"]
            return float(cm_state["l0"]), float(cm_state["c0"])
        return float(self.l0_var.get()), float(self.c0_var.get())

    def _compute_resonance_branch(self, base_l, base_c, series_frequency, anti_frequency, target_frequency, state):
        self._debug_resonance(
            "_compute_resonance_branch inputs: "
            f"base_l={base_l!r}, base_c={base_c!r}, series_frequency(f_prev)={series_frequency!r}, "
            f"anti_frequency(f_ant)={anti_frequency!r}, target_frequency(f)={target_frequency!r}, "
            f"model_type={self.current_model_type}, coil_type={get_gui_calculation_coil_type()}"
        )
        base_l = abs(float(base_l))
        base_c = abs(float(base_c))
        if base_l <= 0.0 or base_c <= 0.0:
            self._debug_resonance(f"abort: base_l={base_l:.6g}, base_c={base_c:.6g} must both be > 0")
            return None
        if series_frequency is None or anti_frequency is None or target_frequency is None:
            self._debug_resonance("abort: one of f_prev/f_ant/f is None (marker not set)")
            return None
        if series_frequency <= 0.0 or anti_frequency <= 0.0 or target_frequency <= 0.0:
            self._debug_resonance("abort: one of f_prev/f_ant/f is <= 0")
            return None

        denom_l = (anti_frequency ** 2 / series_frequency ** 2) - 1.0
        denom_c = (target_frequency ** 2 / anti_frequency ** 2) - 1.0
        self._debug_resonance(
            "formula L = base_l * (1 - (f_ant^2 / f^2)) / ((f_ant^2 / f_prev^2) - 1): "
            f"denom_l=(f_ant^2/f_prev^2 - 1)=({anti_frequency:.6g}^2/{series_frequency:.6g}^2 - 1)={denom_l:.6g}"
        )
        self._debug_resonance(
            "formula C = base_c * (1 - (f_prev^2 / f_ant^2)) / ((f^2 / f_ant^2) - 1): "
            f"denom_c=(f^2/f_ant^2 - 1)=({target_frequency:.6g}^2/{anti_frequency:.6g}^2 - 1)={denom_c:.6g}"
        )
        if abs(denom_l) < 1e-30 or abs(denom_c) < 1e-30:
            self._debug_resonance(f"abort: denom_l={denom_l:.6g} or denom_c={denom_c:.6g} too close to zero (f_prev/f_ant/f nearly equal)")
            return None

        inductance = base_l * (1.0 - (anti_frequency ** 2 / target_frequency ** 2)) / denom_l
        capacitance = base_c * (1.0 - (series_frequency ** 2 / anti_frequency ** 2)) / denom_c
        self._debug_resonance(f"raw inductance={inductance:.6e} H, raw capacitance={capacitance:.6e} F (before abs())")
        resistance_magnitude = self._get_z_magnitude_at_frequency(state["freqs"], state["Z_meas"], target_frequency)
        if resistance_magnitude is None:
            self._debug_resonance(f"abort: no |Z| measurement found near target_frequency={target_frequency:.6g} Hz")
            return None

        resistance_factor = get_resonance_resistance_factor(get_gui_calculation_coil_type(), self.current_model_type)
        resistance = resistance_factor * resistance_magnitude
        self._debug_resonance(
            f"formula R = resistance_factor * |Z(f)|: resistance_factor={resistance_factor:.6g}, "
            f"|Z({target_frequency:.6g} Hz)|={resistance_magnitude:.6g} Ω -> R={resistance:.6g} Ω"
        )
        resistance = abs(float(resistance))
        inductance = abs(float(inductance))
        capacitance = abs(float(capacitance))
        if not np.isfinite(resistance) or not np.isfinite(inductance) or not np.isfinite(capacitance):
            self._debug_resonance(f"abort: non-finite result R={resistance}, L={inductance}, C={capacitance}")
            return None
        if resistance <= 0.0 or inductance <= 0.0 or capacitance <= 0.0:
            self._debug_resonance(f"abort: non-positive result R={resistance:.6g}, L={inductance:.6g}, C={capacitance:.6g}")
            return None

        self._debug_resonance(f"result: R={resistance:.6g} Ω, L={inductance:.6e} H, C={capacitance:.6e} F")
        return {
            "frequency": target_frequency,
            "antifrequency": anti_frequency,
            "R": resistance,
            "L": inductance,
            "C": capacitance,
        }

    def _compute_stage_second_resonance(self, state):
        f_r1 = state["resonance_freqs_prev"][0]
        f_a1 = state["resonance_freqs_ant"][0]
        f_r2 = state["resonance_freqs"][0]
        l0, c0 = self._get_reference_stage0_lc()
        self._debug_resonance(
            f"_compute_stage_second_resonance: model={self.current_model_type}, "
            f"f_prev(f_r1)={f_r1!r}, f_ant(f_a1)={f_a1!r}, f(f_r2)={f_r2!r}, base L0={l0!r}, base C0={c0!r}"
        )
        return self._compute_resonance_branch(l0, c0, f_r1, f_a1, f_r2, state)

    def _compute_stage_third_resonance(self, state):
        stage2 = state["resonance_stages"][0]
        if stage2 is None:
            self._debug_resonance("_compute_stage_third_resonance: stage2 not seeded yet, computing it first")
            stage2 = self._compute_stage_second_resonance(state)
        if stage2 is None:
            self._debug_resonance("_compute_stage_third_resonance: abort, stage2 (second resonance) is None")
            return None

        f_r2 = state["resonance_freqs_prev"][1]
        f_a2 = state["resonance_freqs_ant"][1]
        f_r3 = state["resonance_freqs"][1]
        l2 = float(stage2["L"])
        c2 = float(stage2["C"])
        self._debug_resonance(
            f"_compute_stage_third_resonance: f_prev(f_r2)={f_r2!r}, f_ant(f_a2)={f_a2!r}, f(f_r3)={f_r3!r}, "
            f"using stage2 L={l2!r}, stage2 C={c2!r} as base L/C"
        )
        return self._compute_resonance_branch(l2, c2, f_r2, f_a2, f_r3, state)

    def _snap_stage_markers(self, stage_index):
        stage_vars = self.resonance_stage_vars[stage_index]
        for freq_key in ("f_prev", "f_ant", "f"):
            value = self._parse_optional_float(stage_vars[freq_key].get())
            if value is None or value <= 0.0:
                self._debug_resonance(f"{freq_key}: entry value '{stage_vars[freq_key].get()}' is empty/invalid, skipping snap")
                continue
            snapped_value = self._snap_marker_frequency_to_extremum(value, freq_key)
            stage_vars[freq_key].set(f"{snapped_value:.6g}")
            marker_key = f"{stage_index}_{freq_key}"
            self.resonance_marker_lines[marker_key] = snapped_value

    def on_compute_resonance_stage(self, stage_index):
        state = self.model_states[self.current_model_type]
        if not state["has_data"]:
            self.status_var.set("No measurement data loaded for resonance calculation.")
            return

        self._debug_resonance(f"===== on_compute_resonance_stage(stage_index={stage_index}) for model={self.current_model_type} =====")
        self._snap_stage_markers(stage_index)

        self.capture_current_model_state()
        state = self.model_states[self.current_model_type]

        if stage_index == 0:
            branch = self._compute_stage_second_resonance(state)
            stage_name = "second"
        else:
            branch = self._compute_stage_third_resonance(state)
            stage_name = "third"
        self._debug_resonance(f"on_compute_resonance_stage result for {stage_name} resonance: {branch}")

        if branch is None:
            self.status_var.set(f"Could not compute {stage_name} resonance. Check entered frequencies.")
            state["resonance_stages"][stage_index] = None
            state["resonance_seeded"][stage_index] = False
        else:
            state["resonance_stages"][stage_index] = branch
            state["resonance_seeded"][stage_index] = True
            self.status_var.set(f"Computed {stage_name} resonance from selected marker frequencies.")

        self.sync_resonance_vars_from_state(self.current_model_type)
        self.refresh_stage_states()
        self.schedule_plot_update(0)

    def _auto_apply_default_resonance_if_needed(self, stage_index):
        """The f_ser/f_anti marker workflow is disabled; seed the resonance
        branch with the default R/L/C values automatically instead."""
        state = self.model_states[self.current_model_type]
        if state["resonance_stages"][stage_index] is not None:
            return
        self.on_use_default_resonance_values(stage_index)

    def on_use_default_resonance_values(self, stage_index):
        state = self.model_states[self.current_model_type]
        if stage_index < 0 or stage_index >= RESONANCE_STAGE_COUNT:
            return

        stage_vars = self.resonance_stage_vars[stage_index]
        stage_vars["r"].set(DEFAULT_RESONANCE_R)
        stage_vars["l"].set(DEFAULT_RESONANCE_L)
        stage_vars["c"].set(DEFAULT_RESONANCE_C)

        stage_value = state["resonance_stages"][stage_index]
        if stage_value is None:
            stage_value = {
                "frequency": state["resonance_freqs"][stage_index],
                "antifrequency": state["resonance_freqs_ant"][stage_index],
                "R": DEFAULT_RESONANCE_R,
                "L": DEFAULT_RESONANCE_L,
                "C": DEFAULT_RESONANCE_C,
            }
            state["resonance_stages"][stage_index] = stage_value
        else:
            stage_value["R"] = DEFAULT_RESONANCE_R
            stage_value["L"] = DEFAULT_RESONANCE_L
            stage_value["C"] = DEFAULT_RESONANCE_C

        state["resonance_seeded"][stage_index] = True

        self._update_resonance_slider_positions(stage_index)
        self.sync_resonance_vars_from_state(self.current_model_type)
        self.refresh_stage_states()
        self.status_var.set(f"Default values applied for resonance stage {stage_index + 2} (R=4k, L=60nH, C=10pF).")
        self.schedule_plot_update(0)

    def sync_resonance_vars_from_state(self, model_type):
        state = self.model_states[model_type]
        for index in range(RESONANCE_STAGE_COUNT):
            stage_value = state["resonance_stages"][index]
            vars_for_stage = self.resonance_stage_vars[index]
            prev_freq_value = state["resonance_freqs_prev"][index]
            freq_value = state["resonance_freqs"][index]
            ant_freq_value = state["resonance_freqs_ant"][index]
            vars_for_stage["f_prev"].set("" if prev_freq_value is None else f"{prev_freq_value:.6g}")
            vars_for_stage["f"].set("" if freq_value is None else f"{freq_value:.6g}")
            vars_for_stage["f_ant"].set("" if ant_freq_value is None else f"{ant_freq_value:.6g}")
            if stage_value is None:
                vars_for_stage["r_label"].set(f"R({index + 2}nd): -")
                vars_for_stage["l_label"].set(f"L({index + 2}nd): -")
                vars_for_stage["c_label"].set(f"C({index + 2}nd): -")
            else:
                vars_for_stage["r"].set(stage_value["R"])
                vars_for_stage["l"].set(stage_value["L"])
                vars_for_stage["c"].set(stage_value["C"])
                vars_for_stage["r_label"].set(f"R({index + 2}nd): {stage_value['R']:.6g} Ω")
                vars_for_stage["l_label"].set(f"L({index + 2}nd): {stage_value['L']:.6e} H")
                vars_for_stage["c_label"].set(f"C({index + 2}nd): {stage_value['C']:.6e} F")
            self._update_resonance_slider_positions(index)

    def sync_state_from_resonance_vars(self, model_type):
        state = self.model_states[model_type]
        current_values = []
        for index in range(RESONANCE_STAGE_COUNT):
            if not state["resonance_seeded"][index]:
                current_values.append(None)
                continue

            vars_for_stage = self.resonance_stage_vars[index]
            current_values.append({
                "prevfrequency": state["resonance_freqs_prev"][index],
                "frequency": state["resonance_freqs"][index],
                "antifrequency": state["resonance_freqs_ant"][index],
                "R": vars_for_stage["r"].get(),
                "L": vars_for_stage["l"].get(),
                "C": vars_for_stage["c"].get(),
            })
        state["resonance_stages"] = current_values

    def on_resonance_marker(self, stage_index, freq_key):
        stage_vars = self.resonance_stage_vars[stage_index]
        freq_value = self._parse_optional_float(stage_vars[freq_key].get())
        if freq_value is None or freq_value <= 0.0:
            if self.freqs.size:
                freq_value = float(np.median(self.freqs))
            else:
                return
            stage_vars[freq_key].set(f"{freq_value:.6g}")

        marker_key = f"{stage_index}_{freq_key}"
        self.resonance_marker_lines[marker_key] = freq_value
        self.active_marker_target = (stage_index, freq_key)
        self.on_resonance_frequency_changed(stage_index, freq_key)
        self.schedule_plot_update(0)

    def on_resonance_frequency_changed(self, stage_index, freq_key):
        state = self.model_states[self.current_model_type]
        stage_vars = self.resonance_stage_vars[stage_index]
        target_var = stage_vars[freq_key]
        frequency_hz = self._parse_optional_float(target_var.get())

        if freq_key == "f":
            state["resonance_freqs"][stage_index] = frequency_hz
        elif freq_key == "f_ant":
            state["resonance_freqs_ant"][stage_index] = frequency_hz
        else:
            state["resonance_freqs_prev"][stage_index] = frequency_hz

        if stage_index == 0 and freq_key == "f":
            state["resonance_freqs_prev"][1] = frequency_hz
            self.resonance_stage_vars[1]["f_prev"].set("" if frequency_hz is None else f"{frequency_hz:.6g}")

        self.refresh_resonance_estimates(self.current_model_type)
        self.refresh_stage_states()
        self.schedule_plot_update()

    def _update_resonance_slider_positions(self, stage_index):
        stage_vars = self.resonance_stage_vars[stage_index]
        r_min, r_max = safe_positive_range(stage_vars["r"].get(), 1.0, 1e9)
        l_min, l_max = safe_positive_range(stage_vars["l"].get(), 1e-15, 1e-3)
        c_min, c_max = safe_positive_range(stage_vars["c"].get(), 1e-15, 1e-3)

        if stage_vars["r"].get() > 0.0:
            stage_vars["r_pos"].set(log10_clamped(stage_vars["r"].get(), r_min, r_max))
        else:
            stage_vars["r_pos"].set(log10_clamped(np.sqrt(r_min * r_max), r_min, r_max))

        if stage_vars["l"].get() > 0.0:
            stage_vars["l_pos"].set(log10_clamped(stage_vars["l"].get(), l_min, l_max))
        else:
            stage_vars["l_pos"].set(log10_clamped(np.sqrt(l_min * l_max), l_min, l_max))

        if stage_vars["c"].get() > 0.0:
            stage_vars["c_pos"].set(log10_clamped(stage_vars["c"].get(), c_min, c_max))
        else:
            stage_vars["c_pos"].set(log10_clamped(np.sqrt(c_min * c_max), c_min, c_max))

    def on_resonance_slider_changed(self, stage_index):
        stage_vars = self.resonance_stage_vars[stage_index]
        r_min, r_max = safe_positive_range(stage_vars["r"].get(), 1.0, 1e9)
        l_min, l_max = safe_positive_range(stage_vars["l"].get(), 1e-15, 1e-3)
        c_min, c_max = safe_positive_range(stage_vars["c"].get(), 1e-15, 1e-3)

        stage_vars["r"].set(10.0 ** stage_vars["r_pos"].get())
        stage_vars["l"].set(10.0 ** stage_vars["l_pos"].get())
        stage_vars["c"].set(10.0 ** stage_vars["c_pos"].get())

        stage_vars["r"].set(max(r_min, min(r_max, stage_vars["r"].get())))
        stage_vars["l"].set(max(l_min, min(l_max, stage_vars["l"].get())))
        stage_vars["c"].set(max(c_min, min(c_max, stage_vars["c"].get())))

        stage_vars["r_label"].set(f"R({stage_index + 2}nd): {stage_vars['r'].get():.6g} Ω")
        stage_vars["l_label"].set(f"L({stage_index + 2}nd): {stage_vars['l'].get():.6e} H")
        stage_vars["c_label"].set(f"C({stage_index + 2}nd): {stage_vars['c'].get():.6e} F")
        self.schedule_plot_update()

    def on_plot_click(self, event):
        if self.active_marker_target is None:
            return
        if event.inaxes not in (self.ax1, self.ax2):
            return
        if event.xdata is None or event.xdata <= 0.0:
            return

        stage_index, freq_key = self.active_marker_target
        marker_key = f"{stage_index}_{freq_key}"
        self.resonance_marker_lines[marker_key] = float(event.xdata)
        self.resonance_stage_vars[stage_index][freq_key].set(f"{float(event.xdata):.6g}")
        self.on_resonance_frequency_changed(stage_index, freq_key)
        self.schedule_plot_update(0)

    def on_model_type_changed(self, event=None):
        self.capture_current_model_state()
        new_model_type = self.model_type_var.get()
        self._apply_stage_count_validation()
        self._load_model_measurement(new_model_type)
        self.apply_model_state(new_model_type)
        self.schedule_plot_update(0)

    def _apply_coil_type_visibility(self):
        is_single = self.coil_type_var.get() == "Single"
        self.cm_s1p_label.configure(text="Inductor S1P File:" if is_single else "CM S1P File:")
        for widget in (self.dm_s1p_label, self.dm_s1p_entry, self.dm_s1p_button):
            if is_single:
                widget.grid_remove()
            else:
                widget.grid()
        for widget in (self.model_type_label, self.model_type_combo):
            if is_single:
                widget.grid_remove()
            else:
                widget.grid()
        self._set_row_visible(self.stage0_controls["rs"], is_single or self.model_type_var.get() == "DM")

    def on_coil_type_changed(self, event=None):
        self.capture_current_model_state()
        if self.coil_type_var.get() == "Single" and self.current_model_type != "CM":
            self.model_states["CM"]["active_stage"] = 0
            self.apply_model_state("CM")
        if self.coil_type_var.get() == "Single" and not self._single_rs_initialized:
            self.rs_var.set(1e-6)
            self.model_states["CM"]["rs"] = 1e-6
            self._single_rs_initialized = True
        self._apply_coil_type_visibility()
        self.refresh_resonance_estimates(self.current_model_type)
        self.sync_resonance_vars_from_state(self.current_model_type)
        self._update_slider_ranges()
        self.schedule_plot_update(0)

    def on_source_settings_changed(self, event=None):
        self.capture_current_model_state()
        self._load_model_measurement(self.current_model_type)
        self.apply_model_state(self.current_model_type)
        self.schedule_plot_update(0)

    def _ensure_resonance_stage(self, order):
        state = self.model_states[self.current_model_type]
        slot = order - 2
        if slot < 0 or slot >= RESONANCE_STAGE_COUNT:
            return None

        if state["resonance_stages"][slot] is not None:
            return state["resonance_stages"][slot]

        if not state["has_data"]:
            return None

        freqs = state["freqs"]
        magnitudes = np.abs(state["Z_meas"])
        resonance_points, _ = detect_resonance_points(freqs, magnitudes)
        if not resonance_points:
            return None

        resonance_index = resonance_points[min(slot, len(resonance_points) - 1)]
        branch = estimate_rlc_branch(
            freqs,
            magnitudes,
            resonance_index,
            get_gui_calculation_coil_type(),
            self.current_model_type,
        )
        state["resonance_stages"][slot] = branch
        state["resonance_seeded"][slot] = branch is not None
        return branch

    def _compute_rl_stage_lists_from_state(self, state):
        freqs = state.get("freqs", np.array([]))
        if freqs.size == 0:
            freqs = np.array([1.0], dtype=float)

        selected_rl_stage_count = int(max(0, min(MAX_STAGE_COUNT, state.get("rl_stage_count", 0))))
        active_stage = int(max(0, state.get("active_stage", 0)))
        rl_stage_count = min(selected_rl_stage_count, active_stage)
        r0 = float(state.get("r0", 0.0))
        l0 = float(state.get("l0", 0.0))
        c0 = float(state.get("c0", 0.0))
        rs = float(state.get("rs", 0.0))
        k_vals_full = state.get("k_vals", [PARAM_MIN for _ in range(MAX_STAGE_COUNT)])
        l_vals_full = state.get("l_vals", [PARAM_MIN for _ in range(MAX_STAGE_COUNT)])
        k_vals = [float(value) for value in k_vals_full[:rl_stage_count]]
        l_vals = [float(value) for value in l_vals_full[:rl_stage_count]]

        _, r_stages, l_stages = compute_circuit_stages(
            freqs,
            r0,
            l0,
            c0,
            rs,
            k_vals,
            l_vals,
            rl_stage_count,
        )
        return r_stages, l_stages, rl_stage_count

    def _effective_rl_stage_count_from_state(self, state):
        selected_rl_stage_count = int(max(0, min(MAX_STAGE_COUNT, state.get("rl_stage_count", 0))))
        active_stage = int(max(0, state.get("active_stage", 0)))
        return min(selected_rl_stage_count, active_stage)

    def _assign_parameter_branch(self, parameter_values, prefix, branch):
        if branch is None:
            return
        parameter_values[f"R_{prefix}"] = float(branch.get("R", DISABLED_R_VALUE))
        parameter_values[f"L_{prefix}"] = float(branch.get("L", DISABLED_L_VALUE))
        parameter_values[f"C_{prefix}"] = float(branch.get("C", DISABLED_C_VALUE))

    def _build_ltspice_parameter_values(self):
        parameter_values = {
            "C_CM_1": 0.0,
            "R1": DISABLED_R_VALUE,
            "R2": DISABLED_R_VALUE,
            "R3": DISABLED_R_VALUE,
            "Rdiff3": DISABLED_R_VALUE,
            "L1": DISABLED_L_VALUE,
            "L2": DISABLED_L_VALUE,
            "L3": DISABLED_L_VALUE,
            "Ldiff3": DISABLED_L_VALUE,
            "R_CM_2": DISABLED_R_VALUE,
            "L_CM_2": DISABLED_L_VALUE,
            "C_CM_2": DISABLED_C_VALUE,
            "R_CM_3": DISABLED_R_VALUE,
            "L_CM_3": DISABLED_L_VALUE,
            "C_CM_3": DISABLED_C_VALUE,
            "R_0": 0.0,
            "R_DM_1": DISABLED_R_VALUE,
            "R_DM_2": DISABLED_R_VALUE,
            "R_DM_3": DISABLED_R_VALUE,
            "L_DM_1": DISABLED_L_VALUE,
            "L_DM_2": DISABLED_L_VALUE,
            "L_DM_3": DISABLED_L_VALUE,
            "C_DM_1": DISABLED_C_VALUE,
            "C_DM_2": DISABLED_C_VALUE,
            "C_DM_3": DISABLED_C_VALUE,
        }

        cm_state = self.model_states["CM"]
        dm_state = self.model_states["DM"]

        cm_r_stages, cm_l_stages, cm_rl_count = self._compute_rl_stage_lists_from_state(cm_state)
        parameter_values["C_CM_1"] = float(cm_state.get("c0", 0.0))

        cm_r_names = ["R1", "R2", "R3", "Rdiff3"]
        cm_l_names = ["L1", "L2", "L3", "Ldiff3"]
        used_cm_rl_branches = min(len(cm_r_stages), cm_rl_count + 1)
        for index in range(used_cm_rl_branches):
            parameter_values[cm_r_names[index]] = float(cm_r_stages[index])
            parameter_values[cm_l_names[index]] = float(cm_l_stages[index])

        cm_multi_res_count = int(max(0, min(RESONANCE_STAGE_COUNT, cm_state.get("multi_res_stage_count", 0))))
        cm_active_stage = int(max(0, cm_state.get("active_stage", 0)))
        cm_res2 = cm_state["resonance_stages"][0] if (cm_multi_res_count >= 1 and cm_active_stage >= cm_rl_count + 1) else None
        cm_res3 = cm_state["resonance_stages"][1] if (cm_multi_res_count >= 2 and cm_active_stage >= cm_rl_count + 2) else None
        self._assign_parameter_branch(parameter_values, "CM_2", cm_res2)
        self._assign_parameter_branch(parameter_values, "CM_3", cm_res3)

        parameter_values["R_0"] = float(cm_state.get("rs", 0.0)) if self.coil_type_var.get() == "Single" else float(dm_state.get("rs", 0.0))
        parameter_values["R_DM_1"] = float(dm_state.get("r0", 0.0))
        parameter_values["L_DM_1"] = float(dm_state.get("l0", 0.0))
        parameter_values["C_DM_1"] = float(dm_state.get("c0", 0.0))

        _, _, dm_rl_count = self._compute_rl_stage_lists_from_state(dm_state)
        dm_multi_res_count = int(max(0, min(RESONANCE_STAGE_COUNT, dm_state.get("multi_res_stage_count", 0))))
        dm_active_stage = int(max(0, dm_state.get("active_stage", 0)))
        dm_res2 = dm_state["resonance_stages"][0] if (dm_multi_res_count >= 1 and dm_active_stage >= dm_rl_count + 1) else None
        dm_res3 = dm_state["resonance_stages"][1] if (dm_multi_res_count >= 2 and dm_active_stage >= dm_rl_count + 2) else None
        self._assign_parameter_branch(parameter_values, "DM_2", dm_res2)
        self._assign_parameter_branch(parameter_values, "DM_3", dm_res3)

        cm_has_measurement = bool(cm_state.get("file_path"))
        dm_has_measurement = bool(dm_state.get("file_path"))
        if cm_has_measurement and not dm_has_measurement:
            for name in ("R_DM_1", "R_DM_2", "R_DM_3"):
                parameter_values[name] = DISABLED_R_VALUE
            for name in ("L_DM_1", "L_DM_2", "L_DM_3"):
                parameter_values[name] = DISABLED_L_VALUE
            for name in ("C_DM_1", "C_DM_2", "C_DM_3"):
                parameter_values[name] = DISABLED_C_VALUE
        elif dm_has_measurement and not cm_has_measurement:
            for name in ("R1", "R2", "R3", "Rdiff3", "R_CM_2", "R_CM_3"):
                parameter_values[name] = DISABLED_R_VALUE
            for name in ("L1", "L2", "L3", "Ldiff3", "L_CM_2", "L_CM_3"):
                parameter_values[name] = DISABLED_L_VALUE
            for name in ("C_CM_1", "C_CM_2", "C_CM_3"):
                parameter_values[name] = DISABLED_C_VALUE

        return parameter_values

    def create_ltspice_model(self):
        self.capture_current_model_state()
        self._apply_stage_count_validation()

        model_name = self.model_name_var.get().strip()
        if not model_name:
            messagebox.showwarning("Missing model name", "Please enter a model name before creating and verifying the LTspice model.")
            self.model_name_entry.focus_set()
            self.status_var.set("Model creation canceled: no model name entered.")
            return

        coil_type = self.coil_type_var.get()
        model_type = self.model_type_var.get()
        rl_stages = self.get_selected_rl_stage_count()
        multi_res_stages = self.get_selected_multi_res_stage_count()

        if model_type == "DM" and rl_stages != 0:
            self.status_var.set("DM mode only supports RL stages = 0.")
            return
        if model_type == "CM" and rl_stages > 3:
            self.status_var.set("CM mode only supports RL stages up to 3.")
            return

        self.status_var.set("Creating and verifying LTspice model...")
        try:
            import LTspiceModelBuilderAndComparison as builder

            parameter_values = self._build_ltspice_parameter_values()
            freq_min, freq_max = self._get_requested_frequency_limits()

            output_dir = MAIN_PATH / "Models"

            builder.run_generation(
                model_name=model_name,
                coil_type=coil_type,
                model_type=model_type,
                rl_stages=rl_stages,
                multi_res_stages=multi_res_stages,
                output_dir=str(output_dir),
                ltspice_exe=self.ltspice_exe_path or None,
                parameter_values=parameter_values,
                cm_s1p_path=self.model_states["CM"]["file_path"],
                dm_s1p_path=self.model_states["DM"]["file_path"],
                freq_min=freq_min,
                freq_max=freq_max,
            )
            self.status_var.set(f"LTspice model created and verified successfully for {model_name} in {output_dir}.")
        except Exception as exc:
            self.status_var.set(f"Could not create LTspice model: {exc}")

    def schedule_plot_update(self, delay_ms=15):
        """Coalesce rapid slider events so the GUI stays responsive while dragging."""
        if self._plot_update_job is not None:
            self.root.after_cancel(self._plot_update_job)
        self._plot_update_job = self.root.after(delay_ms, self._run_scheduled_plot_update)

    def _run_scheduled_plot_update(self):
        self._plot_update_job = None
        self.update_plots()

    def update_plots(self):
        self.capture_current_model_state()
        state = self.model_states[self.current_model_type]
        self.freqs = state["freqs"]
        self.Z_meas = state["Z_meas"]
        self.omega = 2 * np.pi * self.freqs if self.freqs.size else np.array([])
        self.rl_stage_count = state["rl_stage_count"]
        self.multi_res_stage_count = state["multi_res_stage_count"]
        self.total_stage_count = 1 + self.rl_stage_count + self.multi_res_stage_count
        self.active_stage = state["active_stage"]

        self.final_R = []
        self.final_L = []
        if not state["has_data"] or self.freqs.size == 0:
            self.ax1.clear()
            self.ax2.clear()
            self.status_var.set(f"No data available for {self.current_model_type}; plot is empty.")
            self.canvas.draw_idle()
            return

        self.final_r0 = self.r0_var.get()
        self.final_l0 = self.l0_var.get()
        self.final_c0 = self.c0_var.get()
        self.final_rs = self.rs_var.get()
        effective_rl_stage_count = self._effective_rl_stage_count_from_state(state)
        k_vals = [self.k_vars[i].get() for i in range(effective_rl_stage_count)]
        l_vals = [self.l_vars[i].get() for i in range(effective_rl_stage_count)]
        self.refresh_resonance_estimates(self.current_model_type)
        
        # Calculate fitted impedance and circuit elements
        Z_fit, R_stages, L_stages = compute_circuit_stages(
            self.freqs,
            self.final_r0,
            self.final_l0,
            self.final_c0,
            self.final_rs,
            k_vals,
            l_vals,
            effective_rl_stage_count,
        )
        
        self.final_R = R_stages
        self.final_L = L_stages
        active_state = self.model_states[self.current_model_type]
        active_state["r0"] = self.final_r0
        active_state["l0"] = self.final_l0
        active_state["c0"] = self.final_c0
        active_state["rs"] = self.final_rs
        active_state["k_vals"] = k_vals + [PARAM_MIN] * (self.max_stage_count - len(k_vals))
        active_state["l_vals"] = l_vals + [PARAM_MIN] * (self.max_stage_count - len(l_vals))
        active_state["rl_stage_count"] = self.rl_stage_count
        active_state["multi_res_stage_count"] = self.multi_res_stage_count
        active_state["active_stage"] = self.active_stage
        active_state["final_R"] = list(self.final_R)
        active_state["final_L"] = list(self.final_L)

        resonance_branch_2 = None
        resonance_branch_3 = None
        if self.active_stage >= effective_rl_stage_count + 1 and self.multi_res_stage_count >= 1 and state["resonance_stages"][0] is not None:
            resonance_branch_2 = state["resonance_stages"][0]
            Z_fit = Z_fit + compute_display_parallel_rlc_impedance(
                self.freqs,
                resonance_branch_2["R"],
                resonance_branch_2["L"],
                resonance_branch_2["C"],
            )

        if self.active_stage >= effective_rl_stage_count + 2 and self.multi_res_stage_count >= 2 and state["resonance_stages"][1] is not None:
            resonance_branch_3 = state["resonance_stages"][1]
            Z_fit = Z_fit + compute_display_parallel_rlc_impedance(
                self.freqs,
                resonance_branch_3["R"],
                resonance_branch_3["L"],
                resonance_branch_3["C"],
            )
        
        # Magnitude and Serial Inductance Ls
        Z_meas_mag = np.abs(self.Z_meas)
        Z_fit_mag = np.abs(Z_fit)
        
        Ls_meas = np.imag(self.Z_meas) / self.omega
        Ls_fit = np.imag(Z_fit) / self.omega

        # Plot Magnitude |Z|
        self.ax1.clear()
        self.ax1.loglog(self.freqs, Z_meas_mag, 'k--', label='Measured |Z|')
        self.ax1.loglog(self.freqs, Z_fit_mag, 'r-', label='Model Fit |Z|')
        for marker_key, marker_freq in getattr(self, "resonance_marker_lines", {}).items():
            if marker_freq is not None and marker_freq > 0.0:
                color = self._marker_color_for_key(marker_key)
                self.ax1.axvline(marker_freq, color=color, linestyle=':', linewidth=1.2, alpha=0.85)
        self.ax1.set_ylabel('Impedance Magnitude |Z| [Ω]')
        self.ax1.grid(True, which="both", ls=":")
        self.ax1.legend(loc='upper left')

        # Plot Serial Inductance Ls
        self.ax2.clear()
        self.ax2.semilogx(self.freqs, Ls_meas * 1e3, 'k--', label='Measured Ls')
        self.ax2.semilogx(self.freqs, Ls_fit * 1e3, 'r-', label='Model Fit Ls')
        for marker_key, marker_freq in getattr(self, "resonance_marker_lines", {}).items():
            if marker_freq is not None and marker_freq > 0.0:
                color = self._marker_color_for_key(marker_key)
                self.ax2.axvline(marker_freq, color=color, linestyle=':', linewidth=1.2, alpha=0.85)
        self.ax2.set_xlabel('Frequency [Hz]')
        self.ax2.set_ylabel('Serial Inductance Ls [mH]')
        self.ax2.grid(True, which="both", ls=":")
        self.ax2.legend(loc='upper right')
        self.ax2.set_ylim(bottom=0)

        # tight_layout() is comparatively expensive and the axis labels/legends never
        # change, so only compute it once to keep slider dragging responsive.
        if not self._layout_initialized:
            self.fig.tight_layout()
            self._layout_initialized = True
        self.canvas.draw_idle()

    def refresh_stage_states(self):
        self.set_widget_state(self.r0_slider, self.active_stage == 0)
        self.set_widget_state(self.l0_slider, self.active_stage == 0)
        self.set_widget_state(self.c0_slider, self.active_stage == 0)
        self.set_widget_state(self.rs_slider, self.active_stage == 0)
        for key in ("r0", "l0", "c0", "rs"):
            self.set_widget_state(self.stage0_controls[key]["dec_button"], self.active_stage == 0)
            self.set_widget_state(self.stage0_controls[key]["inc_button"], self.active_stage == 0)
        self.set_widget_state(self.stage0_controls["r0"]["current_entry"], self.active_stage == 0)
        self.set_widget_state(self.stage0_controls["l0"]["current_entry"], self.active_stage == 0)
        self.set_widget_state(self.stage0_controls["c0"]["current_entry"], self.active_stage == 0)
        self.set_widget_state(self.stage0_controls["rs"]["current_entry"], self.active_stage == 0)
        self.set_widget_state(self.r0_label, self.active_stage == 0)
        self.set_widget_state(self.l0_label, self.active_stage == 0)
        self.set_widget_state(self.c0_label, self.active_stage == 0)

        for stage_info in self.stage_groups:
            stage_number = stage_info["stage_number"]
            is_active = stage_number == self.active_stage
            self.set_widget_state(stage_info["k_slider"], is_active)
            self.set_widget_state(stage_info["l_slider"], is_active)
            self.set_widget_state(stage_info["c0_slider"], is_active)
            for key in ("k_controls", "l_controls", "c0_controls"):
                self.set_widget_state(stage_info[key]["dec_button"], is_active)
                self.set_widget_state(stage_info[key]["inc_button"], is_active)
            self.set_widget_state(stage_info["k_controls"]["current_entry"], is_active)
            self.set_widget_state(stage_info["l_controls"]["current_entry"], is_active)
            self.set_widget_state(stage_info["c0_controls"]["current_entry"], is_active)
            self.set_widget_state(stage_info["k_controls"]["min_entry"], False)
            self.set_widget_state(stage_info["k_controls"]["max_entry"], False)
            self.set_widget_state(stage_info["l_controls"]["min_entry"], False)
            self.set_widget_state(stage_info["l_controls"]["max_entry"], False)

        for index, stage_info in enumerate(self.resonance_stage_groups):
            threshold = self.rl_stage_count + index + 1
            is_active = self.active_stage == threshold
            stage_seeded = self.model_states[self.current_model_type]["resonance_stages"][index] is not None
            for key in ("f_prev_entry", "f_ant_entry", "f_entry", "f_prev_marker", "f_ant_marker", "f_marker", "calc_button", "default_button"):
                if key in stage_info:
                    self.set_widget_state(stage_info[key], is_active)
            self.set_widget_state(stage_info["r_slider"], is_active and stage_seeded)
            self.set_widget_state(stage_info["l_slider"], is_active and stage_seeded)
            self.set_widget_state(stage_info["c_slider"], is_active and stage_seeded)
            for key in ("r_controls", "l_controls", "c_controls"):
                self.set_widget_state(stage_info[key]["dec_button"], is_active and stage_seeded)
                self.set_widget_state(stage_info[key]["inc_button"], is_active and stage_seeded)
            self.set_widget_state(stage_info["r_controls"]["current_entry"], is_active and stage_seeded)
            self.set_widget_state(stage_info["l_controls"]["current_entry"], is_active and stage_seeded)
            self.set_widget_state(stage_info["c_controls"]["current_entry"], is_active and stage_seeded)

            stage_vars = self.resonance_stage_vars[index]
            stage_value = self.model_states[self.current_model_type]["resonance_stages"][index]
            if stage_value is not None:
                stage_vars["r_label"].set(f"R{index + 2}: {stage_vars['r'].get():.6g} Ω")
                stage_vars["l_label"].set(f"L{index + 2}: {stage_vars['l'].get():.6e} H")
                stage_vars["c_label"].set(f"C{index + 2}: {stage_vars['c'].get():.6e} F")

    def lock_current_stage(self):
        self.capture_current_model_state()
        if self.active_stage < self.total_stage_count - 1:
            self.active_stage += 1
            if self.active_stage == self.rl_stage_count + 1 and self.multi_res_stage_count >= 1:
                self._auto_apply_default_resonance_if_needed(0)
                self.status_var.set("Second resonance stage is active with default R/L/C values. Fine-tune the sliders, then lock again.")
            elif self.active_stage == self.rl_stage_count + 2 and self.multi_res_stage_count >= 2:
                self._auto_apply_default_resonance_if_needed(1)
                self.status_var.set("Third resonance stage is active with default R/L/C values. Fine-tune the sliders, then lock again.")
            else:
                self.status_var.set(f"Stage {self.active_stage} is now editable. Tune it, then lock again.")
            self.model_states[self.current_model_type]["active_stage"] = self.active_stage
            self.refresh_stage_states()
            self.schedule_plot_update(0)
        else:
            # Last stage of this model is locked; continue directly with the other model's first stage.
            self.model_states[self.current_model_type]["active_stage"] = self.active_stage
            if self.coil_type_var.get() == "Single":
                self.status_var.set("Single inductor fitting complete.")
                self.schedule_plot_update(0)
                return
            next_model_type = "DM" if self.current_model_type == "CM" else "CM"
            self.model_states[next_model_type]["active_stage"] = 0
            self._load_model_measurement(next_model_type)
            self.apply_model_state(next_model_type)
            self.status_var.set(f"{self.current_model_type} fitting complete. Continuing with {next_model_type} fitting, stage 0.")
            self.schedule_plot_update(0)

    def reset_stages(self):
        self.capture_current_model_state()
        self.active_stage = 0
        self.model_states[self.current_model_type]["active_stage"] = 0
        self.status_var.set("Reset complete. Stage 0 is active again; previous stage values were kept.")
        self.refresh_stage_states()
        self.schedule_plot_update(0)

    def print_final_parameters(self):
        print("\n" + "="*50)
        print("EXTRACTED COMPLEX PERMEABILITY RL LADDER PARAMETERS")
        print("="*50)
        is_single = self.coil_type_var.get() == "Single"
        for model_type in (("CM",) if is_single else ("CM", "DM")):
            state = self.model_states[model_type]
            label = "Single Inductor" if is_single else model_type
            print(f"{label} ({self.model_name_var.get().strip() or 'Untitled model'})")
            if not state["has_data"] or not state["final_R"] or not state["final_L"]:
                print("No data available")
                print("-" * 50)
                continue
            print(f"Stage 0: R0: {state['r0']:10.2f} Ω   |   L0: {state['l0']*1e3:10.4f} mH   |   C0: {state['c0']:.6e} F")
            print(f"Rs: {state['rs']:10.6e} Ω")
            for i in range(state["rl_stage_count"]):
                if i == state["rl_stage_count"] - 1:
                    print(f"Stage {i+1}: R{i+1}: {state['final_R'][i]:10.2f} Ω   |   L{i+1}: {state['final_L'][i]*1e3:10.4f} mH   |   C0: {state['c0']:.6e} F")
                else:
                    print(f"Stage {i+1}: R{i+1}: {state['final_R'][i]:10.2f} Ω   |   L{i+1}: {state['final_L'][i]*1e3:10.4f} mH")
            resonance_second = state["resonance_stages"][0]
            resonance_third = state["resonance_stages"][1]
            if state["multi_res_stage_count"] >= 1 and resonance_second is not None:
                print(f"Stage Second Resonance: f={resonance_second['frequency']:.6g} Hz | R={resonance_second['R']:.6g} Ω | L={resonance_second['L']:.6e} H | C={resonance_second['C']:.6e} F")
            elif state["multi_res_stage_count"] >= 1:
                print("Stage Second Resonance: not computed")
            if state["multi_res_stage_count"] >= 2 and resonance_third is not None:
                print(f"Stage Third Resonance: f={resonance_third['frequency']:.6g} Hz | R={resonance_third['R']:.6g} Ω | L={resonance_third['L']:.6e} H | C={resonance_third['C']:.6e} F")
            elif state["multi_res_stage_count"] >= 2:
                print("Stage Third Resonance: not computed")
            print("-" * 50)
            print(f"Rdiff{state['rl_stage_count']}: {state['final_R'][-1]:10.2f} Ω   |   Ldiff{state['rl_stage_count']}: {state['final_L'][-1]*1e3:10.4f} mH")
        print("="*50 + "\n")
