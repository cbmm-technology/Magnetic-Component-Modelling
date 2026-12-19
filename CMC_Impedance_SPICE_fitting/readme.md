# Equivalent Circuit Fitting Tool for Common-Mode Chokes and Coupled Inductors

**Author:** Christoph Brillinger (Silicon Austria Labs GmbH)

A Python-based graphical user interface (GUI) tool for fitting equivalent circuit models of common-mode chokes (CMC) and coupled inductors (CI) from Common-Mode (CM) and Differential-Mode (DM) `.s1p` measurement files, and automatically generating and verifying LTspice simulation-ready subcircuits.

---

## Overview

* **CM/DM Split:** The model is based on the common-mode ($k = 1$) and differential-mode ($k = -1$) split.
* **Interactive Fitting:** Provides a GUI for manual parameter tuning of both CM and DM impedance ($|Z|$) and series inductance ($L_s$) curves against `.s1p` measurement data.
* **LTspice Model Generation:** Automatically creates 1-phase (`1~`) or 3-phase (`3~`) LTspice schematic (`.asc`) and symbol (`.asy`) files.
* **Automated Verification:** Places the generated model into an LTspice testbench, runs an AC simulation (`.ac dec 200 20 120Meg`), and generates comparison plots between the LTspice simulation and the original `.s1p` measurements.

### Advantages & Limitations

**Advantages:**
* Free and extensible Python script.
* Supports importing `.s1p` measurement files.
* One-click automatic creation of `1~` or `3~` LTspice models.
* Generates comparison plots between LTspice simulation and original measurement data for model confidence.

**Limitations:**
* No ongoing updates or bugfixes.
* Requires manual parameter tuning (fitting quality depends on user experience).

---

## Requirements

* **Python:** Version `3.13.7`
* **Python Libraries:** `numpy`, `matplotlib` (plus `tkinter`, standard in Python)
* **Simulation Software:** LTspice Version `26.0.1.1`
* **Input Data:** Common-Mode (CM) and Differential-Mode (DM) measurements saved as `.s1p` files.

---

## Theoretical Background & Modeling Workflow

The equivalent circuit combines two modeling approaches for both the CM and DM sections:

1. **Complex Permeability Modeling (Before 1st Resonance):**
   * Iteratively fits and splits a parallel $R$-$L$ circuit into multiple stages to model the frequency-dependent complex permeability prior to the first resonance, then adds a parallel capacitance ($C$).
   * *Reference:* Katsuya Nomura, Takashi Kojima, Yoshiyuki Hattori, *"Straightforward Modeling of Complex Permeability for Common Mode Chokes"*, 2018.

2. **Multi-Resonance Modeling (After 1st Resonance):**
   * Adds additional parallel $R$-$L$-$C$ stages in series depending on the number of higher-order resonances to be fitted.
   * *Reference:* Ivica Stevanović and Stanislav Skibin, *"Behavioral Circuit Modeling of Single- and Three-Phase Chokes with Multi-Resonances"*, ABB Switzerland Ltd., Corporate Research.

---

## Usage / Step-by-Step Guide

1. **Start the Application:**
   Run the entry point script:
   ```bash
   python main.py
   ```
   *(Note: Environment variables `CM_S1P_FILE_PATH`, `DM_S1P_FILE_PATH`, and `LTSPICE_MODEL_OUTPUT_PATH` can also be used for file paths.)*

2. **Configure General Parameters:**
   * **Model name:** Enter a name for your component (e.g., `VAC_L2040-V345`).
   * **CM S1P File / DM S1P File:** Click **Browse...** to load your CM and DM `.s1p` files.
   * **Freq range (Hz):** Optionally specify `from` and `to` frequency limits.
   * **Model:** Select `CM` or `DM` to choose which mode you are currently fitting.
   * **Coil Type:** Select `1~` (single-phase) or `3~` (three-phase).
   * **RL Stages / Multi-Res Stages:** Choose the number of stages for complex permeability and multi-resonance fitting (these can be adjusted later during fitting).

3. **Fit Complex Permeability (Stages 0 to N):**
   * Start with **Stage 0** ($L_0$, $R_0$, $C_0$) by adjusting the sliders or entering values directly until the curve matches before the 1st resonance.
   * Click **Lock stage & next** to lock the current stage and proceed to the next RL stage (`Stage 1`, `Stage 2`, etc.).
   * Tune $k_n$ and $l_n$ parameters for each stage. You can increase or decrease the **RL Stages** dropdown count as needed.
   * Use **Reset** if you need to reset the current fit (values are saved).

4. **Fit Multi-Resonances (Second/Third Resonance):**
   * Click the **Marker** buttons (`f_Zmax,1 [Hz]`, `f_Zmin,1 [Hz]`, `f_Zmax,2 [Hz]`, etc.) and click directly on the impedance plot to mark the resonance peaks and valleys.
   * Click **Calc RLC** to compute initial $R$, $L$, and $C$ parameters from the marked frequencies, or click **Use default values**.
   * Fine-tune the resulting $R$, $L$, and $C$ sliders until the model curve aligns with the measured resonances.

5. **Switch Mode & Repeat:**
   * Once satisfied with the `CM` fit, switch the **Model** dropdown to `DM` and repeat the fitting process for the differential-mode data (including series resistance $R_s$ in Stage 0 and any multi-resonance stages).

6. **Generate & Verify LTspice Model:**
   * Once both CM and DM fits are complete, click **Create & Verify LTspice model**.
   * The tool will generate `<Model_Name>.asc` (LTspice schematic) and `<Model_Name>.asy` (LTspice symbol) in the `Models` directory, execute an LTspice testbench simulation, and display comparison plots of $|Z|$ and $L_s$ for both CM and DM.