# On-the-Edge Machine Learning Condition Monitoring of Ball Bearings Using Time-Domain Features

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Target MCU](https://img.shields.io/badge/Hardware-STM32H753ZI%20(Cortex--M7%20@%20480MHz)-red.svg)](https://www.st.com/en/evaluation-boards/nucleo-h753zi.html)
[![Edge AI Framework](https://img.shields.io/badge/Inference-ST%20Edge%20AI%20%2F%20X--CUBE--AI%20v10.2.1-orange.svg)](https://www.st.com/en/embedded-software/x-cube-ai.html)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-98.63%25-brightgreen.svg)]()
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9996-success.svg)]()

> **Undergraduate Thesis / Final Year Project Report**  
> **Author:** Ahmet Batuhan Günaltay  
> **Department:** Electrical & Electronics Engineering, Faculty of Engineering, Dokuz Eylül University  
> **Advisor:** Assoc. Prof. Dr. Özgür Tamer  
> **Date:** July 2026, İzmir, Turkey  

---

## 📌 Executive Summary & Abstract

Rolling element bearings are mission-critical components in industrial automation, turbomachinery, electric motors, and precision robotics. Unexpected bearing failure accounts for a substantial fraction of rotating machinery downtime, posing severe operational costs and safety hazards. While conventional condition monitoring relies heavily on frequency-domain transformations (such as the Fast Fourier Transform / FFT) that demand substantial computational throughput, cache, and memory buffers, this project designs and validates an **ultra-compact, low-latency, on-the-edge machine learning framework** that classifies bearing degradation states entirely from **statistical time-domain features** directly on a resource-constrained microcontroller.

Using high-frequency vibration accelerometer data (48 kHz) from the **Case Western Reserve University (CWRU)** bearing data center across varying motor loads (1 HP, 2 HP, 3 HP) and fault dimensions (0.007" and 0.021"), the system performs:
1. **Real-time Sliding Window (SW) segmentation** (2048 samples, 50% overlap).
2. **Time-domain statistical feature extraction** (evaluating 11 candidate metrics).
3. **Information-theoretic and impurity-based feature selection** via **Fast Correlation-Based Filter (FCBF)** and **Mean Decrease Impurity (MDI)** to eliminate multi-collinearity and minimize edge MCU computation.
4. **Optimized Ensemble Classification** using **Gradient Boosting (GB)** and **Random Forest (RF)** models converted to **ONNX** format.
5. **On-target embedded deployment** on an **STM32 Nucleo-H753ZI (ARM Cortex-M7 @ 480 MHz)** using **ST Edge AI / X-CUBE-AI v10.2.1**.
6. **Hardware-in-the-Loop (HIL) closed-loop validation** using a custom Python GUI communicating over USB CDC protocol, verifying 100% decision and probability parity with the PC simulation baseline.

---

## 🚀 Key Results & Embedded Benchmarks

| Metric | PC Python Baseline | ST Edge AI Host Validation | On-Target STM32H753ZI DUT (HIL) |
| :--- | :--- | :--- | :--- |
| **Test Accuracy** | **98.63%** | **98.63%** | **98.63%** |
| **Macro F1-Score** | **0.9875** | **0.9875** | **0.9875** |
| **Macro ROC-AUC** | **0.9996** | **0.9996** | **0.9996** |
| **Selected Features** | 3 (`Peak-to-Peak`, `Kurtosis`, `Skewness`) | 3 (`Peak-to-Peak`, `Kurtosis`, `Skewness`) | 3 (`Peak-to-Peak`, `Kurtosis`, `Skewness`) |
| **AI Flash Model Size** | 108 KB (ONNX format) | 39.25 KiB (C-Array weights) | **30 KB** (Optimized Flash footprint) |
| **AI RAM (Activations)** | — | 32 Bytes | **32 Bytes** |
| **Total System Footprint** | — | — | **107.83 KB Flash / 31.82 KB RAM** |
| **Model Inference Latency** | 5.53 ms (Python runtime) | 0.106 ms (ST Edge AI profiler) | **0.1063 ms** (@ 480 MHz) |
| **Total HIL Loopback Latency** | — | — | **0.63 ms** (USB CDC round-trip + inference) |

---

## 📐 System Architecture & Workflow

The end-to-end framework bridges offline data processing, training, and model compression with deterministic online embedded execution.

![Proposed Approach Overview](diagrams/01_system_architecture/proposed_approach_flowchart.svg)

```mermaid
flowchart LR
    A["Raw Vibration Data (48 kHz Accelerometer)"] --> B["Sliding Window Slicing (2048 Samples, 50% Overlap)"]
    B --> C["Time-Domain Feature Extraction (11 Features)"]
    C --> D["Feature Selection (FCBF & MDI)"]
    D --> E["Optimized 3-Feature Subset (P2P, Kurtosis, Skewness)"]
    E --> F["Classifier Training & Hyperparameter Tuning (GB/RF)"]
    F --> G["ONNX Model Export (Float32)"]
    G --> H["ST Edge AI / X-CUBE-AI C Code Generation"]
    H --> I["STM32 Nucleo-H753ZI Firmware Deployment"]
    I --> J["Hardware-in-the-Loop (HIL) USB CDC Verification"]
```

---

## 🔬 Dataset & Preprocessing

The experiments utilize the **Case Western Reserve University (CWRU) Bearing Data Center** benchmark dataset, acquired using an accelerometer positioned at the drive end (DE) housing at a **48 kHz** sampling frequency.

![CWRU Experimental Setup](assets/hardware/cwru_experimental_setup.jpeg)

### Fault Categories & Motor Operating Conditions
The classification pipeline identifies 4 primary health states across varying defect severities and motor horsepower ratings:
* **Healthy (Normal Baseline):** Recorded under 1 HP, 2 HP, and 3 HP loads.
* **Inner Race Fault (IR):** Defect diameters of 0.007" and 0.021" under 1 HP, 2 HP, and 3 HP loads.
* **Ball / Rolling Element Fault (B):** Defect diameters of 0.007" and 0.021" under 1 HP, 2 HP, and 3 HP loads.
* **Outer Race Fault (OR):** Defect diameters of 0.007" and 0.021" (at 6 o'clock centered load zone, with 3 and 12 o'clock orthogonal validation points).

![Sample Vibration Signals](assets/signals_and_workflow/sample_vibration_signals.svg)

### Sliding Window (SW) Technique
Continuous time-series signals are divided into discrete windows of **$N = 2048$ samples** with a **50% overlap ($M = 1024$ samples step size)**. This preserves transient impact phenomena caused by rolling elements passing over localized surface defects.

![Sliding Window Technique](assets/signals_and_workflow/sliding_window_technique.png)

---

## 📊 Time-Domain Feature Extraction & Selection

### 11 Candidate Statistical Features
To bypass computationally intensive spectral analysis (FFT/Wavelets) on the microcontroller, 11 time-domain mathematical metrics were extracted:

$$\text{Maximum } (x_{\max}), \quad \text{Minimum } (x_{\min}), \quad \text{Mean } (\bar{x}), \quad \text{Peak-to-Peak } (x_{p-p}), \quad \text{Variance } (\sigma^2)$$

$$\text{Peak } (|x|_{\max}), \quad \text{Standard Deviation } (\sigma), \quad \text{Root Mean Square } (\text{RMS}), \quad \text{Kurtosis } (\kappa), \quad \text{Crest Factor } (CF), \quad \text{Skewness } (\gamma_1)$$

![Feature Extraction Flowchart](diagrams/02_ml_methodology/02_feature_extraction_flowchart.svg)

### Feature Selection Case Studies: MDI vs. FCBF
To identify redundant collinear features and minimize microcontroller arithmetic load, **Mean Decrease Impurity (MDI)** and the **Fast Correlation-Based Filter (FCBF)** algorithm (based on Symmetrical Uncertainty with 10 discretization bins and threshold $\delta = 0.1$) were evaluated across four structured cases:

| Case | Selection Method | Features Included | RF Accuracy | GB Accuracy | GB Inference Time | GB Model Size (Flash) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | All 11 Features | Full Feature Set | 99.29% | 99.24% | 0.216 ms | 61 KB |
| **Case 1** | Top-3 MDI | $x_{p-p}, x_{\min}, x_{\text{peak}}$ (RF) / $x_{p-p}, \text{RMS}, x_{\min}$ (GB) | 94.20% | 97.86% | 0.213 ms | 61 KB |
| **Case 2** | Top-4 MDI | $x_{p-p}, x_{\min}, x_{\text{peak}}, x_{\max}$ | 94.20% | 97.86% | 0.213 ms | 61 KB |
| **Case 3 (Optimal)** | **FCBF (3 Features)** | **$x_{p-p}$ (Peak-to-Peak), $\kappa$ (Kurtosis), $\gamma_1$ (Skewness)** | **98.58%** | **98.58%** | **0.213 ms** | **61 KB** |
| **Case 4** | MDI + FCBF Hybrid | $x_{p-p}, x_{\text{peak}}, \kappa, \gamma_1$ | 98.73% | 98.47% | 0.212 ms | 60 KB |

> **Conclusion on Feature Selection:** **Case 3 (FCBF with 3 features: Peak-to-Peak, Kurtosis, Skewness)** was selected. It discards 8 redundant features, preserves 98.6%+ classification accuracy, and cuts embedded feature calculation latency significantly.

---

## ⚙️ Hyperparameter Optimization & Model Selection

Gradient Boosting was tuned systematically to balance on-chip flash consumption against diagnostic accuracy:
* **Tree Depth (`max_depth = 3`):** Selected because increasing depth beyond 3 grew the ONNX model from 1.8 MB to 10.9 MB without accuracy gain.
* **Learning Rate (`learning_rate = 0.2`):** Yielded rapid convergence with robust generalization.
* **Number of Estimators (`n_estimators = 50`):** Achieved **98.63% accuracy** while cutting model size by **50.46% (from 218 KB down to 108 KB ONNX / 30 KB C-Array)** and cutting inference time on the MCU by **50.87% (0.106 ms)**.

### Confusion Matrix and ROC Curves (Optimized Gradient Boosting)

<p align="center">
  <img src="assets/benchmarks/optimized_gradient_boosting/gb_confusion_matrix.svg" alt="GB Confusion Matrix" width="48%" />
  <img src="assets/benchmarks/optimized_gradient_boosting/gb_roc_auc.svg" alt="GB ROC Curve" width="48%" />
</p>

```
Optimized Gradient Boosting Classification Report:
              precision    recall  f1-score   support
     Healthy       1.00      0.99      1.00       279
          IR       0.97      0.99      0.98       560
           B       0.99      0.97      0.98       564
          OR       0.99      0.99      0.99       564

    accuracy                           0.99      1967
   macro avg       0.99      0.99      0.99      1967
weighted avg       0.99      0.99      0.99      1967

Macro-average ROC-AUC: 0.9996 (Healthy: 1.00, IR: 0.9995, B: 0.9990, OR: 0.9999)
```

---

## 💻 Embedded Firmware & STM32 Deployment

The optimized model was converted to ONNX via `skl2onnx` and compiled into target C-code using **STMicroelectronics X-CUBE-AI (ST Edge AI Core v10.2.1)**.

![STM32 Nucleo-H753ZI Board](assets/hardware/stm32_nucleo_h753zi_board.jpg)

### Target Hardware Architecture
* **Microcontroller:** STM32H753ZI (ARM 32-bit Cortex-M7 with double-precision FPU, DSP instructions, 2 MB Dual-Bank Flash, 1 MB RAM, running at **480 MHz**).
* **Development Board:** NUCLEO-H753ZI.
* **Peripherals Used:** USB CDC (Full Speed Virtual COM Port @ 115200 baud), DMA, Ring Buffers for real-time sample ingestion.

![Embedded Implementation Flowchart](diagrams/03_embedded_methodology/05_embedded_implementation_flowchart.svg)

### Embedded Feature Extraction Routine (`main.c`)
Real-time feature extraction runs natively in ANSI C using efficient single-pass accumulators and power moments:

```c
void extract_features(const float *windowPtr, float *out_features) {
    float min_val = windowPtr[0];
    float max_val = windowPtr[0];
    float sum = 0.0f;
    
    // 1st Pass: Min, Max, Mean
    for (int i = 0; i < WINDOW_SIZE; i++) {
        float val = windowPtr[i];
        if (val < min_val) min_val = val;
        if (val > max_val) max_val = val;
        sum += val;
    }
    float mean = sum / (float)WINDOW_SIZE;
    float peak_to_peak = max_val - min_val;

    // 2nd Pass: 2nd, 3rd, and 4th Central Moments
    float sum_sq = 0.0f, sum_cube = 0.0f, sum_quad = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
        float diff = windowPtr[i] - mean;
        float diff_sq = diff * diff;
        sum_sq += diff_sq;
        sum_cube += diff_sq * diff;
        sum_quad += diff_sq * diff_sq;
    }

    float variance = sum_sq / (float)WINDOW_SIZE;
    float std_dev = sqrtf(variance);
    
    // Compute Kurtosis (Fisher) and Skewness
    float kurtosis = (sum_quad / (float)WINDOW_SIZE) / (variance * variance);
    float skewness = (sum_cube / (float)WINDOW_SIZE) / (std_dev * std_dev * std_dev);

    // Populate Optimized 3-Feature Vector for Inference
    out_features[0] = peak_to_peak;
    out_features[1] = kurtosis;
    out_features[2] = skewness;
}
```

![Build Analyzer](assets/x_cube_ai/stm32cubeide_build_analyzer.png)

---

## 🔁 Hardware-in-the-Loop (HIL) Validation Bench

To rigorously prove that quantization and embedded C numerical implementations match the floating-point PC simulation exactly, a dedicated **Hardware-in-the-Loop (HIL)** validation testbench was designed.

![HIL GUI Interface](assets/hil_testing/hil_validation_gui_screenshot.png)

### Communication Protocol Design
1. **Synchronization Handshake:** PC sends `0xFE 0xFE` sync command; STM32 responds with `0xFD 0xFD` acknowledgement.
2. **Chunked Streaming:** The 2048 float window ($2048 \times 4\text{ bytes} = 8192\text{ bytes}$) is packetized into **64-byte chunks** to fit native USB 2.0 Full-Speed endpoints.
3. **Inference & Return:** STM32 buffers the incoming stream in a ring buffer, computes the 3 statistical features, runs `ai_network_run()`, and responds with header `0xAA 0xAA`, class index (0–3), and softmax probability distributions.

<p align="center">
  <img src="assets/hil_testing/hil_dut_confusion_matrix.svg" alt="HIL Confusion Matrix" width="48%" />
  <img src="assets/hil_testing/hil_dut_roc_curve.svg" alt="HIL ROC Curve" width="48%" />
</p>

```
HIL On-Device Verification Results:
---> Total Test Samples Processed: 1,967 Windows
---> Prediction Agreement with PC Model: 100.00%
---> On-Device Test Accuracy: 98.63%
---> On-Device Macro F1-Score: 0.9875
---> On-Device Macro ROC-AUC: 0.9996
---> Average Round-Trip Response Latency: 0.63 ms
```

---

## 📁 Repository Structure

```text
.
├── docs/                                      # Full Academic Documentation & Defense
│   ├── Ahmet_Batuhan_Gunaltay_Thesis_Report.pdf
│   └── Final_Year_Project_Presentation.pdf
├── diagrams/                                  # High-Resolution Architectural Vector Graphics
│   ├── 01_system_architecture/
│   ├── 02_ml_methodology/
│   ├── 03_embedded_methodology/
│   ├── 04_experimental_method/
│   └── 05_pipeline_steps/
├── assets/                                    # Hardware Photos, Signal Plots, and Case Benchmarks
│   ├── hardware/                              # CWRU rig, STM32 board, bearing geometry
│   ├── signals_and_workflow/                  # Acceleration waveforms, sliding window
│   ├── hil_testing/                           # HIL GUI screenshots, DUT confusion matrix
│   ├── benchmarks/                            # Baseline, Case 1-4, Optimized GB assets
│   └── x_cube_ai/                             # STM32CubeIDE build analyzer, host/device reports
├── python/                                    # Python Data & Training Pipeline
│   ├── pyproject.toml                         # Dependency specifications (uv/pip)
│   ├── uv.lock                                # Deterministic lockfile
│   ├── main.py                                # Preprocessing, feature selection, training, ONNX export
│   ├── test_mcu.py                            # CLI-based HIL validation runner
│   ├── models/                                # Exported ONNX models (gb_model.onnx, rf_model.onnx)
│   ├── test/                                  # Preprocessed test sets (raw CSVs and labels)
│   ├── plots/                                 # Generated evaluation figures
│   └── gui/
│       └── HILValidationGUI.exe               # Standalone Windows HIL GUI Executable
└── firmware/                                  # Embedded C STM32 Firmware Project
    └── STM32H753ZI_CWRU_Embedded_ML/
        ├── Core/                              # main.c, ringbuffer.c, extract_features()
        ├── Middlewares/                       # ST Edge AI runtime library & USB CDC stack
        ├── X-CUBE-AI/                         # Generated network C files & weights
        ├── STM32H753ZITX_FLASH.ld             # Linker script
        └── CWRU_Project.ioc                   # STM32CubeMX hardware configuration
```

---

## 🛠️ Getting Started & Reproduction Guide

### 1. Python Environment Setup
Install dependencies using `uv` (recommended) or standard `pip`:

```bash
# Clone the repository
git clone https://github.com/abatuhan-gunaltay/edge-ml-bearing-condition-monitoring.git
cd edge-ml-bearing-condition-monitoring/python

# Using uv (fastest):
uv sync

# Or using standard pip:
pip install -r pyproject.toml
```

To run the complete data import, feature extraction, FCBF analysis, model training, and ONNX export:
```bash
python main.py
```

### 2. Building & Flashing Firmware (STM32CubeIDE)
1. Open **STM32CubeIDE** (v1.15.0 or later).
2. Select **File > Import > Existing Projects into Workspace**.
3. Browse to `firmware/STM32H753ZI_CWRU_Embedded_ML` and click **Finish**.
4. Connect the **NUCLEO-H753ZI** development board via Micro-USB to the ST-LINK connector.
5. Click **Build (Hammer Icon)** and ensure 0 errors / 0 warnings.
6. Click **Run > Run As > STM32 Cortex-M C/C++ Application** to flash the target.

### 3. Running Hardware-in-the-Loop (HIL) Validation
1. Connect the board's **User USB port** to your PC (enumerates as a Virtual COM Port, e.g., `COM8` or `COM9`).
2. Run the CLI validation script:
   ```bash
   python test_mcu.py
   ```
3. Or launch the standalone graphical application:
   ```bash
   ./gui/HILValidationGUI.exe
   ```

---

## 💰 Cost & Hardware Bill of Materials (BOM)

| Component | Description | Quantity | Unit Price (TRY) |
| :--- | :--- | :--- | :--- |
| **STM32H753ZI Nucleo** | ARM Cortex-M7 480 MHz MCU Development Board | 1 | 2027.58 TRY |
| **Micro-USB Cable** | High-speed data & power programming cable | 1 | 124.00 TRY |
| **CWRU Dataset** | Case Western Reserve University Vibration Benchmark | — | Open-Access (0 TRY) |
| **Python Libraries** | NumPy, SciPy, Scikit-learn, ONNX Runtime, PySerial | — | Open-Source (0 TRY) |
| **STM32CubeIDE & X-CUBE-AI** | STMicroelectronics Embedded Toolchain | — | Free License (0 TRY) |
| **Total Project Cost** | | | **2,151.58 TRY (~$65 USD)** |

---

## 📄 Publications & Academic Citation

If you use this repository, firmware, or methodology in your academic work, please cite:

```bibtex
@thesis{gunaltay2026edgeml,
  author       = {Ahmet Batuhan G{\"u}naltay},
  title        = {On-the-Edge Machine Learning Condition Monitoring of Ball Bearings Using Time-Domain Features},
  school       = {Dokuz Eyl{\"u}l University, Department of Electrical and Electronics Engineering},
  year         = {2026},
  month        = {July},
  type         = {Final Year Project / Bachelor's Thesis},
  address      = {Izmir, Turkey},
  advisor      = {{\"O}zg{\"u}r Tamer}
}
```

---

## 👤 Author & Acknowledgements

* **Ahmet Batuhan Günaltay** — Dokuz Eylül University, Electrical & Electronics Engineering
* **Advisor:** Assoc. Prof. Dr. Özgür Tamer
* Special thanks to **Dokuz Eylül University Electrical & Electronics Engineering Department**, **Solar Team Solaris**, and Assoc. Prof. Aytaç Gören for their support.
