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

## 📌 Summary & Abstract

Unexpected bearing failure remains a primary driver of rotating machinery downtime across industrial automation and turbomachinery. While conventional predictive maintenance relies on computationally expensive frequency-domain transformations (e.g., FFT) that drain cache and memory buffers, this project implements an ultra-compact, low-latency machine learning framework directly on a resource-constrained microcontroller. By isolating statistical time-domain features, the pipeline eliminates the need for heavy DSP overhead.

Utilizing 48 kHz vibration accelerometer data from the Case Western Reserve University (CWRU) bearing data center (covering 1 HP, 2 HP, and 3 HP loads with 0.007" and 0.021" fault dimensions), the embedded pipeline executes:

* **Real-time Sliding Window (SW) segmentation** utilizing 2048 samples with a 50% overlap.
* **Time-domain statistical feature extraction** evaluating 11 distinct mathematical metrics.
* **Rigorous feature selection** via Mean Decrease Impurity (MDI) and Fast Correlation-Based Filter (FCBF) to strip multi-collinearity and strictly minimize the MCU's arithmetic load.
* **Optimized Ensemble Classification** deploying Gradient Boosting (GB) and Random Forest (RF) architectures, exported to ONNX format.
* **Bare-metal target deployment** on an STM32 Nucleo-H753ZI (ARM Cortex-M7 @ 480 MHz) using ST Edge AI / X-CUBE-AI v10.2.1.
* **Hardware-in-the-Loop (HIL) closed-loop validation** via a custom Python GUI over USB CDC protocol, ensuring 100% deterministic parity with the PC baseline.

---

## 🚀 Results & Embedded Benchmarks

The following benchmarks demonstrate the system's viability for strict real-time industrial deployment:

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

The architecture cleanly decouples offline high-level synthesis from deterministic, real-time embedded execution.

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

The system processes a 48 kHz drive-end (DE) accelerometer signal from the CWRU benchmark dataset.

![CWRU Experimental Setup](assets/hardware/cwru_experimental_setup.jpeg)

### Fault Categories & Motor Operating Conditions
The classification pipeline identifies 4 distinct mechanical states:

* **Healthy (Normal Baseline):** Recorded under 1 HP, 2 HP, and 3 HP loads.
* **Inner Race Fault (IR):** 0.007" and 0.021" defects across all loads.
* **Ball / Rolling Element Fault (B):** 0.007" and 0.021" defects across all loads.
* **Outer Race Fault (OR):** 0.007" and 0.021" defects at the 6 o'clock (centered) load zone across 1 HP, 2 HP, and 3 HP loads.
    
![Sample Vibration Signals](assets/signals_and_workflow/sample_vibration_signals.svg)

### Sliding Window (SW) Technique
To capture transient physical impact dynamics without overflowing MCU memory, continuous signals are chunked into discrete windows of **$N = 2048$ samples** with a **50% overlap ($M = 1024$ samples step size)**.

![Sliding Window Technique](assets/signals_and_workflow/sliding_window_technique.png)

---

## 📊 Time-Domain Feature Extraction & Selection

### 11 Candidate Statistical Features
To circumvent spectral transformation constraints on edge devices, 11 primary statistical metrics were initially calculated:

$$\text{Maximum } (x_{\max}), \quad \text{Minimum } (x_{\min}), \quad \text{Mean } (\bar{x}), \quad \text{Peak-to-Peak } (x_{p-p}), \quad \text{Variance } (\sigma^2)$$

$$\text{Peak } (|x|_{\max}), \quad \text{Standard Deviation } (\sigma), \quad \text{Root Mean Square } (\text{RMS}), \quad \text{Kurtosis } (\kappa), \quad \text{Crest Factor } (CF), \quad \text{Skewness } (\gamma_1)$$

![Feature Extraction Flowchart](diagrams/02_ml_methodology/02_feature_extraction_flowchart.svg)

### Feature Selection Case Studies: MDI vs. FCBF
To strip computational redundancy, feature subsets were evaluated using Mean Decrease Impurity (MDI) and Fast Correlation-Based Filter (FCBF) algorithms (10 discretization bins, threshold $\delta = 0.1$):

| Case | Selection Method | Features Included | RF Accuracy | GB Accuracy | GB Inference Time | GB Model Size (Flash) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | All 11 Features | Full Feature Set | 99.29% | 99.24% | 0.216 ms | 61 KB |
| **Case 1** | Top-3 MDI | $x_{p-p}, x_{\min}, x_{\text{peak}}$ (RF) / $x_{p-p}, \text{RMS}, x_{\min}$ (GB) | 94.20% | 97.86% | 0.213 ms | 61 KB |
| **Case 2** | Top-4 MDI | $x_{p-p}, x_{\min}, x_{\text{peak}}, x_{\max}$ | 94.20% | 97.86% | 0.213 ms | 61 KB |
| **Case 3 (Optimal)** | **FCBF (3 Features)** | **$x_{p-p}$ (Peak-to-Peak), $\kappa$ (Kurtosis), $\gamma_1$ (Skewness)** | **98.58%** | **98.58%** | **0.213 ms** | **61 KB** |
| **Case 4** | MDI + FCBF Hybrid | $x_{p-p}, x_{\text{peak}}, \kappa, \gamma_1$ | 98.73% | 98.47% | 0.212 ms | 60 KB |

> **Conclusion on Feature Selection:** **Case 3 (FCBF with 3 features: Peak-to-Peak, Kurtosis, Skewness)** proved optimal. This subset discards 8 redundant features while preserving 98.6%+ classification accuracy, drastically slashing the instruction cycle count required for real-time inference.

---

## ⚙️ Hyperparameter Optimization & Model Selection

Gradient Boosting parameters were explicitly tuned to aggressively restrict on-chip flash consumption:

* **Tree Depth (`max_depth = 3`):** Preventing exponential flash inflation (depths $>3$ expanded the ONNX model to 10.9 MB without accuracy returns).
* **Number of Estimators (`n_estimators = 50`):** Retained **98.63% accuracy** while compressing the model footprint by **50.46% (down to a 30 KB C-Array)** and cutting MCU inference time by **50.87% (0.106 ms)**.
* **Learning Rate (`learning_rate = 0.2`):** Ensured stable, rapid convergence.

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

The compiled ONNX topology was parsed and translated into target C-code using **STMicroelectronics X-CUBE-AI (ST Edge AI Core v10.2.1)**.

![STM32 Nucleo-H753ZI Board](assets/hardware/stm32_nucleo_h753zi_board.jpg)

### Target Hardware Architecture

* **Microcontroller:** STM32H753ZI (ARM 32-bit Cortex-M7, Double-precision FPU, DSP instructions, 2 MB Dual-Bank Flash, 1 MB RAM, running at **480 MHz**).
* **Development Board:** NUCLEO-H753ZI.
* **Peripherals Used:** USB CDC (Full Speed Virtual COM Port @ 115200 baud), DMA, and Ring Buffers for real-time sample ingestion.

![Embedded Implementation Flowchart](diagrams/03_embedded_methodology/05_embedded_implementation_flowchart.svg)

### Embedded Feature Extraction Routine (`main.c`)
Feature extraction is executed natively via ANSI C, utilizing highly efficient single-pass accumulators and power moments to bypass dynamic memory allocation:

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

To physically prove precision parity between PC floating-point calculations and MCU quantization, a dedicated **Hardware-in-the-Loop (HIL)** pipeline was engineered.

![HIL GUI Interface](assets/hil_testing/hil_validation_gui_screenshot.png)

### Communication Protocol Design

* **Synchronization Handshake:** PC triggers a `0xFE 0xFE` sync command; the STM32 acknowledges with `0xFD 0xFD`.
* **Chunked Streaming:** The $2048 \times 4\text{ bytes} = 8192\text{ bytes}$ float window is packetized in strict **64-byte chunks** to saturate the USB 2.0 Full-Speed endpoints.
* **Inference & Return:** The MCU buffers the stream, computes the 3 statistical features, executes `ai_network_run()`, and responds with the header `0xAA 0xAA`, class index (0–3), and softmax probability distributions.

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
│   └── plots/                                 # Generated evaluation figures
└── firmware/                                  # Embedded C STM32 Firmware Project
    └── STM32H753ZI_CWRU_Embedded_ML/
        ├── Core/                              # main.c, ringbuffer.c, extract_features()
        ├── Middlewares/                       # ST Edge AI runtime library & USB CDC stack
        ├── X-CUBE-AI/                         # Generated network C files & weights
        ├── STM32H753ZITX_FLASH.ld             # Linker script
        └── CWRU_Project.ioc                   # STM32CubeMX hardware configuration
```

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
