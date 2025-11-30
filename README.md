<h1 align="center">⚡ IR-Drop Prediction Using Deep Learning</h1>

<p align="center">
  <b>UNet-based IR-Drop Estimation • VLSI • EDA • Power Integrity</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Framework-PyTorch-orange?logo=pytorch"/>
  <img src="https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit"/>
  <img src="https://img.shields.io/badge/Model-UNet-blue"/>
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen"/>
</p>

---

## 📌 Overview

IR-drop is one of the most critical problems in **physical chip design**, affecting performance, timing, and functional correctness.  
Traditional tools like **Cadence Voltus** and **Ansys RedHawk** are accurate but slow.

This project provides a **fast, AI-based IR-drop predictor** that uses:

- 🔹 UNet deep learning model  
- 🔹 3 input `.npy` maps (PG, Density, Switching)  
- 🔹 A fully interactive **Streamlit App**  
- 🔹 Real-time IR-drop visualization  

---

# 📂 Project Structure

├── src/
│ ├── model.py
│ ├── dataset_loader.py
│ ├── train.py
│ ├── evaluate.py
│ └── checkpoints/
│ └── best_unet.pth
│
├── ui/
│ └── app.py
│
├── reports/
│ ├── IR_Drop_Full_Report.pdf
│
├── dataset/
│ ├── input_power_grid/
│ ├── input_cell_density/
│ ├── input_switching/
│ └── labels_ir_drop/
│
└── README.md


---

# 📦 Dataset Description (Premium)

Each sample contains the following `.npy` files:

| File | Description | Type | Shape |
|------|-------------|------|--------|
| `input_power_grid.npy` | Power grid resistance/width map | Float | 64×64 |
| `input_cell_density.npy` | Standard cell density map | Float | 64×64 |
| `input_switching.npy` | Cell toggle activity (dynamic power) | Float | 64×64 |
| `labels_ir_drop.npy` | Ground truth IR-Drop | Float | 64×64 |

---

# 🧮 IR-Drop Theory (EDA Level)

## **Ohm's Law**

IR_drop = I × R


## **Signoff Solver Equation (Finite Element)**
∇ · (σ ∇V) = –J


Where:  
- **σ** = metal conductivity  
- **V** = voltage distribution  
- **J** = current density  

This PDE is solved internally by commercial tools like **Voltus**.

---

# 🧬 Model Architecture (UNet)

Input (3×64×64)
↓
[ Encoder Block 1 ]
↓
[ Encoder Block 2 ]
↓
[ Encoder Block 3 ]
↓
Bottleneck
↓
[ Decoder Block 1 ] ← Skip
↓
[ Decoder Block 2 ] ← Skip
↓
[ Decoder Block 3 ] ← Skip
↓
Output (1×64×64 IR-Drop Map)


---

# 🧠 Key Features

### ✔ Real-time IR-drop prediction  
### ✔ Full Streamlit UI  
### ✔ Auto-load dataset samples  
### ✔ Ground truth + diff heatmap  
### ✔ Summary Report  
### ✔ Hotspot detection  
### ✔ Professional PDF report included  

---

# 🖥️ Streamlit App Demo

> Upload 3 `.npy` maps OR auto-load sample.


Power Grid →
Cell Density → UNet Model → IR-Drop Prediction
Switching →



### Run the app:

```bash
cd ui
streamlit run app.py


Result 
| Metric                | Value              |
| --------------------- | ------------------ |
| **MSE**               | 0.00049            |
| **PSNR**              | 33.36 dB           |
| **Hotspot Detection** | Accurate           |
| **Difference Map**    | Low residual error |


Training Details
Optimizer : Adam
LR        : 1e-3
Loss      : MSE
Epochs    : 30
Batch Size: 16


Synthetic Ground Truth Formula
IR_drop = (Switching × CellDensity) / PowerGrid


Then smoothened using Gaussian filter and normalized 0–1.

Installation
git clone 
cd project_folder


Reports Included

✔ Full PDF Report
✔ Summary Report

🧑‍💻 Author
Ritesh
