# ⚡ IR-Drop Prediction — Summary Report

## 1. Project Overview
This project demonstrates a deep-learning-based approach to predict **IR-drop** in integrated circuits using a **U-Net model**.  
Traditional IR-drop signoff tools like Cadence Voltus are accurate but slow.  
The goal of this project is to provide a **faster, AI-driven approximation** that can assist in early design evaluation.

---

## 2. Dataset Summary
Each training sample contains four `.npy` feature maps:

| File Name                | Description                                   | Shape |
|--------------------------|-----------------------------------------------|-------|
| input_power_grid.npy     | Metal strength / resistance distribution      | 64×64 |
| input_cell_density.npy   | Standard cell placement density               | 64×64 |
| input_switching.npy      | Switching activity (dynamic current demand)   | 64×64 |
| labels_ir_drop.npy       | Ground truth IR-drop heatmap                 | 64×64 |

All maps are normalized to 0–1 and used as pixel-wise features.

---

## 3. IR-Drop Theory (Simplified)
IR-drop occurs because current flowing through a resistive power grid causes voltage loss.

### Ohm's Law  
IR_drop = I × R

yaml
Copy code

### Industry Solver Equation  
Commercial tools solve:
∇ · (σ ∇V) = –J

yaml
Copy code
Where:
- V = voltage
- σ = metal conductivity
- J = current density

---

## 4. Synthetic Ground Truth
Ground truth IR-drop was generated using:

IR_drop = (Switching × CellDensity) / PowerGrid

yaml
Copy code

Followed by:
- Gaussian smoothing  
- Normalization  

This produces realistic IR-drop patterns, including hotspots.

---

## 5. Model Architecture (U-Net)
The U-Net model consists of:
- Encoder (feature extraction)  
- Bottleneck layer  
- Decoder (upsampling)  
- Skip connections  

UNet is ideal for **pixel-wise prediction** tasks like IR-drop.

---

## 6. Training Configuration

| Parameter     | Value |
|---------------|--------|
| Loss          | MSE    |
| Optimizer     | Adam   |
| Learning Rate | 1e-3   |
| Epochs        | 30     |
| Batch Size    | 16     |

---

## 7. Evaluation Results

| Metric | Value |
|--------|--------|
| **Validation MSE** | ~0.00049 |
| **PSNR** | ~33.36 dB |
| **Hotspot Detection** | Accurate |

The model accurately predicts IR-drop heatmaps including dynamic hotspots and voltage gradients.

---

## 8. Streamlit Application
The application supports:

- Uploading `.npy` maps  
- Auto-loading dataset samples  
- Visualizing input maps  
- Viewing predicted IR-drop  
- Comparing with ground truth  
- Downloading summary reports  

Designed for easy demonstration and practical testing.

---

## 9. Conclusion
This project delivers a **fast and accurate** IR-drop prediction system that can significantly accelerate early-stage VLSI design analysis.  
The combination of UNet + Streamlit provides an effective platform for demonstration and evaluation.

---

## 10. Author
**Ritesh**  