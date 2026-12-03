<div align="center">

# FSDA
## Multisensor Fusion With Feature Separation and Dual Alignment for Induction Motor Fault Diagnosis Under Variable‑Speed Conditions
[![IEEE Xplore](https://img.shields.io/badge/IEEE-TIM‑2026‑0066cc.svg)](https://ieeexplore.ieee.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch‑2.0‑EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License‑MIT‑green.svg)](LICENSE)

> Official PyTorch implementation for the paper ***Multisensor Fusion With Feature Separation and Dual Alignment for Induction Motor Fault Diagnosis Under Variable‑Speed Conditions***, *IEEE Transactions on Instrumentation and Measurement, 2026*.

</div>

---

## 📋 Abstract
> Variable‑speed working conditions bring severe distribution shifts for multi‑sensor monitoring data, which degrades the performance of existing multisensor fusion fault‑diagnosis approaches.
We propose **FSDA (Feature‑Separation & Dual‑Alignment)** for cross‑domain multisensor fault diagnosis of induction motors:
1. **Feature Separation Module**: Decompose each sensor embedding into **sensor‑shared features** (common fault semantics across sensors) and **sensor‑private features** (sensor‑unique discriminative information), optimized by CLUB & InfoNCE mutual‑information constraints.
2. **FCGCL (Fault‑Category‑Guided Contrastive Learning)**: Realize inter‑sensor & intra‑sensor fault semantic alignment on shared representations.
3. **Dual‑Alignment Mechanism**: Jointly conduct cross‑sensor alignment (GAT for dynamic sensor correlation mining) and cross‑domain alignment (LMMD for local‑&‑global domain discrepancy reduction).
4. **Adaptive Decision Fusion**: Combine predictions from private‑sensor classifiers and fused‑feature classifier with confidence‑weighted fusion for final diagnosis.

Extensive cross‑domain transfer tasks are validated on three real‑world motor datasets, including constant‑speed, radial‑load and time‑varying‑speed scenarios. The proposed FSDA achieves average accuracy of **90.46%** over 18 transfer tasks, outperforming existing state‑of‑the‑art multisensor domain‑adaptation methods.

## 🧩 Framework Overview
![FSDA Framework](./fig/framework.png)

> Overall pipeline: Sensor Encoding → Feature Separation → Cross‑sensor Alignment(FCGCL + GAT) → Cross‑domain Alignment(local‑global LMMD) → Adaptive Decision Fusion.

## 📁 Repository Structure
