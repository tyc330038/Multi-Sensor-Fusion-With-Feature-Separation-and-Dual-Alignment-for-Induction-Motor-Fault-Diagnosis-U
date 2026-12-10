###  FSDA_TIM2026
🚀 [Paper FSDA](https://doi.org/10.1109/TIM.2026.3712935) published in [IEEE Transactions on Instrumentation and Measurement (TIM)](https://ieee-ims.org/publication/ieee-tim), 2026.

The code for FSDA (Feature Separation and Dual Alignment).

This code takes Task B7 of the BJTU-RAO dataset specified in this paper as a specific example.

Due to file size limitations, the complete dataset for Task B7 has been uploaded to Google Drive. If you need to download it, please access the link below:

https://drive.google.com/file/d/10fsv3KNOECtGSux2gAHuHf6UfRj30xAX/view?usp=drive_link

Please unzip the downloaded `BJTU_DATA.zip` file, place the entire extracted `BJTU_DATA` folder under the path `FSDA/DATA`, and then run `main.py` to start model training.

---

## 📄 Paper Overview

### Multisensor Fusion With Feature Separation and Dual Alignment for Induction Motor Fault Diagnosis Under Variable-Speed Conditions

![IEEE TIM](https://img.shields.io/badge/IEEE%20TIM-2026-blue) ![Method](https://img.shields.io/badge/Method-FSDA-orange) ![Dataset](https://img.shields.io/badge/Dataset-BJTU--RAO-green)

**Abstract**

This paper proposes a multisensor fusion framework, termed **FSDA (Feature Separation and Dual Alignment)**, for induction motor fault diagnosis under variable-speed conditions. By explicitly separating sensor-shared and sensor-private features and introducing cross-sensor and cross-domain alignment strategies, FSDA effectively exploits complementary fault information from heterogeneous sensors and improves diagnostic performance across varying operating conditions.

**Main Contributions**

- **Feature Separation:** Disentangles sensor-shared and sensor-private representations to capture common and modality-specific fault information.
- **Fault Category-Guided Contrastive Learning (FCGCL):** Establishes intersensor and intrasensor semantic alignment to improve intraclass compactness and interclass separability.
- **Dual Alignment:** Aligns sensor-shared and sensor-private features across domains, while reducing domain discrepancies at both local and global sensor levels.
- **Decision Fusion:** Integrates predictions from sensor-private classifiers and the sensor-fused classifier to achieve reliable fault diagnosis.

**Publication Information**

- **Journal:** IEEE Transactions on Instrumentation and Measurement
- **Year:** 2026
- **DOI:** [10.1109/TIM.2026.3712935](https://doi.org/10.1109/TIM.2026.3712935)

If you find this work useful, please consider citing our paper.

---

## 📝 Citation

If you find our work or this repository useful in your research,
please consider citing the following paper:

Y. Tang, H.-S. Zhang, H. Liu, and J. Hong, 
"Multisensor Fusion With Feature Separation and Dual Alignment 
for Induction Motor Fault Diagnosis Under Variable-Speed Conditions," 
IEEE Transactions on Instrumentation and Measurement, 
vol. 75, pp. 1–16, 2026, Art. no. 3519516, 
doi: 10.1109/TIM.2026.3712935.

**BibTeX**

```bibtex
@article{Tang2026FSDA,
  author  = {Tang, Yicong and Zhang, He-Sheng and Liu, Hengzhi and Hong, Jianfeng},
  title   = {Multisensor Fusion With Feature Separation and Dual Alignment for Induction Motor Fault Diagnosis Under Variable-Speed Conditions},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  year    = {2026},
  volume  = {75},
  pages   = {1--16},
  doi     = {10.1109/TIM.2026.3712935}
}
```
