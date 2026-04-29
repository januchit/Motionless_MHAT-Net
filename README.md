# MHAT-Net: Motionless Activity Recognition

**Multi-Scale Hybrid Attention Temporal Network for Motionless Activity Using Smartphone Inertial Sensors**

> S. Mekruksavanich and A. Jitpattanakul, *Technologies*, 2026.

## Overview

MHAT-Net is a deep learning framework for recognizing **stationary/motionless activities** (Driving, Sleeping, Watching TV) from smartphone inertial sensor data. It combines:

- **Multi-branch CNN** with kernel sizes 3, 5, 7 + Channel Attention for multi-scale spatial feature extraction
- **Parallel BiGRU + Transformer Encoder** for joint short-range and long-range temporal modeling
- **Attention-driven fusion** to adaptively weight the two temporal branches

## Results (5-Fold Cross-Validation)

| Sensor        | Accuracy         | F1-Score         |
|---------------|-----------------|-----------------|
| Accelerometer | 97.42% ± 4.69%  | 97.40% ± 4.74%  |
| Gyroscope     | 92.31% ± 0.31%  | 92.42% ± 0.31%  |

## Notebooks

| Notebook | Sensor |
|----------|--------|
| [MHAT_Net_Accelerometer.ipynb](MHAT_Net_Accelerometer.ipynb) | Accelerometer |
| [MHAT_Net_Gyroscope.ipynb](MHAT_Net_Gyroscope.ipynb) | Gyroscope |

Open in Google Colab: click the notebook → **Open in Colab** button.

## Dataset

Download the dataset from Mendeley Data:  
**https://data.mendeley.com/datasets/3dc7n482rt/3**

After downloading, extract it to your Google Drive and set `DATA_PATH` in the notebook's Configuration cell to point to the `Dataset/` folder.

Expected folder structure:
```
Dataset/
  driving/
    1/
      accelerometer.txt
      gyroscope.txt
      data.json
  sleeping/
  watching_tv/
```

## Requirements

All dependencies are pre-installed in Google Colab (TensorFlow, scikit-learn, NumPy, pandas, Matplotlib, Seaborn).
