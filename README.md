# Dual-View Time-Series-Imaging-Driven Anomaly Detection for Industrial Control Systems
This repository provides a PyTorch implementation of 2DTSAD.([paper](https://ieeexplore.ieee.org/abstract/document/11719727)).

## Framework
<img src="https://github.com/infogroup502/2DTSAD/blob/main/img/model.png" width="850px">

## Requirements
The recommended requirements for 2DTSAD are specified as follows:
- torch==1.13.0
- numpy==1.26.4
- pandas==2.2.2
- scikit-learn==1.5.1
- matplotlib==3.9.2
- statsmodels==0.14.2
- tsfresh==0.20.3
- hurst==0.0.5
- arch==7.0.0

The dependencies can be installed by:
```bash
pip install -r requirements.txt
```

## Data
The datasets can be obtained and put into datasets/ folder in the following way:
- Our model supports anomaly detection for multivariate time series datasets.
- We provide the SKAB dataset. If you want to use your own dataset, please place your datasetfiles in the `/dataset/<dataset>/` folder, following the format `<dataset>_train.npy`, `<dataset>_test.npy`, `<dataset>_test_label.npy`.


- ## Usage
1. Install Python 3.9, PyTorch >= 1.4.0
2. Download the datasets
3. To train and evaluate 2DTSAD on a dataset, run the following command:
```bash
python main.py 
```

## BibTex Citation
```bash
@ARTICLE{11719727,
  author={Chen, Lei and Xu, Yepeng and Lu, Ming and Wang, Yalin and Zou, Ying and Peng, Jiaao},
  journal={IEEE Transactions on Automation Science and Engineering}, 
  title={Dual-View Time-Series-Imaging-Driven Anomaly Detection for Industrial Control Systems}, 
  year={2026},
  volume={23},
  number={},
  pages={17873-17891},
  keywords={Timing;Modeling;Anomaly detection;Context;Learning (artificial intelligence);Integrated circuits;Kernel;Signal detection;Convolution;Distance measurement;Time-series anomaly detection;time-series imaging;dual-view coupled design;local–global pattern discrepancy;industrial control systems (ICS)},
  doi={10.1109/TASE.2026.3739962}}

}
```
