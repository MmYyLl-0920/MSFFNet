Overview
MSFFNet is a lightweight semantic segmentation model designed for defect segmentation tasks in industrial visual inspection. It integrates multi-scale frequency-spatial feature modulation and a dual-attention collaboration mechanism, demonstrating excellent performance in complex texture and noisy environments such as steel cage welds and cracks.

Key Features

Multi-scale Frequency-Spatial Fusion Module (BOM): Adaptively integrates frequency-domain and spatial-domain features through band optimization modulation, enhancing contextual information perception.

Dual-Attention Collaboration Module (CPAM): Combines channel attention and positional attention to jointly optimize semantic channel and spatial structure representation.

Progressive Feature Fusion Strategy (FBM): Sequentially integrates multi-scale features to improve discriminative ability for fine structures.

Lightweight Design: Based on the MobileNet backbone, suitable for edge deployment and real-time detection.

Experimental Results
On the self-built steel cage weld dataset and multiple public crack datasets, MSFFNet achieves:

mIoU: 89.6%

Dice: 88.3%

Precision: 97.1%
Quick Start
Environment Dependencies

Python 3.8+

PyTorch 1.9+

NVIDIA GPU (recommended)
git clone [repository-link]
cd MSFFNet
pip install -r requirements.txt
python train.py --config configs/msffnet.yaml
Citation
If you use this model or code, please cite our paper:
J. Yan, Y. Miao, G. Hua. MSFFNet: A Segmentation Model with Multi-scale Frequency-Spatial Modulation and Dual-Attention Collaboration. 2025.
Dataset and Code

Dataset: Steel cage weld dataset (self-built) + Public crack datasets (CrackForest, DeepCrack)

Code and pre-trained models: Open-sourced and available via DOI or project link.

License
This project is licensed under the MIT License.
