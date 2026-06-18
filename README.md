# HomoSeg: A Weak-Label-Guided Semi-Supervised Framework for Tumor Microenvironment Segmentation

<!-- ## Pipeline

**I. Homogeneity Driven Data Reformulation**
```
Stage 1: Superpixel Generation (create_ssn.py)
    ↓
Stage 2: Superpixel-based CutMix Synthesis (create_fake.py)
```

**II. Weak-Label Guided Semi-Supervised Framework**
```
Stage 3: Teacher Model Pre-training (pre_training.py)
```

**III. Distillation for Boundary Refinement**
```
Stage 4: Student Model Training via Offline Distillation (pseudo_training.py)
``` -->

## Installation

```bash
conda env create -f environment.yaml
conda activate HomoSeg
```

## Datasets

This project supports two histopathology datasets:

| Dataset | Classes | Download |
|---------|---------|----------|
| **LUAD-HistoSeg** | TE, NEC, LYM, TAS | [Google Drive](https://drive.google.com/drive/folders/1E3Yei3Or3xJXukHIybZAgochxfn6FJpr) |
| **BCSS-WSSS** | TUM, STR, LYM, NEC | [Google Drive](https://drive.google.com/drive/folders/1iS2Z0DsbACqGp7m6VDJbAcgzeXNEFr77) |

Organize your dataset as follows:

```
datasets/
├── LUAD-HistoSeg/
│   ├── train/
│   │   ├── 1031280-2300-27920-[1 0 0 1].png
│   │   └── ...
│   ├── val/
│   │   ├── img/
│   │   └── mask/
│   └── test/
│       ├── img/
│       └── mask/
└── BCSS-WSSS/
    └── ...
```

## Checkpoints

Experimental model weights corresponding to the results reported in the paper: [Google Drive](https://drive.google.com/drive/folders/1eSvOcwMm3h4gckEaEYtotF7Ub6FVA_vb)

## Usage

### I. Homogeneity Driven Data Reformulation

**1.1 Superpixel Generation**

```bash
python create_ssn.py \
    --image_dir /path/to/datasets \
    --dataset LUAD-HistoSeg \
    --model_weights checkpoints/ssn.pth
```

**1.2 Superpixel-based CutMix Synthesis**

```bash
python create_fake.py \
    --image_dir /path/to/datasets \
    --dataset LUAD-HistoSeg
```

### II. Weak-Label Guided Semi-Supervised Framework

**2.1 Teacher Model Pre-training**

```bash
python teacher_training.py --config config/teacher_luad.yml
```

### III. Distillation for Boundary Refinement

**3.1 Student Model Training**

```bash
python student_training.py \
    --config config/student_luad.yml \
    --pre_log_dir logs/luad/pre_train/
```


## Citation

```bibtex
@inproceedings{zhao2026homoseg,
  title={HomoSeg: A Weak-Label-Guided Semi-Supervised Framework for Tumor Microenvironment Segmentation},
  author={Zhao, Haoyun and Ni, Jun and Zhan, Yibing and Qi, Chongchong and Zhu, Yuhe and Tao, Dapeng},
  booktitle={International Conference on Medical Image Computing and Computer-Assisted Intervention},
  year={2026},
  organization={Springer}
}
```

## Acknowledgements

- [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models_pytorch)
- [Superpixel Sampling Network](https://github.com/NVlabs/ssn_superpixels)
- [MLPS](https://github.com/ChuHan89/WSSS-Tissue)
