# UGRNet

This repository contains the essential code for UGRNet, a lightweight hyperspectral domain generalization model with uncertainty-gated relation modeling and source perturbation consistency.

## Files

- `main.py`: training and evaluation entry point
- `UGRNet.py`: model definition
- `train_test.py`: training and testing loops
- `datasets_operations.py`: dataset loading and patch sampling
- `losses.py`: consistency loss
- `utils.py`: data preprocessing and utility functions

## Installation

```bash
pip install -r requirements.txt
```

`thop` is optional and is only used for model complexity reporting.

## Dataset Layout

Place datasets under `datasets/` with the following structure when using the default loaders:

```text
datasets/Houston/Houston13.mat
datasets/Houston/Houston13_7gt.mat
datasets/Houston/Houston18.mat
datasets/Houston/Houston18_7gt.mat
datasets/Pavia/paviaU.mat
datasets/Pavia/paviaU_7gt.mat
datasets/Pavia/paviaC.mat
datasets/Pavia/paviaC_7gt.mat
datasets/Hyrank/Dioni.mat
datasets/Hyrank/Dioni_gt_out68.mat
datasets/Hyrank/Loukia.mat
datasets/Hyrank/Loukia_gt_out68.mat
```

## Example

```bash
python main.py --dataset_name Houston --source_data Houston13.mat --source_label Houston13_7gt.mat --target_data Houston18.mat --target_label Houston18_7gt.mat --num_epoch 100 --early_stop_patience 30
```

```bash
python main.py --dataset_name Pavia --source_data paviaU.mat --source_label paviaU_7gt.mat --target_data paviaC.mat --target_label paviaC_7gt.mat --num_epoch 100 --early_stop_patience 30
```

## Default Main Settings

- `patch_size`: 12
- `batch_size`: 256
- `seed`: 555
- `lr`: 0.01
- `training_sample_ratio`: 0.8
- `graph_depth`: 2
- `band_groups`: 16
- `stem_ch`: 8
- `stage_ch`: 24
- `token_dim`: 24
- `relation_dim`: 8
- `perturb_scale_range`: 0.1
- `perturb_noise_std`: 0.02
