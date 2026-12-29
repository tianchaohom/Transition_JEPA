### 1. Prerequisites

Create the environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate Transition_JEPA
```

### 2. Datasets

Place the five benchmarks under `./dataset/<name>/`:

- `./dataset/PSM/`: `train.csv`, `test.csv`, `test_label.csv`
- `./dataset/MSL/`: `MSL_train.npy`, `MSL_test.npy`, `MSL_test_label.npy`
- `./dataset/SMAP/`: `SMAP_train.npy`, `SMAP_test.npy`, `SMAP_test_label.npy`
- `./dataset/SMD/`: `SMD_train.npy`, `SMD_test.npy`, `SMD_test_label.npy`
- `./dataset/SWaT/`: `swat_train2.csv` and `swat2.csv` (or `normal.csv` and `attack.csv`)

Window and horizon defaults are both 100 with patch length 20 (5 patches). The soft-codebook JEPA backbone uses 64 codes and is pre-trained with reversible affine normalization, then frozen. Window caches are generated automatically into `./data_cache/`.

### 3. Training and evaluation

Run the full protocol (five datasets, seeds 2021--2023):

```bash
bash ./scripts/run_all_anomaly_datasets.sh
```

Run a single dataset or evaluate saved readout checkpoints:

```bash
python run.py --data PSM --root_path ./dataset --seed 2021 --itr 3
python run.py --data PSM --root_path ./dataset --seed 2021 --itr 3 --is_training 0
```

Trained backbone and readout weights are stored in `./checkpoints/`, metrics in `./results/Transition_JEPA/`, and logs and CSV summaries in `./logs/`.
