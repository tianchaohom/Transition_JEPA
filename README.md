### 1. Prerequisites

Create the environment from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate Trasition_JEPA
```

### 2. Datasets

Place the five benchmarks under `./dataset/<name>/`:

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

Trained backbone and readout weights are stored in `./checkpoints/`, metrics in `./results/Trasition_JEPA/`, and logs and CSV summaries in `./logs/`.
