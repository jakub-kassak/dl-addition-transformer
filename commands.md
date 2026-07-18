# Commands

## Upload code to cluster
```bash
rsync -avzu --exclude-from='.rsync-exclude' . cluster:addition-transformer/
```

## Train on cluster
```bash
sbatch configs/submit_train.sh
```

## Download artifacts
```bash
rsync -avzu cluster:addition-transformer/logs/ logs/ && rsync -avzu cluster:addition-transformer/experiments/ experiments/
```

## Run a script locally (package not installed)
```bash
PYTHONPATH=src python scripts/train.py --help
```