#!/bin/bash

#SBATCH --time=6:00:00          
#SBATCH --account=deep_learning
#SBATCH --job-name=batch_test
#SBATCH --output=slurm-test-%j.out
#SBATCH --partition=gpu
#SBATCH --gpus=1080ti:1         


. /etc/profile.d/modules.sh
module add cuda/12.9
. ~/venv_torch/bin/activate

echo "========================================"
echo "Batch Test Job Started at: $(date)"
echo "Running on node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "========================================"

nvidia-smi
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"


python3 batch_test.py \
  --config test_config1.json \
  --output_dir batch_test_results \
  --min_length 1 \
  --max_length 60 \
  --num_samples 100 \
  --train_max 10

RETURN_CODE=$?
echo "========================================"
echo "Batch Test Job Finished at: $(date)"
echo "Exit Code: $RETURN_CODE"
echo "========================================"