#!/bin/bash

#SBATCH --time=8:59:00
#SBATCH --account=deep_learning
#SBATCH --job-name=addition
#SBATCH --output=slurm-%j.out
#SBATCH --gpus=1080ti:1

. /etc/profile.d/modules.sh
module add cuda/12.9
. ~/venv_torch/bin/activate

nvidia-smi
python3 train.py \
  --exp_name APE_2D_run_01 \
  --n_layer 2 \
  --n_embd 256 \
  --n_head 2 \
  --learning_rate 5e-4 \
  --batch_size 256 \
  --max_iters 15000 \
  --steps_per_epoch 1000 \
  --max_train_digits 10 \
  --curriculum_start 3 \
  --val_step 3 \
  --max_val_digits 30 \
  --num_workers 2 \
  --pos_emb_type learned

