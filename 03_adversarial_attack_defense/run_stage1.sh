#!/bin/bash
# Stage 1 : robustness on CIFAR-10 under FGSM / PGD-20 / PGD-100 / C&W (Linf only).
# The full 10,000-image test set is evaluated.
set -o pipefail
mkdir -p logs

CURRENT_TIME=$(date "+%Y-%m-%d %H:%M:%S")
echo "Time: $CURRENT_TIME"
python test.py --stage 1 --dataset cifar10 --device 0 --bs 500 --save_images 2>&1 | tee logs/stage1.log

# Expected (CIFAR-10, 10000 images, Linf only; ~27 min on one RTX 5080):
#   Clean: 86.69%  |  FGSM: 61.18%  PGD-20: 54.74%  PGD-100: 53.48%  C&W: 53.46%
#   Linf ensemble (= Union): 51.70%
