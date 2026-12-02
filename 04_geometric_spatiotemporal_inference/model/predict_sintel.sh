#!/bin/bash

python predict_sintel.py --model raft.pth \
--path ../benchmark_dataset/sintel_benchmark/ground-truth/ \
--result_path ../benchmark_dataset/sintel_benchmark/result/
