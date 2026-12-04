#!/bin/bash
# Launch the continued pre-training run (data/continue-mix) on the RTX 2080 Ti.
# Captures the python PID into out-continue-mix-2080ti/train.pid for the monitor.
set -e
cd /home/pi/projects/nanoGPT
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup \
  /home/pi/venv_m6000/bin/python -u train.py config/train_continue_mix_2080ti.py \
  > out-continue-mix-2080ti/train.log 2>&1 < /dev/null &
pid=$!
echo $pid > out-continue-mix-2080ti/train.pid
echo "launched continued-pretrain run, python pid $pid"
