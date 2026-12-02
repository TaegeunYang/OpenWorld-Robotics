#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
{
echo "[$(date +%F_%H:%M:%S)]"
echo "==================================================================================="
echo "                     2nd stage w/ 8-ch planar microphone array                     "
echo
echo " Goal of 2nd stage: Performance degradation < 30% (30% of 6.1625 deg = 1.8487 deg)"
echo " => The result (MAE of DoA) should be less than 8.011 degree"
echo "==================================================================================="
echo
python -u MicPairTraining_test_DOA.py
} | tee -a logs/stage2_results.txt
