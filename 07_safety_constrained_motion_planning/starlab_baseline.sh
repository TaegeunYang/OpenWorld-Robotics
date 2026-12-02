# run to get data $./starlab_baseline.sh

catkin_make
source devel/setup.bash

#  ----- Problem setup -----
EIGS_PLANNING_TIME=300
HELLO_START_CONF_IDX=7
SQUARE_START_CONF_IDX=2

# ----- Run baseline algorithm -----
# Hello problem
echo "$(date)"
/root/catkin_ws/devel/lib/eigs/main 5 0 0 fetch $HELLO_START_CONF_IDX $EIGS_PLANNING_TIME
/root/catkin_ws/devel/lib/torm/STARLAB_evaluation hello eigs $EIGS_PLANNING_TIME $HELLO_START_CONF_IDX
echo "[INFO] EIGS's planning for hello problem has been done!"
echo "$(date)"
echo "[INFO] Wait 30 sec."
sleep 30

# Square problem
echo "$(date)"
/root/catkin_ws/devel/lib/eigs/main 1 1 0 fetch $SQUARE_START_CONF_IDX $EIGS_PLANNING_TIME
/root/catkin_ws/devel/lib/torm/STARLAB_evaluation square eigs $EIGS_PLANNING_TIME $SQUARE_START_CONF_IDX
echo "[INFO] EIGS's planning for square problem has been done!"
echo "$(date)"