# run to get data $./starlab_ours.sh

catkin_make
source devel/setup.bash

#  ----- Problem setup -----
OUR_PLANNING_TIME=300
HELLO_START_CONF_IDX=7
SQUARE_START_CONF_IDX=2

# ----- Run our algorithm (name: pirl_rl) -----
# Hello problem
echo "$(date)"
/root/catkin_ws/devel/lib/torm/torm_main hello pirl_rl fix $HELLO_START_CONF_IDX false false false 1 true $OUR_PLANNING_TIME
echo "[INFO] Ours planning for hello problem has been done!"
echo "$(date)"
echo "[INFO] Wait 30 sec."
sleep 30

# Square problem
echo "$(date)"
/root/catkin_ws/devel/lib/torm/torm_main square pirl_rl fix $SQUARE_START_CONF_IDX false false false 1 true $OUR_PLANNING_TIME
echo "[INFO] Ours planning for square problem has been done!"
echo "$(date)"
