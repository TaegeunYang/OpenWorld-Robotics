import os
os.environ["NO_AT_BRIDGE"] = "1"
import sys
import numpy as np
import csv
import matplotlib
import matplotlib.pyplot as plt

print("=================== RESULT ===================")
base_dir = "/data/STARLAB"
planning_time = ["300", "300"]
plot_horizon = float(eval(planning_time[1])) # [s]
benchmark_names = ["hello", "square"] # , "square"
conf_idx = [[7], [2]]

def load_traj_data_path(algo_name, planning_time, bk_name, conf_idx):
    algo_files = [f_name for f_name in os.listdir(os.path.join(base_dir, algo_name))
                if "result" in f_name
                and f_name.split("-")[1] == planning_time
                and eval(f_name.split("-")[-1].split(".")[0]) in conf_idx
                and f_name.split("-")[-2] == bk_name]

    algo_trajs = []
    for f_name in algo_files:
        if bk_name in f_name:
            algo_trajs.append(f_name)
    # print(f"[{algo_name}] Benchmark: {bk_name}, # of data: {len(algo_trajs)}")
    return algo_trajs

baseline = "eigs"
baseline_hello_data_path = load_traj_data_path(baseline, planning_time[0], "hello", conf_idx[0])
baseline_square_data_path = load_traj_data_path(baseline, planning_time[0], "square", conf_idx[1])
baseline_data_path = [baseline_hello_data_path, baseline_square_data_path]

algo = "pirl_rl"
algo_hello_data_path = load_traj_data_path(algo, planning_time[1], "hello", conf_idx[0])
algo_square_data_path = load_traj_data_path(algo, planning_time[1], "square", conf_idx[1])
algo_data_path = [algo_hello_data_path, algo_square_data_path]


# print(f"baseline_data_path: {baseline_data_path}")
# print(f"algo_data_path: {algo_data_path}")

common_data_suffix = []
for i, bk_name in enumerate(benchmark_names):
    b_set = set([f_name.split("-",2)[-1] for f_name in baseline_data_path[i]])
    a_set = set([f_name.split("-",2)[-1] for f_name in algo_data_path[i]])
    common_set = set.intersection(b_set, a_set)
    common_data_suffix.append(list(common_set))
    # print(f"[COMMON] Benchmark: {bk_name}, # of data: {len(common_set)}")
# print(common_data_suffix)
if len(common_data_suffix) == 0:
    # print(f"[ERROR] no data. eigs: {baseline_data_path}, {algo}: {algo_data_path}")
    exit()

print("-- Load log data: eigs(baseline), pirl_rl(ours)")
rot_factor = 0.17
sm_factor = 0.0
dt = 0.001
result_data = []
for i, bk_name in enumerate(benchmark_names):
    algos_data = []
    for j, algo_ in enumerate([baseline, algo]):
        algo_data = []
        for d_suffix in common_data_suffix[i]:
            if algo_ == "eigs":
                data_path = os.path.join(base_dir, algo_, "result-" + planning_time[j] + "-" + d_suffix)
                csv_data = np.loadtxt(data_path, delimiter=',')
                data = csv_data[0] + rot_factor * csv_data[1] + sm_factor * csv_data[2]
                algo_data.append(data)
                print(data_path)
            else:
                data_path = os.path.join(base_dir, algo_, "result-" + planning_time[j] + "-" + d_suffix)
                with open(data_path, 'r') as f:
                    csv_data = list(csv.reader(f, delimiter=","))
                    csv_data = np.array(csv_data[1:], dtype=np.double)
                    posision_costs = csv_data[:, 1]
                    rot_costs = csv_data[:, 2]
                    vel_costs = csv_data[:, 3]
                    log_times = csv_data[:, -1]
                print(data_path)
                time_ax = np.arange(dt, plot_horizon + dt, dt)
                time_idx = [0]
                out_of_range = False
                for t in log_times:
                    t_idx = np.argmax(time_ax > t)
                    if t == 0:
                        continue
                    else:
                        if t_idx >= 0 and t <= float(planning_time[1]):
                            time_idx.append(t_idx)
                        else:
                            if not out_of_range:
                                time_idx.append(-1)
                                out_of_range = True
                            else:
                                break

                Position_costlist = np.zeros_like(time_ax, dtype=np.double) * np.nan
                Rot_costlist = np.zeros_like(time_ax, dtype=np.double) * np.nan
                Vel_costlist = np.zeros_like(time_ax, dtype=np.double) * np.nan

                for it in range(len(time_idx)-1):
                    Position_costlist[time_idx[it]:time_idx[it+1]] = posision_costs[it]
                    Rot_costlist[time_idx[it]:time_idx[it+1]] = rot_costs[it]
                    Vel_costlist[time_idx[it]:time_idx[it+1]] = vel_costs[it]
                Position_costlist[time_idx[len(time_idx)-1]:] = posision_costs[it]
                Rot_costlist[time_idx[len(time_idx)-1]:] = rot_costs[it]
                Vel_costlist[time_idx[len(time_idx)-1]:] = vel_costs[it]
                data = np.nansum(np.concatenate((Position_costlist[np.newaxis,:], rot_factor*Rot_costlist[np.newaxis,:], sm_factor*Vel_costlist[np.newaxis,:]), axis=0), axis=0)
                algo_data.append(data)
        algos_data.append(algo_data)
    result_data.append(algos_data)
print()
total_rate = []
for i, bk_name in enumerate(benchmark_names):
    cross_times = []
    last_costs = []
    for j in range(len(result_data[i][0])):
        # try:
        
            # if first_idx == 0:
            #     continue
        # except:
        #     continue
            # first_idx = len(result_data[i][1][j])-1
        try:
            first_idx = np.where(result_data[i][1][j]<result_data[i][0][j])[0][0]
            first_time = time_ax[first_idx]
            cross_times.append(first_time)
            last_costs.append(result_data[i][1][j][-1])
            print(f"- EIGS returned a solution with {result_data[i][0][j]} cost (E) for {float(planning_time[0])} sec planning time budget\n- OURS took {first_time} sec (T) to reach the E value")
        except:
            pass
        plt.figure()
        plt.plot(time_ax[-1], result_data[i][0][j], marker='s', markersize=4)
        plt.plot(time_ax, result_data[i][1][j], marker='.', markersize=1)
        plt.title(f"Benchmark: {bk_name}")
    cross_times_mean = np.array(cross_times, dtype=np.double).mean()
    print(f"-> Acceleration rate of '{bk_name}' problem (300/T): {float(planning_time[0])/cross_times_mean} ratio")
    total_rate.append(float(planning_time[0])/cross_times_mean)
    print()
print(f"--> [Result] Avg. Rate: {np.array(total_rate).mean()}\n")
# plt.show()

        # print(f"[{bk_name} result] Avg. Rate: {float(planning_time[0])/cross_times_mean} \n([{baseline}] cost: {np.array(result_data[i][0]).mean()} with planning time: {float(planning_time[0])} \n| [{algo}] time to reach: {cross_times_mean}, last cost: {np.array(last_costs, dtype=np.double).mean()})\n")
    # print(f"({baseline} cost: {base_cost} with planning time: {float(planning_time[0])} | {algo} time to reach: {time_ax[first_idx]})")
    
    # print(base_cost_vals)
    # print(algo_cost_vals)

# for i, bk_name in enumerate(benchmark_names):
#     for j in range(len(result_data[i][0])):

# algos = ["torm65", "torm100", "pirl_bc", "pirl_rl"]
# testing_planning_time = "50"

# for root, dirs, files in os.walk('/data/STARLAB', topdown=False):
#     import ipdb
#     ipdb.set_trace()
#     #  for file in files:
#         # with open(os.path.join(root, file), "r") as auto:
