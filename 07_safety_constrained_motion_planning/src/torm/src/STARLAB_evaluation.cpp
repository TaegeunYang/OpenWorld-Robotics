//* Author: Mincheul Kang */

#include <ros/ros.h>
#include <torm/torm_parameters.h>
#include <torm/torm_ik_solver.h>
#include <torm/torm_debug.h>
#include <torm/torm_problem.h>
#include <torm/torm_optimizer.h>
#include <torm/torm_trajectory.h>
#include <torm/torm_utils.h>
#include <torm/traj_evaluator.h>

// MoveIt!
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/planning_interface/planning_interface.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit_msgs/AttachedCollisionObject.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/robot_state/conversions.h>

#include <kdl/chainiksolverpos_nr_jl.hpp>
#include <visualization_msgs/Marker.h>
#include <eigen_conversions/eigen_kdl.h>

#include <torm/pirl_interpolator.h>

void save_result_data(std::string file_name, std::vector<double>& data){
    std::fstream fs;
    fs.open(file_name.append(".csv").c_str(), std::ios::out);
    if(fs.is_open()){
        for(int i=0; i<data.size() ;i++){
            fs << data[i];
            if(i==data.size()-1){
                fs << "\n";
            }else{
                fs << ",";
            }
        }
        fs.close();
    }else{
        std::cout << strerror(errno) << '\n';
        exit(0);
    }
}

void calc_statistics(std::vector<double>& v, double& mean, double& stdev){
    double sum = std::accumulate(v.begin(), v.end(), 0.0);
    mean = sum / v.size();

    double sq_sum = std::inner_product(v.begin(), v.end(), v.begin(), 0.0);
    stdev = std::sqrt(sq_sum / v.size() - mean * mean);
}

template<typename rtype>
static inline void split(std::string str, char delimiter, std::vector<rtype>& result) {
    std::stringstream ss(str);
    std::string temp;

    while (getline(ss, temp, delimiter)) {
        result.push_back((rtype)(std::atof(temp.c_str())));
    }
}

void read_traj( std::string file_name, Eigen::MatrixXd& traj_mat){
    std::fstream fs;
    std::vector<std::vector<double>> traj;
    std::string f_name;
    f_name = file_name;
    fs.open(f_name.append(".csv"), std::ios::in);
    if(fs.is_open()) {
        std::string line;
        while (fs >> line) {
            std::vector<double> data;
            data.reserve(7);
            split<double>(line, ',', data);
            traj.push_back(data);
        }
        fs.close();

        traj_mat.resize(traj.size(), traj[0].size());
        for (int i = 0; i < traj.size(); i++) {
            for (int j = 0; j < traj[0].size(); j++) {
                traj_mat(i, j) = traj[i][j];
            }
        }
    }else{
        std::cout << strerror(errno) << '\n';
        exit(0);
    }
}

void initParameters(torm::TormParameters &params_, int endPose_size, bool debug_visual){
    if (debug_visual){
        params_.planning_time_limit_ = 50.0;
    }else{
        params_.planning_time_limit_ = 50.0;
    }

    // === increment objective function weights ===
    params_.smoothness_update_weight_ = 30.0/endPose_size;
    params_.obstacle_update_weight_ = 1.0;
    params_.learning_rate_ = 0.01; // only affect feasible increments terms...

    params_.jacobian_update_weight_ = 1.0;

    // === cost weights === (pose err vs col err) when generate new traj of TORM
    params_.pose_cost_weight_ = 1.0;
    params_.collision_cost_weight_ = 0.05;

    params_.rotation_scale_factor_ = 0.17;

    params_.smoothness_cost_velocity_ = 1.0;
    params_.smoothness_cost_acceleration_ = 0.0;
    params_.smoothness_cost_jerk_ = 0.0;
    params_.ridge_factor_ = 0.0;
    params_.use_pseudo_inverse_ = true;
    params_.pseudo_inverse_ridge_factor_ = 1e-4;
    params_.joint_update_limit_ = 0.17; // 10 deg
    params_.min_clearence_ = 0.001;
    params_.singularity_lower_bound_ = 0.005; // fetch arm

    params_.use_stochastic_descent_ = true;
    params_.use_velocity_check_ = true;
    params_.use_singularity_check_ = false;
    params_.use_collision_check_ = true;

    if(debug_visual){
        params_.exploration_iter_ = 10; // 2 stage gradient iters
    }else{
        params_.exploration_iter_ = 100; // 2 stage gradient iters
    }
    params_.traj_generation_iter_ = 100; // # of Ik candidates
    params_.time_duration_ = 0.1;
}

// [1] problem [2] method [3] planning time [4] s_idx
int main(int argc, char** argv) {
    ros::init(argc, argv, "torm");
    ros::NodeHandle node_handle("~");

    robot_model_loader::RobotModelLoader robot_model_loader("robot_description");
    robot_model::RobotModelPtr robot_model = robot_model_loader.getModel();
    robot_state::RobotStatePtr robot_state(new robot_state::RobotState(robot_model));
    planning_scene::PlanningScenePtr planning_scene(new planning_scene::PlanningScene(robot_model));
    moveit::planning_interface::PlanningSceneInterface planning_scene_interface_;

    torm::TormProblem prob(argv[1], "fetch", planning_scene);

    const std::string PLANNING_GROUP = prob.getPlanningGroup();
    const robot_state::JointModelGroup *joint_model_group = robot_state->getJointModelGroup(PLANNING_GROUP);
    std::vector<std::string> indices = joint_model_group->getActiveJointModelNames();
    robot_model::JointBoundsVector joint_bounds;
    joint_bounds = joint_model_group->getActiveJointModelsBounds();
    unsigned int num_dof = (unsigned int)joint_bounds.size();
    std::vector<double> vel_limit;
    vel_limit.reserve(num_dof);
    for(uint i = 0; i < joint_bounds.size(); i++){
        vel_limit.push_back(joint_bounds[i][0][0].max_velocity_);
    }
    torm::TormIKSolver iksolver(PLANNING_GROUP, planning_scene, prob.getBaseLink(), prob.getTipLink());

    std::vector<KDL::Frame> targetPoses = prob.getTargetPoses(); // [0]: start pose (matching with start conf)
    torm::TormDebugPtr debug = std::make_shared<torm::TormDebug>(planning_scene, prob.getPlanningGroup(), prob.getFixedFrame(), prob.getBaseLink(), iksolver);

//    std::vector<double> buf_cost_pos, buf_cost_position, buf_cost_rot, buf_cost_vel, buf_cost_acc, buf_cost_jerk;

//    for (int s_idx=0; s_idx < 10; s_idx++){

    std::string traj_file_name = std::string("/data/STARLAB/") + argv[2] + "/" + argv[3] + "-" + argv[1] + "-" + argv[4];
    std::string result_file_name = std::string("/data/STARLAB/") + argv[2] + "/" + "result-" + argv[3] + "-" + argv[1] + "-" + argv[4];
    std::cout << traj_file_name << std::endl;

    Eigen::MatrixXd trajectory;
    read_traj(traj_file_name, trajectory);

    // trajectory evaluator
    traj_evaluator evaluator(targetPoses, trajectory, {2, 4, 6}, 0.1, iksolver, vel_limit);
    double cost_position, cost_rot, cost_vel, cost_acc, cost_jerk;
    evaluator.getCost(cost_position, cost_rot, cost_vel, cost_acc, cost_jerk);

    std::vector<double> result_buf{cost_position, cost_rot, cost_vel, cost_acc, cost_jerk};
    save_result_data(result_file_name, result_buf);
    debug->show(targetPoses, trajectory, 1, 2, 0);

//        double cost_pos = cost_position + 0.17 * cost_rot;
//        std::cout << "[" << argv[2] << "] cost_pos: " << cost_pos  << std::endl;
//        std::cout << cost_position << ", " << cost_rot << " | " << cost_vel << ", " << cost_acc << ", " << cost_jerk << std::endl;
//        buf_cost_pos.push_back(cost_pos);
//        buf_cost_position.push_back(cost_position);
//        buf_cost_rot.push_back(cost_rot);
//        buf_cost_vel.push_back(cost_vel);
//        buf_cost_acc.push_back(cost_acc);
//        buf_cost_jerk.push_back(cost_jerk);
//    }

//    double cost_pos_mean, cost_pos_stdev;
//    calc_statistics(buf_cost_pos, cost_pos_mean, cost_pos_stdev);
//    std::cout << "[Result] avg pos cost: " << cost_pos_mean << "(" << cost_pos_stdev << ")" << std::endl;
//
//    double cost_vel_mean, cost_vel_stdev;
//    calc_statistics(buf_cost_vel, cost_vel_mean, cost_vel_stdev);
//    std::cout << "[Result] avg vel cost: " << cost_vel_mean << "(" << cost_vel_stdev << ")" << std::endl;
//
//    std::cout << "[Result] cost (0.001 factor): " << cost_pos_mean + 0.001 * cost_vel_mean << std::endl;

    return 0;
}