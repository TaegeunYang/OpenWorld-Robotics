/* Author: Mincheul Kang */

#include <ros/ros.h>
#include <boost/scope_exit.hpp>
#include <boost/date_time.hpp>
#include <cstdlib>

// ompl
#include <ompl/geometric/SimpleSetup.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/geometric/planners/prm/ConnectionStrategy.h>
#include <ompl/datastructures/NearestNeighbors.h>
#include <ompl/base/goals/GoalStates.h>

// MoveIt!
#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/planning_interface/planning_interface.h>
#include <moveit/planning_scene/planning_scene.h>
#include <moveit/kinematic_constraints/utils.h>
#include <moveit_msgs/DisplayTrajectory.h>
#include <moveit_msgs/PlanningScene.h>
//#include <moveit_visual_tools/moveit_visual_tools.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/collision_distance_field/collision_world_hybrid.h>
#include <moveit/collision_distance_field/collision_detector_allocator_hybrid.h>
#include <moveit/robot_state/conversions.h>

// kinematics
#include <trac_ik/trac_ik.hpp>
#include <kdl/chainiksolverpos_nr_jl.hpp>
#include <kdl_conversions/kdl_msg.h>

// tf
#include <tf/tf.h>
#include <tf/transform_listener.h>
#include <eigen_conversions/eigen_msg.h>

// eigs
#include <eigs/StateSpaces.h>
#include <eigs/Scene.h>
#include <eigs/eigs_planner.h>
#include <eigs/eigs_debug.h>
#include <eigs/eigs_ik_solver.h>
#include <eigs/traj_evaluator.h>

void path_write(std::string file_name,
                std::vector<std::vector<double>>& joint_traj){
    std::fstream fs;
    fs.open(file_name.append(".csv").c_str(), std::ios::out);
    if(fs.is_open()){
        for(int i=0; i<joint_traj.size() ;i++){
            for(int j=0; j<joint_traj[0].size(); j++){
                fs << joint_traj[i][j];
                if(j==joint_traj[0].size()-1){
                    fs << "\n";
                }else{
                    fs << ",";
                }
            }
        }
        fs.close();
    }else{
        std::cout << strerror(errno) << '\n';
        exit(0);
    }
}

std::vector<std::string> split(std::string str, char delimiter) {
    std::vector<std::string> internal;
    std::stringstream ss(str);
    std::string temp;

    while (getline(ss, temp, delimiter)) {
        internal.push_back(temp);
    }

    return internal;
}

static inline std::vector<double> split_f(std::string str, char delimiter) {
    std::vector<double> internal;
    std::stringstream ss(str);
    std::string temp;

    while (getline(ss, temp, delimiter)) {
        internal.push_back(std::atof(temp.c_str()));
    }

    return internal;
}


void set_obstacles(std::vector<moveit_msgs::CollisionObject> & collision_objects, const std::string scene){
    // square
    if(scene == "1"){
        // Add the first table where the cube will originally be kept.
        collision_objects[0].id = "table";
        collision_objects[0].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[0].primitives.resize(1);
        collision_objects[0].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[0].primitives[0].dimensions.resize(3);
        collision_objects[0].primitives[0].dimensions[0] = 0.70;
        collision_objects[0].primitives[0].dimensions[1] = 1.40;
        collision_objects[0].primitives[0].dimensions[2] = 0.72;

        /* Define the pose of the table. */
        collision_objects[0].primitive_poses.resize(1);
        collision_objects[0].primitive_poses[0].position.x = 0.75;
        collision_objects[0].primitive_poses[0].position.y = 0.0;
        collision_objects[0].primitive_poses[0].position.z = 0.36;
        // END_SUB_TUTORIAL
        collision_objects[0].operation = collision_objects[0].ADD;

        // Add the first table where the cube will originally be kept.
        collision_objects[1].id = "obs1";
        collision_objects[1].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[1].primitives.resize(1);
        collision_objects[1].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[1].primitives[0].dimensions.resize(3);
        collision_objects[1].primitives[0].dimensions[0] = 0.23;
        collision_objects[1].primitives[0].dimensions[1] = 0.23;
        collision_objects[1].primitives[0].dimensions[2] = 0.1;

        /* Define the pose of the table. */
        collision_objects[1].primitive_poses.resize(1);
        collision_objects[1].primitive_poses[0].position.x = 0.05;
        collision_objects[1].primitive_poses[0].position.y = 0.0;
        collision_objects[1].primitive_poses[0].position.z = 1.05;
        // END_SUB_TUTORIAL
        collision_objects[1].operation = collision_objects[0].REMOVE;

        // Add the first table where the cube will originally be kept.
        collision_objects[2].id = "head";
        collision_objects[2].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[2].primitives.resize(1);
        collision_objects[2].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[2].primitives[0].dimensions.resize(3);
        collision_objects[2].primitives[0].dimensions[0] = 0.23;
        collision_objects[2].primitives[0].dimensions[1] = 0.23;
        collision_objects[2].primitives[0].dimensions[2] = 0.1;

        /* Define the pose of the table. */
        collision_objects[2].primitive_poses.resize(1);
        collision_objects[2].primitive_poses[0].position.x = 0.05;
        collision_objects[2].primitive_poses[0].position.y = 0.0;
        collision_objects[2].primitive_poses[0].position.z = 1.05;
        // END_SUB_TUTORIAL
        collision_objects[2].operation = collision_objects[0].ADD;
    }
        // s
    else if(scene == "3"){
        // Add the first table where the cube will originally be kept.
        collision_objects[0].id = "table";
        collision_objects[0].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[0].primitives.resize(1);
        collision_objects[0].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[0].primitives[0].dimensions.resize(3);
        collision_objects[0].primitives[0].dimensions[0] = 0.70;
        collision_objects[0].primitives[0].dimensions[1] = 1.40;
        collision_objects[0].primitives[0].dimensions[2] = 0.72;

        /* Define the pose of the table. */
        collision_objects[0].primitive_poses.resize(1);
        collision_objects[0].primitive_poses[0].position.x = 0.75;
        collision_objects[0].primitive_poses[0].position.y = 0.0;
        collision_objects[0].primitive_poses[0].position.z = 0.36;
        // END_SUB_TUTORIAL
        collision_objects[0].operation = collision_objects[0].ADD;

        // Add the first table where the cube will originally be kept.
        collision_objects[1].id = "obs1";
        collision_objects[1].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[1].primitives.resize(1);
        collision_objects[1].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[1].primitives[0].dimensions.resize(3);
        collision_objects[1].primitives[0].dimensions[0] = 0.3;
        collision_objects[1].primitives[0].dimensions[1] = 0.055;
        collision_objects[1].primitives[0].dimensions[2] = 0.215;

        /* Define the pose of the table. */
        collision_objects[1].primitive_poses.resize(1);
        collision_objects[1].primitive_poses[0].position.x = 0.55;
        collision_objects[1].primitive_poses[0].position.y = -0.155;
        collision_objects[1].primitive_poses[0].position.z = 0.8275;
        // END_SUB_TUTORIAL
        collision_objects[1].operation = collision_objects[0].ADD;

        // Add the first table where the cube will originally be kept.
        collision_objects[2].id = "head";
        collision_objects[2].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[2].primitives.resize(1);
        collision_objects[2].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[2].primitives[0].dimensions.resize(3);
        collision_objects[2].primitives[0].dimensions[0] = 0.23;
        collision_objects[2].primitives[0].dimensions[1] = 0.23;
        collision_objects[2].primitives[0].dimensions[2] = 0.1;

        /* Define the pose of the table. */
        collision_objects[2].primitive_poses.resize(1);
        collision_objects[2].primitive_poses[0].position.x = 0.05;
        collision_objects[2].primitive_poses[0].position.y = 0.0;
        collision_objects[2].primitive_poses[0].position.z = 1.25;
        // END_SUB_TUTORIAL
        collision_objects[2].operation = collision_objects[0].ADD;
    }
    else{
        // Add the first table where the cube will originally be kept.
        collision_objects[0].id = "table";
        collision_objects[0].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[0].primitives.resize(1);
        collision_objects[0].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[0].primitives[0].dimensions.resize(3);
        collision_objects[0].primitives[0].dimensions[0] = 0.70;
        collision_objects[0].primitives[0].dimensions[1] = 1.40;
        collision_objects[0].primitives[0].dimensions[2] = 0.72;

        /* Define the pose of the table. */
        collision_objects[0].primitive_poses.resize(1);
        collision_objects[0].primitive_poses[0].position.x = 0.75;
        collision_objects[0].primitive_poses[0].position.y = 0.0;
        collision_objects[0].primitive_poses[0].position.z = 0.36;
        // END_SUB_TUTORIAL
        collision_objects[0].operation = collision_objects[0].REMOVE;

        // Add the first table where the cube will originally be kept.
        collision_objects[1].id = "obs1";
        collision_objects[1].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[1].primitives.resize(1);
        collision_objects[1].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[1].primitives[0].dimensions.resize(3);
        collision_objects[1].primitives[0].dimensions[0] = 0.3;
        collision_objects[1].primitives[0].dimensions[1] = 0.055;
        collision_objects[1].primitives[0].dimensions[2] = 0.215;

        /* Define the pose of the table. */
        collision_objects[1].primitive_poses.resize(1);
        collision_objects[1].primitive_poses[0].position.x = 0.55;
        collision_objects[1].primitive_poses[0].position.y = -0.155;
        collision_objects[1].primitive_poses[0].position.z = 0.8275;
        // END_SUB_TUTORIAL
        collision_objects[1].operation = collision_objects[0].REMOVE;

        // Add the first table where the cube will originally be kept.
        collision_objects[2].id = "head";
        collision_objects[2].header.frame_id = "/base_link";

        /* Define the primitive and its dimensions. */
        collision_objects[2].primitives.resize(1);
        collision_objects[2].primitives[0].type = collision_objects[0].primitives[0].BOX;
        collision_objects[2].primitives[0].dimensions.resize(3);
        collision_objects[2].primitives[0].dimensions[0] = 0.23;
        collision_objects[2].primitives[0].dimensions[1] = 0.23;
        collision_objects[2].primitives[0].dimensions[2] = 0.1;

        /* Define the pose of the table. */
        collision_objects[2].primitive_poses.resize(1);
        collision_objects[2].primitive_poses[0].position.x = 0.05;
        collision_objects[2].primitive_poses[0].position.y = 0.0;
        collision_objects[2].primitive_poses[0].position.z = 1.05;
        // END_SUB_TUTORIAL
        collision_objects[2].operation = collision_objects[0].ADD;
    }
}

void set_obstacles_self(std::vector<moveit_msgs::CollisionObject> & collision_objects){
    // Add the first table where the cube will originally be kept.
    collision_objects[0].id = "table";
    collision_objects[0].header.frame_id = "/base_link";

    /* Define the primitive and its dimensions. */
    collision_objects[0].primitives.resize(1);
    collision_objects[0].primitives[0].type = collision_objects[0].primitives[0].BOX;
    collision_objects[0].primitives[0].dimensions.resize(3);
    collision_objects[0].primitives[0].dimensions[0] = 0.70;
    collision_objects[0].primitives[0].dimensions[1] = 1.40;
    collision_objects[0].primitives[0].dimensions[2] = 0.72;

    /* Define the pose of the table. */
    collision_objects[0].primitive_poses.resize(1);
    collision_objects[0].primitive_poses[0].position.x = 0.75;
    collision_objects[0].primitive_poses[0].position.y = 0.0;
    collision_objects[0].primitive_poses[0].position.z = 0.36;
    // END_SUB_TUTORIAL
    collision_objects[0].operation = collision_objects[0].REMOVE;

    // Add the first table where the cube will originally be kept.
    collision_objects[1].id = "obs1";
    collision_objects[1].header.frame_id = "/base_link";

    /* Define the primitive and its dimensions. */
    collision_objects[1].primitives.resize(1);
    collision_objects[1].primitives[0].type = collision_objects[0].primitives[0].BOX;
    collision_objects[1].primitives[0].dimensions.resize(3);
    collision_objects[1].primitives[0].dimensions[0] = 0.3;
    collision_objects[1].primitives[0].dimensions[1] = 0.055;
    collision_objects[1].primitives[0].dimensions[2] = 0.215;

    /* Define the pose of the table. */
    collision_objects[1].primitive_poses.resize(1);
    collision_objects[1].primitive_poses[0].position.x = 0.55;
    collision_objects[1].primitive_poses[0].position.y = -0.155;
    collision_objects[1].primitive_poses[0].position.z = 0.8275;
    // END_SUB_TUTORIAL
    collision_objects[1].operation = collision_objects[0].REMOVE;

    // Add the first table where the cube will originally be kept.
    collision_objects[2].id = "head";
    collision_objects[2].header.frame_id = "/base_link";

    /* Define the primitive and its dimensions. */
    collision_objects[2].primitives.resize(1);
    collision_objects[2].primitives[0].type = collision_objects[0].primitives[0].BOX;
    collision_objects[2].primitives[0].dimensions.resize(3);
    collision_objects[2].primitives[0].dimensions[0] = 0.23;
    collision_objects[2].primitives[0].dimensions[1] = 0.23;
    collision_objects[2].primitives[0].dimensions[2] = 0.1;

    /* Define the pose of the table. */
    collision_objects[2].primitive_poses.resize(1);
    collision_objects[2].primitive_poses[0].position.x = 0.05;
    collision_objects[2].primitive_poses[0].position.y = 0.0;
    collision_objects[2].primitive_poses[0].position.z = 1.05;
    // END_SUB_TUTORIAL
    collision_objects[2].operation = collision_objects[0].ADD;
}

std::ifstream get_scene_information(std::vector<double> &pos, const std::string scene){
    std::string path = ros::package::getPath("eigs");

    std::cout << path << std::endl;

    std::ifstream inFile;
    if(scene == "1"){
        inFile.open(path + "/src/data/input/square");
        pos[0] = 1.1; // 1.075;
        pos[1] = 0.0;
        pos[2] = 0.66;
    }
    else if(scene == "2"){
        inFile.open(path + "/src/data/input/iros");
        pos[0] = 0.80; // 0.65; 0.80; //
        pos[1] = 0.35; // 0.30; 0.30; //
        pos[2] = 0.25; // 0.40; 0.30; //
    }
    else if(scene == "3"){
        inFile.open(path + "/src/data/input/s");
        pos[0] = 1.0; // 0.73;// 0.0;
        pos[1] = 0.3; // 0.35;// -0.5;
        pos[2] = 0.55; // 0.2;// -0.2;
    }
    else if(scene == "4"){
        inFile.open(path + "/src/data/input/rot_yz");
        pos[0] = 0.8;
        pos[1] = 0.0;
        pos[2] = 0.35;
    }
    else if(scene == "5"){
        inFile.open(path + "/src/data/input/hello");
        pos[0] = 0.80; // 0.65; 0.80; //
        pos[1] = 0.45; // 0.30; 0.30; //
        pos[2] = 0.25; // 0.40; 0.30; //
    }
    return inFile;
}

void set_start_configuration(KDL::JntArray &q, const std::string scene, int sconf_idx){
//    if(scene == "1"){
//        q(0) =  0.0272933;
//        q(1) = -0.0157441;
//        q(2) =   0.075843;
//        q(3) =  -0.858345;
//        q(4) =     3.1045;
//        q(5) =  -0.872314;
//        q(6) =  3.0895853;
//    }
//    else if(scene == "3"){
//        q(0) = 0.143862; //0.670883;
//        q(1) = 0.136422; //0.270675;
//        q(2) =  2.33988; //-2.72211;
//        q(3) =  1.18912; //1.21649;
//        q(4) =  2.92978; //2.42479;
//        q(5) =   1.2063; //0.824778;
//        q(6) = 0.889016; //6.3527;
//    }
    std::string f_name;
    if(scene == "5") {
        f_name = std::string("/root/catkin_ws/src/eigs/src/data/start_conf/") + "hello_config.csv";
    }else if(scene == "4") {
        f_name = std::string("/root/catkin_ws/src/eigs/src/data/start_conf/") + "rotation_config.csv";
    }else if(scene == "1") {
        f_name = std::string("/root/catkin_ws/src/eigs/src/data/start_conf/") + "square_config.csv";
    }else{
        std::cout << "[ERROR] need to set the start configuration file." << std::endl;
        std::exit(0);
    }
    std::cout << "[INFO] sconf_idx: " << sconf_idx << std::endl;

    std::ifstream ifs(f_name);
    if (ifs.is_open()) {
        std::string line;
        for (int i = 0; i <= sconf_idx; i++) {
            getline(ifs, line);
        }
        std::vector<double> start_config_ = split_f(line, ',');
        for(int j = 0; j < 7; j++){
            q(j) = start_config_[j];
            std::cout << start_config_[j] << std::endl;
        }
    }
}

// 1 1 0 fetch (problem: square)
// 5 0 0 fetch (problem: hello)
// 4 0 0 fetch (problem: rotation)
int main(int argc, char** argv) {
    for (int i = 0; i < argc; i++){
        std::cout << argv[i] << " ";
    }
    std::cout << std::endl;

    ros::init(argc, argv, "eigs");
    ros::AsyncSpinner spinner(1);
    spinner.start();
    ros::NodeHandle node_handle("~");

    // 1: square
    // 2: icra
    // 3: s
    // 4: rotation
    std::string scene_ = "4";
    std::string obs_ = "0"; // 0: no obs, 1: obs
    std::string sconf_ = "0"; // 0: fixed, 1: changed
    std::string robot_ = "fetch"; // "fetch" or "hubo"
    std::string sconf_idx_ = "0";
    std::string planning_time_ = "50";
    double torso_ = 0.2;

    if(argc > 1){
        scene_ = argv[1];
        obs_ = argv[2];
        sconf_ = argv[3];
        robot_ = argv[4];
        sconf_idx_ = argv[5];
        planning_time_ = argv[6];
    }
    if(scene_ != "3"){
        torso_ = 0.0;
    }

    double planning_time_limits = std::atof(planning_time_.c_str());

    //// Please set your group in moveit!.
    const std::string PLANNING_GROUP = "arm";
    robot_model_loader::RobotModelLoader robot_model_loader("robot_description");
    robot_model::RobotModelPtr robot_model = robot_model_loader.getModel();
    robot_state::RobotStatePtr robot_state(new robot_state::RobotState(robot_model));
    const robot_state::JointModelGroup* joint_model_group = robot_state->getJointModelGroup(PLANNING_GROUP);
    planning_scene::PlanningScenePtr planning_scene(new planning_scene::PlanningScene(robot_model));

    if(scene_ == "3" && robot_ == "fetch"){
        robot_state::RobotState state2 = planning_scene->getCurrentStateNonConst();
        std::vector<double> vv(8, 0.0);
        vv[0] = torso_;
        state2.setJointGroupPositions("arm_with_torso", vv);
        planning_scene->setCurrentState(state2);
    }

    std::vector<std::string> indices = joint_model_group->getActiveJointModelNames();
    moveit::planning_interface::PlanningSceneInterface planning_scene_interface_;

    // reset the planning scene.
    std::map<std::string, moveit_msgs::CollisionObject> co_map = planning_scene_interface_.getObjects();
    std::vector<moveit_msgs::CollisionObject> v_co;
    for(auto& kv : co_map){
        kv.second.operation = kv.second.REMOVE;
        planning_scene->processCollisionObjectMsg(kv.second);
        v_co.push_back(kv.second);
    }
    planning_scene_interface_.applyCollisionObjects(v_co);

    //// obstacle
    std::vector<moveit_msgs::CollisionObject> collision_objects;
    collision_objects.resize(5);

    if(obs_ == "1") {
        set_obstacles(collision_objects, scene_);
    }
    else {
        set_obstacles_self(collision_objects);
    }
    planning_scene_interface_.applyCollisionObjects(collision_objects);
    std::map<std::string, moveit_msgs::CollisionObject> collision_objects_map = planning_scene_interface_.getObjects();
    for(auto& kv : collision_objects_map){
        planning_scene->processCollisionObjectMsg(kv.second);
    }

    collision_detection::CollisionDetectorAllocatorPtr hybrid_cd(collision_detection::CollisionDetectorAllocatorHybrid::create());
    // create a writable planning scene
    planning_scene->setActiveCollisionDetector(hybrid_cd, true);

    //// Set the IK solver
    EigsIKSolver iksolver_(PLANNING_GROUP, planning_scene);
    eigs::EigsDebug debug_(planning_scene, iksolver_.getDoF(), indices, torso_);

    KDL::JntArray q_c(iksolver_.getDoF());
    KDL::JntArray q_t(iksolver_.getDoF());
    std::cout << "iksolver_.getDoF(): " << iksolver_.getDoF() << std::endl;

    for (uint j = 0; j < iksolver_.getDoF(); j++) {
        q_c(j) = 0.0;
        q_t(j) = 0.0;
    }

    //// Set the reference path
    // make a motion
    // read file
    // initial end_effector_pose
    std::vector<double> pos;
    pos.resize(3);
    std::ifstream inFile = get_scene_information(pos, scene_);

    std::string str;
    KDL::Frame end_effector_pose;

    std::vector<std::vector<double> > input_poss;
    std::vector<std::vector<double> > input_rots;
    std::vector<int> gradients;
    while(std::getline(inFile, str, '\n')){
        std::vector<std::string> tokens;
        tokens = split(str, ';');
        if(tokens[0] == "1.00"){
            gradients.push_back(input_poss.size());
        }
        std::vector<double> tt;
        std::vector<double> tr;
        tt = split_f(tokens[1], ',');
        tr = split_f(tokens[2], ',');
        input_poss.push_back(tt);
        input_rots.push_back(tr);
    }
    inFile.close();

    iksolver_.fkSolver(q_c, end_effector_pose);

    end_effector_pose.p.data[0] = pos[0];
    end_effector_pose.p.data[1] = pos[1];
    end_effector_pose.p.data[2] = pos[2];

    uint num_motion = input_poss.size();
    std::vector<KDL::Frame> endPoses;
    for (uint i = 0; i < num_motion; i++){
        KDL::Frame p = end_effector_pose;
        p.p.data[0] += input_poss[i][0];
        p.p.data[1] += input_poss[i][1];
        p.p.data[2] += input_poss[i][2];

        tf::Quaternion q(input_rots[i][1], input_rots[i][2], input_rots[i][3], input_rots[i][0]);
        tf::Matrix3x3 m(q);
        double roll, pitch, yaw;
        m.getRPY(roll, pitch, yaw);

        p.M.DoRotX(roll);
        p.M.DoRotY(pitch);
        p.M.DoRotZ(yaw);

        endPoses.push_back(p);
    }

    for(uint i = 0; i < endPoses.size()-1; i++){
        geometry_msgs::Point p1;
        p1.x = endPoses[i].p.data[0] - 0.06; // 0.18
        p1.y = endPoses[i].p.data[1];
        p1.z = endPoses[i].p.data[2] + 0.39 + torso_;

        geometry_msgs::Point p2;
        p2.x = endPoses[i+1].p.data[0] - 0.06; // 0.18
        p2.y = endPoses[i+1].p.data[1];
        p2.z = endPoses[i+1].p.data[2] + 0.39 + torso_;

        debug_.visualizeEndEffectorPose_line(p1, p2, 0);
    }
    debug_.publishEndEffectorPose_line();

    //// Please set your start configuration and predefined configuration.
    int rc = iksolver_.ikSolverCollFree(endPoses[0], q_t);
    if(!rc){
        std::cout << "Fails the solving inverse kinematics for the start end-effector pose." << std::endl;
    }

    if(sconf_ == "0"){
        set_start_configuration(q_t, scene_, std::atoi(sconf_idx_.c_str()));
    }

    for(int i = 0; i < iksolver_.getDoF(); i++){
        if(q_t(i) > M_PI){
            q_t(i) -= 2*M_PI;
        }
        else if(q_t(i) < -M_PI){
            q_t(i) += 2*M_PI;
        }
    }

    // moveit planning scene
    ScenePtr scene(new Scene(planning_scene, "world"));
//    scene->addCollisionObjects();
//    scene->updateCollisionScene();

    // state space
    ompl::base::StateSpacePtr state_space;
    std::string collisionCheckGroup;
    robot_model::JointBoundsVector joint_bounds;
    joint_bounds = joint_model_group->getActiveJointModelsBounds();
    unsigned int num_dof = (unsigned int)joint_bounds.size();
    collisionCheckGroup = PLANNING_GROUP;
    std::cout << "[INFO] num_dof: " << num_dof << std::endl;

    ompl::base::RealVectorBounds bounds(num_dof);

    for (std::size_t i = 0; i < joint_bounds.size(); ++i) {
        const robot_model::JointModel::Bounds& b = *joint_bounds[i];
        bounds.setLow(i, b[0].min_position_);
        bounds.setHigh(i, b[0].max_position_);
    }

    bool start_flag = false;
    if(sconf_ == "1"){
        start_flag = true;
    }

    //// ompl
    state_space.reset(new ompl::base::RealVectorStateSpace(num_dof));
    state_space->as<ompl::base::RealVectorStateSpace>()->setBounds(bounds);
    state_space->setup();

    // simple setup
    ompl::geometric::SimpleSetupPtr simple_setup;
    simple_setup.reset(new ompl::geometric::SimpleSetup(state_space));

    // state validity checker
    StateValidityCheckerPtr validity_checker;
    validity_checker.reset(new StateValidityChecker(simple_setup->getSpaceInformation(), planning_scene, PLANNING_GROUP, collisionCheckGroup));
    simple_setup->setStateValidityChecker(std::static_pointer_cast<ompl::base::StateValidityChecker>(validity_checker));

    typedef ompl::base::ScopedState<ompl::base::StateSpace> ScopedState;

    // set initial state
    ScopedState q_start(state_space);
    for (size_t i = 0; i < num_dof; i++) {
        q_start[i] = q_t(i);
    }
    simple_setup->addStartState(q_start);


    // set goal state
    ScopedState q_goal(state_space);
    for (size_t i = 0; i < num_dof; i++) {
        q_goal[i] = 0.1; // trash_value
    }
    simple_setup->setGoalState(q_goal);
    simple_setup->setStartAndGoalStates(q_start, q_goal);

    std::cout << "Start to solve the problem." << std::endl;
    // set planner
    double solving_time = 0.0;
    ros::WallTime wt = ros::WallTime::now();

    std::vector<double> traj_log, time_log;
    simple_setup->setPlanner(ompl::base::PlannerPtr(new ompl::geometric::Eigs(simple_setup->getSpaceInformation(), iksolver_, endPoses, planning_time_limits, start_flag, traj_log, time_log)));
    simple_setup->solve(ompl::base::timedPlannerTerminationCondition(planning_time_limits + 1.0));

    solving_time = (ros::WallTime::now() - wt).toSec();
    std::cout << "- solving_time: " << solving_time << std::endl;

//    std::ofstream output;
//    if(scene_ == "1"){
//        output.open("/home/mincheul/catkin_ws/src/eigs/src/data/output/ours_square.txt", std::ios::out);
//    }
//    else if(scene_ == "2"){
//        output.open("/home/mincheul/catkin_ws/src/eigs/src/data/output/ours_icra.txt", std::ios::out);
//    }
//    else if(scene_ == "3"){
//        output.open("/home/mincheul/catkin_ws/src/eigs/src/data/output/s.txt", std::ios::out);
//    }
//    else if(scene_ == "4"){
//        output.open("/home/mincheul/catkin_ws/src/eigs/src/data/output/rotation.txt", std::ios::out);
//    }
//        output.precision(17);

    std::vector<std::vector<double>> joint_confs;
    KDL::Frame end_effector_pose2;
    double dist = 0.0;
    if (simple_setup->haveSolutionPath()) {
        ompl::geometric::PathGeometric &p = simple_setup->getSolutionPath();

        // get trajectory
        std::vector<std::vector<double> > points;
        for(uint i = 0; i < p.getStateCount(); i++){
            ompl::base::RealVectorStateSpace::StateType *rstate1 = static_cast<ompl::base::RealVectorStateSpace::StateType*>(p.getState(i));

            std::vector<double> conf1;
//            conf1.push_back(torso_);
            for (uint j = 0; j < num_dof; j++){
                conf1.push_back(rstate1->values[j]);
            }
            points.push_back(conf1);
        }

        for(uint i = 0; i < points.size()-1; i++){
            debug_.linearInterpolation(points[i], points[i+1], joint_confs, torso_, dist);
        }

//        std::cout << "Points size: " << points.size() <<std::endl;
//        for(uint i = 0; i < points.size()-1; i++){
//            if (i != points.size()-2){
//                debug_.linearInterpolation(points[i], points[i+1], joint_confs, torso_, gap-1);
//            }else{
//                debug_.linearInterpolation(points[i], points[i+1], joint_confs, torso_, (int(endPoses.size())%gap)-1);
//            }
//            std::cout << joint_confs.size() << std::endl;
//        }
//        joint_confs.push_back(points[points.size()-1]);
//        std::cout << joint_confs.size() << std::endl;

        std::string f_name;
        if(scene_ == "5") {
            f_name = std::string("/data/STARLAB/eigs/") + planning_time_ + "-" + "hello" + "-" + sconf_idx_;
        }else if(scene_ == "4") {
            f_name = std::string("/data/STARLAB/eigs/") + planning_time_ + "-" + "rotation" + "-" + sconf_idx_;
        }else if(scene_ == "1") {
            f_name = std::string("/data/STARLAB/eigs/") + planning_time_ + "-" + "square" + "-" + sconf_idx_;
        }
        path_write(f_name, joint_confs);

        // visualize trajectory and end-effector line
        debug_.visualizeTrajectory(joint_confs);

        for(uint i = 0; i < joint_confs.size(); i++){
            for (uint j = 0; j < num_dof; j++){
                q_c(j) = joint_confs[i][j];
            }
            iksolver_.fkSolver(q_c, end_effector_pose2);
            if(i != 0){
                geometry_msgs::Point p1;
                p1.x = end_effector_pose.p.data[0] - 0.06; // 0.18
                p1.y = end_effector_pose.p.data[1];
                p1.z = end_effector_pose.p.data[2] + 0.39 + torso_;

                geometry_msgs::Point p2;
                p2.x = end_effector_pose2.p.data[0] - 0.06; // 0.18
                p2.y = end_effector_pose2.p.data[1];
                p2.z = end_effector_pose2.p.data[2] + 0.39 + torso_;

                debug_.visualizeEndEffectorPose_line(p1, p2, 2);
            }
            iksolver_.fkSolver(q_c, end_effector_pose);
        }
        debug_.publishEndEffectorPose_line();
    }else{
        std::cout << "[INFO] fail to find a solution..." << std::endl;
    }

    return 0;
}
