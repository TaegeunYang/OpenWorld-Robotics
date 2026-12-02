//
// Created by mincheul on 20. 1. 9..
//
#include <eigs/eigs_debug.h>

namespace eigs {
    EigsDebug::EigsDebug(const planning_scene::PlanningSceneConstPtr& planning_scene, int num_joint,
                         std::vector<std::string> &indices, double torso) {
        ros::NodeHandle node_handle("~");
        joint_pub_ = node_handle.advertise<sensor_msgs::JointState>("/joint_states", 10);
        display_pub_ = node_handle.advertise<moveit_msgs::DisplayTrajectory>("/move_group/display_planned_path", 1, true);
        marker_pub_ = node_handle.advertise<visualization_msgs::Marker>("/visualization_marker", 10);
        planning_scene_ = planning_scene;
        num_joints_ = num_joint;
        torso_ = torso;

//        js_.name.push_back("torso_lift_joint");
//        js_.position.push_back(torso_);
        for (int i = 0; i < num_joints_; i++){
            js_.name.push_back(indices[i]);
            js_.position.push_back(0.0);
        }

        const moveit::core::JointModelGroup* model_group = planning_scene_->getRobotModel()->getJointModelGroup("arm");
        const std::vector<std::string>& active_joint_names = model_group->getActiveJointModelNames();
        robot_traj_.joint_trajectory.joint_names = active_joint_names;

        line_list_.header.frame_id = "/base_link";
        line_list_.header.stamp = ros::Time::now();
        line_list_.ns = "torm";
        line_list_.action = visualization_msgs::Marker::ADD;
        line_list_.pose.orientation.w = 1.0;
        line_list_.id = 2;
        line_list_.type = visualization_msgs::Marker::LINE_LIST;
        line_list_.scale.x = 0.01;
        line_list_.scale.y = 0.01;
        line_list_.color.r = 1.0;
        line_list_.color.a = 0.5;
        line_list_.colors.clear();
    }

    void EigsDebug::visualizeConfiguration(std::vector<double> &conf, int s, int e) {
        int i = 0;
        for(int j = s; j < e; j++){
            js_.position[i] = conf[j];
            i++;
        }
        js_.header.stamp = ros::Time::now();
        joint_pub_.publish(js_);
        ros::Duration(0.1).sleep();
    }

    void EigsDebug::visualizeConfiguration(Eigen::VectorXd &conf, int s, int e) {
        int i = 0;
        for(int j = s; j < e; j++){
            js_.position[i] = conf(j);
            i++;
        }
        js_.header.stamp = ros::Time::now();
        joint_pub_.publish(js_);
        ros::Duration(0.1).sleep();
    }

    void EigsDebug::visualizeConfiguration(Eigen::MatrixXd &traj, int index, int s, int e) {
        int i = 0;
        for(int j = s; j < e; j++){
            js_.position[i] = traj(index, j);
            i++;
        }
        js_.header.stamp = ros::Time::now();
        joint_pub_.publish(js_);
        ros::Duration(0.1).sleep();
    }

    void EigsDebug::visualizeTrajectory(std::vector<std::vector<double>> traj) {
        display_trajectory_.trajectory.clear();
        robot_traj_.joint_trajectory.header.stamp = ros::Time::now();
        robot_traj_.joint_trajectory.points.clear();
        robot_traj_.joint_trajectory.points.resize(traj.size());

        for (uint i = 0; i < robot_traj_.joint_trajectory.points.size(); i++) {
            robot_traj_.joint_trajectory.points[i].positions.resize(traj[0].size());
            for(uint j = 0; j < traj[0].size(); j++){
                robot_traj_.joint_trajectory.points[i].positions[j] = traj[i][j];
            }
        }
        display_trajectory_.trajectory.push_back(robot_traj_);
        display_pub_.publish(display_trajectory_);
        ros::Duration(1.0).sleep();
    }

    void EigsDebug::visualizeTrajectory(Eigen::MatrixXd &traj, int s, int e) {
        display_trajectory_.trajectory.clear();
        robot_traj_.joint_trajectory.header.stamp = ros::Time::now();
        robot_traj_.joint_trajectory.points.clear();
        robot_traj_.joint_trajectory.points.resize(e-s+1);

        for (uint i = 0; i < robot_traj_.joint_trajectory.points.size(); i++) {
            robot_traj_.joint_trajectory.points[i].positions.resize(8);
            robot_traj_.joint_trajectory.points[i].positions[0] = torso_;
            Eigen::VectorXd t = traj.row(i+s);
            for(uint j = 1; j < 8; j++){
                robot_traj_.joint_trajectory.points[i].positions[j] = t(j-1);
            }
        }
        display_trajectory_.trajectory.push_back(robot_traj_);
        display_pub_.publish(display_trajectory_);
        ros::Duration(1.0).sleep();
    }

    void EigsDebug::visualizeEndEffectorPose_line(geometry_msgs::Point p1, geometry_msgs::Point p2, int color) {
        // 0: red, 1: green, 2: blue
        std_msgs::ColorRGBA lineColor;
        lineColor.a = 0.5;

        if(color == 0){
            lineColor.r = 1.0;
        }
        else if(color == 1){
            lineColor.g = 1.0;
        }
        else{
            lineColor.b = 1.0;
        }

        line_list_.points.push_back(p1);
        line_list_.colors.push_back(lineColor);

        line_list_.points.push_back(p2);
        line_list_.colors.push_back(lineColor);
    }

    void EigsDebug::publishEndEffectorPose_line(){
        for(uint i = 0; i < 10; i++){
            marker_pub_.publish(line_list_);
            ros::Duration(0.1).sleep();
        }
    }

    double EigsDebug::distanceFunction(std::vector<double> &q1, std::vector<double> &q2){
        double dist = 0.0;

        for (int i = 0; i < q1.size(); i++) {
            double dd = fabs(q1[i]-q2[i]);

            if (dd > M_PI) {
                dd = 2.0 * M_PI - dd;
            }

            dist += dd * dd;
        }

        return std::sqrt(dist);
    }

    void EigsDebug::linearInterpolation(std::vector<double> &q1, std::vector<double> &q2, std::vector<std::vector<double> > &confs, double torso, double &dist){
        double cost = distanceFunction(q1, q2);
        dist += cost;
        int num = int(cost/0.05);
        std::vector<double> theta(num_joints_);
        for (int i = 0; i < num_joints_; i++){
            double diff = (q2[i] - q1[i]);
            if(std::abs(diff) > M_PI){
                if(diff < 0){
                    diff = 2*M_PI - std::abs(diff);
                }
                else{
                    diff = 2*M_PI - std::abs(diff);
                    diff = -diff;
                }
            }
            theta[i] = diff / num;
        }
        for (int i = 0; i < num; i++) {
            std::vector<double> conf;
//            conf.push_back(torso);
            for (int j = 0; j < num_joints_; j++){
                conf.push_back(q1[j] + (i) * theta[j]);
            }
            confs.push_back(conf);
        }
    }
}

