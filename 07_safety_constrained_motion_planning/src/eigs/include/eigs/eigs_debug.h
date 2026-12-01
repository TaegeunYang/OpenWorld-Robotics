//
// Created by mincheul on 20. 1. 9..
//

#ifndef EIGS_EIGS_DEBUG_H
#define EIGS_EIGS_DEBUG_H

#include <ros/ros.h>
#include <sensor_msgs/JointState.h>
#include <visualization_msgs/Marker.h>
#include <moveit_msgs/DisplayTrajectory.h>
#include <moveit_msgs/PlanningScene.h>
#include <moveit/planning_scene/planning_scene.h>

namespace eigs
{
    class EigsDebug
    {
    public:
        EigsDebug(const planning_scene::PlanningSceneConstPtr& planning_scene, int num_joint,
                  std::vector<std::string> &indices, double torso);
        virtual ~EigsDebug(){};

        void visualizeConfiguration(std::vector<double> &conf, int s, int e);
        void visualizeConfiguration(Eigen::VectorXd &conf, int s, int e);
        void visualizeConfiguration(Eigen::MatrixXd &traj, int index, int s, int e);
        void visualizeTrajectory(std::vector<std::vector<double> > traj);
        void visualizeTrajectory(Eigen::MatrixXd &traj, int s, int e);

        void visualizeEndEffectorPose_line(geometry_msgs::Point p1, geometry_msgs::Point p2, int color);
        void publishEndEffectorPose_line();
        void linearInterpolation(std::vector<double> &q1, std::vector<double> &q2, std::vector<std::vector<double> > &confs, double torso, double &dist);
        double distanceFunction(std::vector<double> &q1, std::vector<double> &q2);
    private:
        int num_joints_;
        double torso_;

        sensor_msgs::JointState js_;
        ros::Publisher joint_pub_;
        ros::Publisher display_pub_;
        ros::Publisher marker_pub_;

        moveit_msgs::DisplayTrajectory display_trajectory_;
        moveit_msgs::RobotTrajectory robot_traj_;

        planning_scene::PlanningSceneConstPtr planning_scene_;
        visualization_msgs::Marker line_list_;
    };
}

#endif //TORM_TORM_DEBUG_H
