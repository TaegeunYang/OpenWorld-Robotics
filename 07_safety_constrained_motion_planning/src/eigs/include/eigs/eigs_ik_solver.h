//
// Created by mincheul on 19. 7. 9.
//

#ifndef EIGS_IK_SOLVER_H
#define EIGS_IK_SOLVER_H

#include <kdl/chainiksolverpos_nr_jl.hpp>
#include <trac_ik/trac_ik.hpp>
#include <moveit/planning_scene/planning_scene.h>

class EigsIKSolver
{
public:
    EigsIKSolver(std::string planning_group, const planning_scene::PlanningSceneConstPtr& planning_scene);
    virtual ~EigsIKSolver(){};

    double fRand(double min, double max) const;
    double fRand(int i) const;
    void getRandomConfiguration(KDL::JntArray& q);
    void setCollisionChecker();
    bool collisionChecking(std::vector<double> values);

    bool ikSolver(const KDL::JntArray& q_init, const KDL::Frame& p_in, KDL::JntArray& q_out);
    bool ikSolver(const KDL::Frame& p_in, KDL::JntArray& q_out);
    bool ikSolverCollFree(const KDL::Frame& p_in, KDL::JntArray& q_out);
    bool ikSolverCollFree(const KDL::JntArray& q_init, const KDL::Frame& p_in, KDL::JntArray& q_out);
    bool fkSolver(const KDL::JntArray& q_init, KDL::Frame& p_in);
    bool vikSolver(const KDL::JntArray& q, const KDL::Twist& delta_twist, KDL::JntArray& delta_q);
    bool getJacobian(const KDL::JntArray& q, KDL::Jacobian& jac);
    uint getDoF();
    int getSVDResult(const KDL::JntArray& q, const KDL::Twist& delta_twist, KDL::JntArray& delta_q);
private:
    KDL::Chain chain_;
    KDL::JntArray ll_, ul_; //lower joint limits, upper joint limits
    uint num_joint_;
    std::string planning_group_;
    planning_scene::PlanningSceneConstPtr planning_scene_;

    collision_detection::CollisionRequest collision_request_;
    collision_detection::CollisionResult collision_result_;

    std::unique_ptr<TRAC_IK::TRAC_IK> tracik_solver_;
    std::unique_ptr<KDL::ChainFkSolverPos_recursive> fk_solver_;
    std::unique_ptr<KDL::ChainJntToJacSolver> jacsolver_;
    std::unique_ptr<KDL::ChainIkSolverVel_pinv> vik_solver_;
    std::unique_ptr<KDL::ChainJntToJacSolver> j_solver_;


};

#endif //CHOMP_MOTION_PLANNER_CHOMP_IK_SOLVER_H
