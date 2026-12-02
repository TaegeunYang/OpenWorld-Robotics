//
// Created by mincheul on 19. 7. 9.
//

#include <ros/ros.h>
#include <eigs/eigs_ik_solver.h>

EigsIKSolver::EigsIKSolver(std::string planning_group, const planning_scene::PlanningSceneConstPtr& planning_scene) {
    planning_group_ = planning_group;
    planning_scene_ = planning_scene;

    setCollisionChecker();

    double eps = 1e-5;

    tracik_solver_.reset(new TRAC_IK::TRAC_IK (std::string("torso_lift_link"), std::string("gripper_link"), "/robot_description", 0.005, eps));
//        tracik_solver_.reset(new TRAC_IK::TRAC_IK (std::string("torso_fixed_link"), std::string("gripper_link"), "/robot_description", 0.005, eps));
//        tracik_solver_.reset(new TRAC_IK::TRAC_IK (std::string("Body_WST"), std::string("Body_RHAND"), "/robot_description", 0.005, eps));

    bool valid = tracik_solver_->getKDLChain(chain_);
    valid = tracik_solver_->getKDLLimits(ll_, ul_);
    num_joint_ = chain_.getNrOfJoints();

    // Set up KDL IK
    fk_solver_.reset(new KDL::ChainFkSolverPos_recursive(chain_)); // Forward kin. solver
    vik_solver_.reset(new KDL::ChainIkSolverVel_pinv(chain_)); // PseudoInverse vel solver
    jacsolver_.reset(new KDL::ChainJntToJacSolver(chain_));
    j_solver_.reset(new KDL::ChainJntToJacSolver(chain_));
}

void EigsIKSolver::getRandomConfiguration(KDL::JntArray& q){
    for(uint j = 0; j < num_joint_; j++){
        q(j) = fRand(ll_(j), ul_(j));
    }
}

void EigsIKSolver::setCollisionChecker() {
    collision_request_.group_name = planning_group_;
    collision_request_.contacts = true;
    collision_request_.max_contacts = 100;
    collision_request_.max_contacts_per_pair = 1;
    collision_request_.verbose = false;
}

bool EigsIKSolver::collisionChecking(std::vector<double> values) {
    collision_result_.clear();
//    robot_state::RobotState robot_state = planning_scene_->getCurrentStateNonConst();
    robot_state::RobotState state = planning_scene_->getCurrentState();
    state.setJointGroupPositions(planning_group_, values);
//    robot_state_->setJointGroupPositions(planning_group_, values);
//    planning_scene_->checkCollision(collision_request_, collision_result_, *robot_state_);
    planning_scene_->checkCollision(collision_request_, collision_result_, state);

    return !collision_result_.collision;
}

double EigsIKSolver::fRand(double min, double max) const {
    double f = (double)rand() / RAND_MAX;
    if(max > 2*M_PI){
        return -M_PI + f * (2*M_PI);
    }
    return min + f * (max - min);
}

double EigsIKSolver::fRand(int i) const {
    double f = (double)rand() / RAND_MAX;
    if(ul_(i) > 2*M_PI){
        return -M_PI + f * (2*M_PI);
    }
    return ll_(i) + f * (ul_(i) - ll_(i));
}

bool EigsIKSolver::ikSolverCollFree(const KDL::Frame& p_in, KDL::JntArray& q_out) {
    int rc = -1;
    KDL::JntArray q_c(num_joint_);
    std::vector<double> conf(num_joint_);
    while(rc < 0){
        for(uint j = 0; j < num_joint_; j++){
            q_c(j) = fRand(ll_(j), ul_(j));
        }
        rc = tracik_solver_->CartToJnt(q_c, p_in, q_out);
        for(uint j = 0; j < num_joint_; j++){
            conf[j] = q_out(j);
        }
        if(!collisionChecking(conf)){
            rc = -1;
        }
    }
    return true;
}

bool EigsIKSolver::ikSolverCollFree(const KDL::JntArray& q_init, const KDL::Frame& p_in, KDL::JntArray& q_out) {
    int rc = tracik_solver_->CartToJnt(q_init, p_in, q_out);
    std::vector<double> conf(num_joint_);
    for(uint j = 0; j < num_joint_; j++){
        conf[j] = q_out(j);
    }
    if(!collisionChecking(conf)){
        return ikSolverCollFree(p_in, q_out);
    }
}

bool EigsIKSolver::ikSolver(const KDL::Frame& p_in, KDL::JntArray& q_out) {
    int rc = -1;
    KDL::JntArray q_c(num_joint_);
    while(rc < 0){
        for(uint j = 0; j < num_joint_; j++){
            q_c(j) = fRand(ll_(j), ul_(j));
        }
        rc = tracik_solver_->CartToJnt(q_c, p_in, q_out);
    }
    return true;
}

bool EigsIKSolver::ikSolver(const KDL::JntArray& q_init, const KDL::Frame& p_in, KDL::JntArray& q_out) {
    int rc = tracik_solver_->CartToJnt(q_init, p_in, q_out);
    if(rc < 0){
        return false;
    }
    return true;
}

bool EigsIKSolver::fkSolver(const KDL::JntArray& q_init, KDL::Frame& p_in){
    fk_solver_->JntToCart(q_init, p_in);
    return true;
}

uint EigsIKSolver::getDoF(){
    return num_joint_;
}

bool EigsIKSolver::vikSolver(const KDL::JntArray& q, const KDL::Twist& delta_twist, KDL::JntArray& delta_q){
    vik_solver_->CartToJnt(q, delta_twist, delta_q);
    return true;
}

bool EigsIKSolver::getJacobian(const KDL::JntArray& q, KDL::Jacobian& jac){
    j_solver_->JntToJac(q, jac);
    return true;
}
