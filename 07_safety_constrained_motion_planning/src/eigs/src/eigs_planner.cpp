/* Author: Mincheul Kang */

#include <eigs/eigs_planner.h>
#include <ompl/base/objectives/PathLengthOptimizationObjective.h>
#include <ompl/base/goals/GoalSampleableRegion.h>
#include <ompl/util/GeometricEquations.h>
#include <ompl/geometric/planners/prm/ConnectionStrategy.h>
#include <ompl/tools/config/SelfConfig.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>

#include <boost/lambda/bind.hpp>
#include <boost/graph/astar_search.hpp>
#include <boost/graph/lookup_edge.hpp>
#include <boost/foreach.hpp>
#include <fstream>
#include <queue>
#include <stack>
#include <utility>
#include <numeric>
#include <stdio.h>
#include <iostream>

#define foreach BOOST_FOREACH

namespace ompl {
    namespace magic {
/** \brief The number of nearest neighbors to consider by
      default in the construction of the PRM roadmap */
        static const unsigned int DEFAULT_NEAREST_NEIGHBORS_LAZY = 5;

/** \brief When optimizing solutions with lazy planners, this is the minimum
      number of path segments to add before attempting a new optimized solution
          extraction */
        static const unsigned int MIN_ADDED_SEGMENTS_FOR_LAZY_OPTIMIZATION = 5;
    }
}

ompl::geometric::Eigs::Eigs(const base::SpaceInformationPtr &si, EigsIKSolver& iksolver, std::vector<KDL::Frame>& referPoses, double planning_time, bool start_flag, std::vector<double>& traj_log, std::vector<double>& time_log, bool starStrategy) :
        base::Planner(si, "Eigs"),
        starStrategy_(starStrategy),
        userSetConnectionStrategy_(false),
        maxDistance_(0.0),
        indexProperty_(boost::get(boost::vertex_index_t(), g_)),
        stateProperty_(boost::get(vertex_state_t(), g_)),
//        cartProperty_(boost::get(vertex_cart_t(), g_)),
        layerProperty_(boost::get(vertex_layer_t(), g_)),
        radiusProperty_(boost::get(vertex_radius_t(), g_)),
        witnessProperty_(boost::get(vertex_witness_t(), g_)),
        costProperty_(boost::get(vertex_cost_t(), g_)),
        childrenProperty_(boost::get(vertex_children_t(), g_)),
        predecessorProperty_(boost::get(boost::vertex_predecessor_t(), g_)),
        colorProperty_(boost::get(boost::vertex_color_t(), g_)),
        weightProperty_(boost::get(boost::edge_weight_t(), g_)),
        vertexValidityProperty_(boost::get(vertex_flags_t(), g_)),
        edgeValidityProperty_(boost::get(edge_flags_t(), g_)),
        bestCost_(std::numeric_limits<double>::quiet_NaN()),
        iterations_(0),
        increaseIterations_(0),
        BisectionCC_(true),
        rewireFactor_(1.5),
        ikSolver_(iksolver),
        referPoses_(referPoses),
        planning_time_(planning_time),
        start_flag_(start_flag),
        traj_log_(traj_log),
        time_log_(time_log)
{
    specs_.recognizedGoal = base::GOAL_SAMPLEABLE_REGION;
    specs_.approximateSolutions = false;
    specs_.optimizingPaths = true;

    Planner::declareParam<bool>("BisectionCC", this,
                                &Eigs::setBisectionCC, std::string("."));
    Planner::declareParam<double>("RewireFactor", this,
                                  &Eigs::setRewireFactor, std::string("."));

    addPlannerProgressProperty("iterations INTEGER",
                               std::bind(&Eigs::getIterationCount, this));
    addPlannerProgressProperty("best cost REAL",
                               std::bind(&Eigs::getBestCost, this));
    addPlannerProgressProperty("milestone count INTEGER",
                               std::bind(&Eigs::getMilestoneCountString, this));
    addPlannerProgressProperty("edge count INTEGER",
                               std::bind(&Eigs::getEdgeCountString, this));
    more_time_ = 0.0;
}

ompl::geometric::Eigs::~Eigs() {
}

void ompl::geometric::Eigs::setup() {
    Planner::setup();
    tools::SelfConfig sc(si_, getName());
    sc.configurePlannerRange(maxDistance_);

    if (!nn_) {
        nn_.reset(tools::SelfConfig::getDefaultNearestNeighbors<Vertex>(this));
        nn_->setDistanceFunction(std::bind(&Eigs::distanceFunctionEigs, this, std::placeholders::_1, std::placeholders::_2));
    }

    if (!connectionStrategy_) {
//        if (starStrategy_)
//            connectionStrategy_ = KStarStrategy<Vertex>(std::bind(&Eigs::milestoneCount, this), nn_, si_->getStateDimension());
//        else
//            connectionStrategy_ = KBoundedStrategy<Vertex>(magic::DEFAULT_NEAREST_NEIGHBORS_LAZY, maxDistance_, nn_);
    }

    double dimDbl = static_cast<double>(si_->getStateDimension());
    // double prunedMeasure_ = si_->getSpaceMeasure();

    k_rrgConstant_ = rewireFactor_ * boost::math::constants::e<double>() + (boost::math::constants::e<double>() / dimDbl);

    // Setup optimization objective
    //
    // If no optimization objective was specified, then default to
    // optimizing path length as computed by the distance() function
    // in the state space.
    if (pdef_) {
        if (pdef_->hasOptimizationObjective()) {
            opt_ = pdef_->getOptimizationObjective();
        }
        else {
            opt_.reset(new base::PathLengthOptimizationObjective(si_));

            if (!starStrategy_) {
                opt_->setCostThreshold(opt_->infiniteCost());
            }
        }
    }
    else {
        OMPL_ERROR("%s: problem definition is not set, deferring setup completion...\n", getName().c_str());
        setup_ = false;
    }
    sampler_ = si_->allocStateSampler();
}

void ompl::geometric::Eigs::setRange(double distance) {
    maxDistance_ = distance;

    if (!userSetConnectionStrategy_) {
        connectionStrategy_.clear();
    }

    if (isSetup()) {
        setup();
    }
}

void ompl::geometric::Eigs::setMaxNearestNeighbors(unsigned int k) {
    if (starStrategy_) {
        throw Exception("Cannot set the maximum nearest neighbors for " + getName());
    }

    if (!nn_) {
        nn_.reset(tools::SelfConfig::getDefaultNearestNeighbors<Vertex>(this));
        nn_->setDistanceFunction(std::bind(&Eigs::distanceFunctionEigs, this,std::placeholders::_1, std::placeholders::_2));
    }

    if (!userSetConnectionStrategy_) {
        connectionStrategy_.clear();
    }

    if (isSetup()) {
        setup();
    }
}

void ompl::geometric::Eigs::setProblemDefinition(const base::ProblemDefinitionPtr &pdef) {
    Planner::setProblemDefinition(pdef);
    clearQuery();
}

void ompl::geometric::Eigs::clearQuery() {
//    startM_.clear();
//    goalM_.clear();
    pis_.restart();
}

void ompl::geometric::Eigs::clear() {
    Planner::clear();
    freeMemory();

    if (nn_) {
        nn_->clear();
    }

    clearQuery();

    iterations_ = 0;
    bestCost_ = base::Cost(std::numeric_limits<double>::quiet_NaN());
}

void ompl::geometric::Eigs::freeMemory() {
            foreach (Vertex v, boost::vertices(g_)) {
                    si_->freeState(stateProperty_[v]);
                }

    g_.clear();
}

// Add newly sampled vertex and its adjancency edges connected to neigh neighbors.
ompl::geometric::Eigs::Vertex ompl::geometric::Eigs::addMilestone(base::State *state, int target, bool bidirect, bool isChecked) {
    Vertex m = boost::add_vertex(g_);
    stateProperty_[m] = state;
//    base::RealVectorStateSpace::StateType *rstate = static_cast<base::RealVectorStateSpace::StateType*>(state);
//    KDL::JntArray q(ikSolver_.getDoF());
//    for (int i = 0; i < ikSolver_.getDoF(); i++){
//        q(i) = rstate->values[i];
//    }
//    KDL::Frame e;
//    ikSolver_.fkSolver(q, e);
//    cartProperty_[m] = e;
    if(target == -1){
        layerProperty_[m] = 0;
    }
    else{
        layerProperty_[m] = releasedLayer_[target];
    }
    radiusProperty_[m] = std::numeric_limits<double>::infinity();
    costProperty_[m] = std::numeric_limits<double>::infinity();
    childrenProperty_[m] = new std::vector<Vertex>();
    witnessProperty_[m] = NULL;
    predecessorProperty_[m] = NULL;
    colorProperty_[m] = 0;
    vertexValidityProperty_[m] = (isChecked) ? VALIDITY_TRUE : VALIDITY_UNKNOWN;

    if(target != -1){
        for(int j = 0; j < layeredGraph_[releasedLayer_[target-1]].size(); j++){
            Vertex n = layeredGraph_[releasedLayer_[target-1]][j];
//            const double weight = distanceFunctionEigsCart(n, m, releasedLayer_[target-1], releasedLayer_[target]);
            const double weight = distanceFunctionFrechet(n, m, releasedLayer_[target-1], releasedLayer_[target]);
//            const double weight2 = distanceFunctionJoints(stateProperty_[n], stateProperty_[m]);

            ompl::base::Cost cost_weight(weight);
//            ompl::base::Cost cost_weight(weight + weight2/5);
            const Graph::edge_property_type properties(cost_weight);

            neighborProperty_[m].push_back(type_neighbor(n, weight));
            neighborProperty_[n].push_back(type_neighbor(m, weight));

            // If collision-free or optimized well,
            const Edge &e = boost::add_edge(n, m, properties, g_).first;
            edgeValidityProperty_[e] = VALIDITY_UNKNOWN;
        }
    }
    if(target == -1 && bidirect){
        target = 0;
    }
    if(bidirect){
        for(int j = 0; j < layeredGraph_[releasedLayer_[target+1]].size(); j++){
            Vertex n = layeredGraph_[releasedLayer_[target+1]][j];
            const double weight = distanceFunctionFrechet(m, n, releasedLayer_[target], releasedLayer_[target+1]);
//            const double weight = distanceFunctionEigsCart(n, m, releasedLayer_[target-1], releasedLayer_[target]);
//            const double weight2 = distanceFunctionJoints(stateProperty_[n], stateProperty_[m]);

            ompl::base::Cost cost_weight(weight);
//            ompl::base::Cost cost_weight(weight + weight2);
            const Graph::edge_property_type properties(cost_weight);

            neighborProperty_[m].push_back(type_neighbor(n, weight));
            neighborProperty_[n].push_back(type_neighbor(m, weight));

            // If collision-free or optimized well,
            const Edge &e = boost::add_edge(m, n, properties, g_).first;
            edgeValidityProperty_[e] = VALIDITY_UNKNOWN;
        }
    }

//    std::vector<Vertex> neighbors;
//    std::vector<double> neighbors_costs;
//    const unsigned int max_number_of_neighbors = std::ceil(
//            k_rrgConstant_ * log(static_cast<double>(milestoneCount()) + 1u));
//    neighbors.reserve(max_number_of_neighbors);
//    neighbors_costs.reserve(max_number_of_neighbors);
//    nn_->nearestK(m, max_number_of_neighbors, neighbors);
//    foreach (Vertex n, neighbors) {
//            // Symmetricity assumed here, can't use si_->distance here.
//            // const double weight = si_->distance(stateProperty_[n], stateProperty_[m]);
//            const double weight = distanceFunctionEigs(n, m);
//
//            ompl::base::Cost cost_weight(weight);
//            const Graph::edge_property_type properties(cost_weight);
//
//            neighborProperty_[m].push_back(type_neighbor(n, weight));
//            neighborProperty_[n].push_back(type_neighbor(m, weight));
//
//            // If collision-free or optimized well,
//            const Edge &e = boost::add_edge(n, m, properties, g_).first;
//            edgeValidityProperty_[e] = VALIDITY_UNKNOWN;
//    }
//    nn_->add(m);

    return m;
}

ompl::base::PlannerStatus ompl::geometric::Eigs::solve(const base::PlannerTerminationCondition &ptc) {
    // Initial checkup for start/goal configurations.
//    checkValidity();
    ros::WallTime start_time_ = ros::WallTime::now();
    double last_print_time_ = -1e9;   // wall-clock 로깅용: 마지막 출력 시각 (첫 로그는 항상 출력)
    layeredGraph_.resize(referPoses_.size());
//    int num = 10; // referPoses_.size()/15;
    int num;
    if(referPoses_.size() > 400){
        num = referPoses_.size()/7;
        numSamples_ = 50;
    }else{
        num = referPoses_.size()/5;
        numSamples_ = 65;
    }
    int gap = referPoses_.size()/num;


    for(int i = 0; i < referPoses_.size(); i+=gap){
        releasedLayer_.push_back(i);
    }
    if(releasedLayer_[releasedLayer_.size()-1] != referPoses_.size()-1){
        releasedLayer_.push_back(referPoses_.size()-1);
    }

    std::cout << "[EIGS] IK samples: " << numSamples_ << ", target points: " << num << ", gap: " << gap  << ", ref size: " << referPoses_.size() << std::endl;

//    KDL::Twist delta_twist;
//    delta_twist = diff(referPoses_[0], referPoses_[17]);
//
//    std::cout << delta_twist.vel.Norm() + 0.17*delta_twist.rot.Norm() << std::endl;

    // Add the valid start states as milestones
    while (const base::State *st = pis_.nextStart()) {
        Vertex st_vert = addMilestone(si_->cloneState(st), -1, false, false);
        costProperty_[st_vert] = 0.0; // Initialize with 0 cost.
        layeredGraph_[0].push_back(st_vert);
    }

    if (layeredGraph_[0].size() == 0) {
        OMPL_ERROR("error-%s: There are no valid initial states!", getName().c_str());
        return base::PlannerStatus::INVALID_START;
    }

    unsigned long int nrStartStates = boost::num_vertices(g_);
    OMPL_INFORM("%s: Starting planning with %lu states already in datastructure", getName().c_str(), nrStartStates);

    bestCost_ = opt_->infiniteCost();
    base::State *workState = si_->allocState();
    bool fullyOptimized = false;
    base::PathPtr bestSolution;

    base::RealVectorStateSpace::StateType *rstate = static_cast<base::RealVectorStateSpace::StateType*>(workState);

    Vertex startV = layeredGraph_[0][0];
    int n_goal = layeredGraph_.size()-1;
    KDL::JntArray q(ikSolver_.getDoF());
    int j = 1;
    if(start_flag_){
        j = 0;
    }
    for(; j < releasedLayer_.size(); j++){
        for(int i = 0; i < numSamples_; i++){
            ikSolver_.ikSolver(referPoses_[releasedLayer_[j]], q);
            for(int k = 0; k < ikSolver_.getDoF(); k++){
                rstate->values[k] = q(k);
            }
            if (si_->isValid(workState)) {
                Vertex addedVertex;
                if(j == 0){
                    addedVertex = addMilestone(si_->cloneState(workState), -1, false, false);
                    costProperty_[addedVertex] = 0.0;
                }
                else{
                    // Add collision-free vertices.
                    addedVertex = addMilestone(si_->cloneState(workState), j, false);
                    // DSPT update.
                    Decrease(addedVertex);
                }
                layeredGraph_[releasedLayer_[j]].push_back(addedVertex);
            }
        }
    }
//    do{
//        if(hs_.makeGoal(si_, workState)){
//            goalM_.push_back(addMilestone(si_->cloneState(workState), true));
//        }
//    } while(layeredGraph_[n_goal].size() == 0 && ptc == false);
    std::cout << "Time of a graph construction: " << (ros::WallTime::now() - start_time_).toSec() << std::endl;
    while ((ros::WallTime::now() - start_time_).toSec() < planning_time_ + more_time_) {
        ++iterations_;

        // hybrid approach
        int r_val = std::rand() % 100;
        if(r_val < 25 || releasedLayer_.size() == referPoses_.size()){
//        if(1){
            // minimum node add
            int j = 1;
            if(start_flag_){
                j = 0;
            }
            for(; j < releasedLayer_.size(); j++){
                ikSolver_.ikSolver(referPoses_[releasedLayer_[j]], q);
                for(int k = 0; k < ikSolver_.getDoF(); k++){
                    rstate->values[k] = q(k);
                }
                if (si_->isValid(workState)) {
                    // Add collision-free vertices.
                    Vertex addedVertex;
                    if(j == 0){
                        addedVertex = addMilestone(si_->cloneState(workState), -1, true, false);
                        costProperty_[addedVertex] = 0.0;
                    }
                    else if(j == releasedLayer_.size()-1){
                        addedVertex = addMilestone(si_->cloneState(workState), j, false);
                    }
                    else{
                        addedVertex = addMilestone(si_->cloneState(workState), j, true);
                    }
                    // DSPT update.
                    Decrease(addedVertex);
                    layeredGraph_[releasedLayer_[j]].push_back(addedVertex);
                }
            }
        }
        else{
            // new layer
            int new_layer;
            bool flag = true;
            int j;
            do{
                new_layer = std::rand() % layeredGraph_.size();
                for(j = 0; j < releasedLayer_.size(); j++){
                    if(releasedLayer_[j] == new_layer){
                        break;
                    }
                    if(releasedLayer_[j] > new_layer){
                        flag = false;
                        releasedLayer_.insert(releasedLayer_.begin()+j, new_layer);
                        break;
                    }
                }
            } while(flag);

            for(int i = 0; i < numSamples_; i++) {
                ikSolver_.ikSolver(referPoses_[new_layer], q);
                for (int k = 0; k < ikSolver_.getDoF(); k++) {
                    rstate->values[k] = q(k);
                }
                if (si_->isValid(workState)) {
                    // Add collision-free vertices.
                    Vertex addedVertex;
                    addedVertex = addMilestone(si_->cloneState(workState), j, true);
                    // DSPT update.
                    Decrease(addedVertex);
                    layeredGraph_[new_layer].push_back(addedVertex);
                }
            }
        }
        // Only support a single pair of start and goal node.
        for (int i = 0; i < (int)layeredGraph_[n_goal].size(); i++) {
            Vertex goalV = layeredGraph_[n_goal][i];
            base::PathPtr solution;
            double dist;
            do {
                if (predecessorProperty_[goalV] == NULL || bestCost_.value() <= costProperty_[goalV])
                    break;
                solution = constructSolution(startV, goalV, dist);
//                std::cout << i << " ";
            } while (!solution);
//            std::cout << solution << std::endl;
            if (solution) {
                base::Cost c(costProperty_[goalV]);
//                std::cout << i << std::endl;

                if (opt_->isCostBetterThan(c, bestCost_)) {
                    bestSolution = solution;
                    bestCost_ = c;
                    // wall-clock 기준 약 30초마다만 로깅 (best 갱신은 매번, 출력만 스로틀)
                    double t_now = (ros::WallTime::now() - start_time_).toSec() - more_time_;
                    if (t_now - last_print_time_ >= 30.0) {
                        ros::WallTime ct = ros::WallTime::now();
                        std::cout << "Time: " << t_now << " " ;
                        calculateCost();
                        more_time_ += (ros::WallTime::now() - ct).toSec();
                        last_print_time_ = t_now;
                    }
//
//                    if(pdef_->hasSolution()){
//                        pdef_->getSolutionPath()
//                    }

//                    break;
                }
            }
        }
//        if(bestSolution){
//            break;
//        }
    }
    if (layeredGraph_[n_goal].empty()) {
        OMPL_ERROR("%s: Unable to find any valid goal states", getName().c_str());
        return base::PlannerStatus::INVALID_GOAL;
    }

    si_->freeState(workState);

    if (bestSolution) {
        base::PlannerSolution psol(bestSolution);
        psol.setPlannerName(getName());
        // If the solution was optimized, we mark it as such
        psol.setOptimized(opt_, bestCost_, fullyOptimized);
        pdef_->addSolutionPath(psol);
    }

    OMPL_INFORM("%s: Created %lu vertices and %lu edges.", getName().c_str(), boost::num_vertices(g_) - 1, boost::num_edges(g_));
//    OMPL_INFORM("%s: Goalstates %lu ", getName().c_str(), layeredGraph_[n_goal].size());
    OMPL_INFORM("Cost: %.6f", bestCost_.value());

    return bestSolution ? base::PlannerStatus::EXACT_SOLUTION :
           base::PlannerStatus::TIMEOUT;
}

// outedge, inedge? - doesn't matter, need to scan all the neighbors.
void ompl::geometric::Eigs::Decrease(const Vertex &v) {
    typedef std::pair<double, Vertex> weight_vertex;
    std::priority_queue<weight_vertex> pq;

    // Initialize cost of v, i.e., finding best parent vertex in G(g_).
    BGL_FORALL_OUTEDGES(v, e, g_, Graph) {
            Vertex w = target(e, g_);
            double weight = weightProperty_[e].value();

            if (costProperty_[v] > costProperty_[w] + weight && layerProperty_[v] > layerProperty_[w]) {
                predecessorProperty_[v] = w;
                costProperty_[v] = costProperty_[w] + weight;
            }
        }

    // No need to invoke cancelAdoption since v is newly sampled.
    if (predecessorProperty_[v] != NULL) {
        childrenProperty_[predecessorProperty_[v]]->push_back(v);
    }

    // At this point, v has a best parent. From now on construct its subtree of descendants.

    pq.push(weight_vertex(-costProperty_[v], v)); // Invert the cost value for mimicking min-heap.

    while (!pq.empty()) {
        weight_vertex top = pq.top();
        pq.pop();

        double cost = -top.first; // Invert the cost value to be like min-heap.
        Vertex vert = top.second;

        if (cost > costProperty_[vert]) {
            continue;
        }

        BGL_FORALL_OUTEDGES(vert, e, g_, Graph) {
                Vertex w = target(e, g_);
                double weight = weightProperty_[e].value();
                double cost_w = costProperty_[w];

                if (cost_w > cost + weight && layerProperty_[vert] < layerProperty_[w]) {
                    costProperty_[w] = cost + weight;
                    cancelAdoption(w);

                    predecessorProperty_[w] = vert;
                    childrenProperty_[vert]->push_back(w);
                    pq.push(weight_vertex(-costProperty_[w], w));
                }
            }
    }

    // Now, DSPT is stable.
}

#define RED (increaseIterations_ + 1) // I know, it's bad #define.

void ompl::geometric::Eigs::Increase(const Vertex vs) {
    // <Step 1. Preparation.
    // white is used for color of each vertex without initialization.
    // For each iteration, white is increased by 1, thus we can use it as
    // equal to or less than 'white' means 'white' color, 'red' otherwise.
    increaseIterations_ += 1;

    std::vector<Vertex> reds;
    typedef std::pair<double, Vertex> weight_vertex;
    std::priority_queue<weight_vertex> pq; //  Max-heap by default.

    pq.push(weight_vertex(-costProperty_[vs], vs));  // It works as if it is min-heap.

    // <Step 2. Coloring
    while (!pq.empty()) {
        weight_vertex top = pq.top();
        pq.pop();

        double cost = -top.first;
        Vertex vert = top.second;

        if (cost > costProperty_[vert]) {
            continue;  // Instead of heap-improve
        }

        // Probability to get a pink node? almost impossible!
        /*
        // If there exist a non-red neighbor q of z such that Dist(q) + w_(q, z) = D(z)
        // set pink, that means it can keep the current cost, thus it is not necessary to
        // iterate its children.
        // Otherwise, set red and enqueue all the children of z.
        bool pink_flag = false;
        BGL_FORALL_OUTEDGES(vert, e, g_, Graph) {
          Vertex w = target(e, g_);
          double weight = weightProperty_[e].value();

          if (colorProperty_[w] != RED && costProperty_[w] + weight == cost) {
            // Actually, '<' should not be happened all the time.
            // And even '==' would very rarely occur, but possible.
            pink_flag = true;

            cancelAdoption(vert);
            predecessorProperty_[vert] = w;
            childrenProperty_[w]->push_back(vert);
            break; // If there exsits, take anyone among them.
          }
        }

        if (pink_flag) {
          continue;
        }*/

        colorProperty_[vert] = RED; // Set to 'red'
        reds.push_back(vert);
        // Even with multiple starting red nodes, there will be no re-visit since each starting node is
        // a root node of sub'tree' in DSPT. That is, if statement within for loop might be useless.
        // Someone would be curious, e.g., then why do we have to use priority queue in step2 ?
        // Just for 'pink' case. Yeap. We need to identify all the other parent candidates are red or not
        // prior to checking current node.
        std::vector<Vertex> *children = childrenProperty_[vert];

        for (unsigned int i = 0; i < children->size(); i++) {
            pq.push(weight_vertex(-costProperty_[(*children)[i]], (*children)[i]));
        }
    }

    // 'pq' is empty at here.

    // <Step 3-a. Find best non-red parent for each red node.
    for (unsigned int i = 0; i < reds.size(); i++) {
        // TODO : need to be verified
        // Cost/predecessor initialization.
        costProperty_[reds[i]] = std::numeric_limits<double>::infinity();
        cancelAdoption(reds[i]);

        BGL_FORALL_OUTEDGES(reds[i], e, g_, Graph) {
                Vertex w = target(e, g_);
                double weight = weightProperty_[e].value();

                if (colorProperty_[w] == RED) {
                    continue;  // If red, put aside for a while.
                }

                if (costProperty_[reds[i]] > costProperty_[w] + weight && layerProperty_[reds[i]] > layerProperty_[w]) {
                    costProperty_[reds[i]] = costProperty_[w] + weight;
                    predecessorProperty_[reds[i]] = w;
                }
            }

        if (predecessorProperty_[reds[i]] != NULL) {
            childrenProperty_[predecessorProperty_[reds[i]]]->push_back(reds[i]);
        }

        pq.push(weight_vertex(-costProperty_[reds[i]], reds[i]));
    }

    // <Step 3-b. Propagate the changes; rewiring for 'red' nodes whether it can replace
    // existing parent node of near neighbors.
    while (!pq.empty()) {
        weight_vertex top = pq.top();
        pq.pop();

        double cost = -top.first;
        Vertex vert = top.second;

        if (costProperty_[vert] < cost) {
            continue;
        }

        BGL_FORALL_OUTEDGES(vert, e, g_, Graph) {
                Vertex w = target(e, g_);
                double weight = weightProperty_[e].value();

                if (colorProperty_[w] != RED) {
                    continue;  // If not red, then skip.
                }

                if (cost + weight < costProperty_[w] && layerProperty_[vert] < layerProperty_[w]) {
                    costProperty_[w] = cost + weight;

                    cancelAdoption(w);

                    predecessorProperty_[w] = vert;
                    childrenProperty_[vert]->push_back(w);
                    pq.push(weight_vertex(-costProperty_[w], w));
                }
            }
    }

    // The end!
    // colorProperty_ is not necessary to be cleansed out, just increase variable, 'RED'.
}

// TODO : sync between children & edges.
void ompl::geometric::Eigs::cancelAdoption(const Vertex &child) {
    if (predecessorProperty_[child] == NULL)
        return;

    std::vector<Vertex> *children = childrenProperty_[predecessorProperty_[child]];

    for (unsigned int i = 0; i < children->size(); i++) if ((*children)[i] == child) {
            std::swap((*children)[i], children->back());
            children->pop_back();
            break;
        }

    predecessorProperty_[child] = NULL;
}

// Vertex first.
ompl::base::PathPtr ompl::geometric::Eigs::constructSolution(const Vertex &start, const Vertex &goal, double &dist) {
    std::vector<Vertex> solution_path;

    // Construct a solution from DSPT.
    for (Vertex vert = goal; vert != NULL; vert = predecessorProperty_[vert])
        solution_path.push_back(vert);

    if (solution_path.empty() || solution_path.size() == 1)
        return base::PathPtr();

    // Goal = 0, Start = n - 1.
    // TODO : From goal or start ? which one is better?

    // auto from = solution_path.rbegin();
    std::vector<Vertex>::reverse_iterator from = solution_path.rbegin();
    for (std::vector<Vertex>::reverse_iterator to = from + 1; to != solution_path.rend(); ++to) {
        Edge e = boost::lookup_edge(*from, *to, g_).first; // Exhaustive search O(E) at worst case.
        unsigned int &evd = edgeValidityProperty_[e];

        if ((evd & VALIDITY_TRUE) == 0) { // Unknown
            bool result = true;
            // double weight = weightProperty_[e].value();

            result &= checkMotion(stateProperty_[*from], stateProperty_[*to]);

            if (result) {
                evd |= VALIDITY_TRUE;
            }
            else {
                boost::remove_edge(e, g_); // O(log(E/V)) time...

                cancelAdoption(*to);
                Increase(*to);
                return base::PathPtr();
            }
        }

        from = to;
    }

    PathGeometric *p = new PathGeometric(si_);

    // Feasible path is found, fetch optimized edges if possible.
//    double dd = 0.0;
    path_.clear();
    p->append(stateProperty_[solution_path[solution_path.size()-1]]);
    path_.push_back(solution_path[solution_path.size()-1]);
    for(int i = solution_path.size()-2; i > 0; i--){
//        dd += distanceFunctionJoints(stateProperty_[solution_path[i+1]], stateProperty_[solution_path[i]]);
//        std::cout << distanceFunctionEigsCart(solution_path[i+1], solution_path[i], releasedLayer_[i], releasedLayer_[i+1]) << " ";
        p->append(stateProperty_[solution_path[i]]);
        path_.push_back(solution_path[i]);
    }
//    std::cout << std::endl;
//    dist = dd;
    p->append(stateProperty_[goal]);
    path_.push_back(goal);

//    std::cout << solution_path.size() << std::endl;

//    for (std::vector<Vertex>::const_reverse_iterator sol = solution_path.rbegin(); sol != solution_path.rend(); ++sol) {
//        p->append(stateProperty_[*sol]);
//    }
//    p->append(stateProperty_[goal]);

    return base::PathPtr(p);
}

void ompl::geometric::Eigs::getPlannerData(base::PlannerData &data) const {
    Planner::getPlannerData(data);
    // Caution : it handles directional information regardless of the search graph setting
    //           which is undirectional graph.
}

double ompl::geometric::Eigs::distanceFunction(const base::State *a, const base::State *b) const {
    return si_->distance(a, b);
}

double ompl::geometric::Eigs::distanceFunctionEigs(const Vertex a, const Vertex b) const {
    double endPose_cost = 0.0;
    return endPose_cost;
}

double ompl::geometric::Eigs::distanceFunctionEigsCart(const Vertex a, const Vertex b, int s, int e) const {
    double endPose_cost = 0.0;

    // forward kinematics
    KDL::JntArray q(ikSolver_.getDoF());
    KDL::JntArray delta_q(ikSolver_.getDoF());
    KDL::Frame endPoses_c;
    KDL::Twist delta_twist;

    std::vector<double> ca, cb;
    si_->getStateSpace()->copyToReals(ca, stateProperty_[a]);
    si_->getStateSpace()->copyToReals(cb, stateProperty_[b]);

    int num = e-s+1;
    std::vector<double> theta(ikSolver_.getDoF());
    for (int i = 0; i < ikSolver_.getDoF(); i++){
        double diff = (cb[i] - ca[i]);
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

    for (int i = s; i <= e; i++) {
        for(int j = 0; j < ikSolver_.getDoF(); j++){
            q(j) = ca[j] + (i-s)*theta[j];
        }

        ikSolver_.fkSolver(q, endPoses_c);
        delta_twist = diff(endPoses_c, referPoses_[i]);

        // L2 distance for delta_twist
        double dd = 0.0;
        for(int j = 0; j < 6; j++){
            dd += delta_twist(j)*delta_twist(j);
        }
        endPose_cost += std::sqrt(dd);
    }

    return endPose_cost;
}

double ompl::geometric::Eigs::distanceFunctionCart(KDL::Frame e, KDL::JntArray q) const {
    // forward kinematics
    KDL::JntArray delta_q(ikSolver_.getDoF());
    KDL::Frame endPoses_c;
    KDL::Twist dt;

    ikSolver_.fkSolver(q, endPoses_c);
    dt = diff(endPoses_c, e);

    // L2 distance for delta_twist
//    double dt = 0.0;
//    double dr = 0.0;
//    for(int j = 0; j < 3; j++){
//        dt += delta_twist(j)*delta_twist(j);
//    }
//    for(int j = 3; j < 6; j++){
//        dr += delta_twist(j)*delta_twist(j);
//    }

    return dt.vel.Norm() + 0.17*dt.rot.Norm();
}

double ompl::geometric::Eigs::distanceFunctionJoints(const base::State *a, const base::State *b) const {
    double dist = 0.0;

    std::vector<double> ca, cb;
    si_->getStateSpace()->copyToReals(ca, a);
    si_->getStateSpace()->copyToReals(cb, b);

    for (int i = 0; i < ca.size(); i++) {
        double dd = fabs(ca[i]-cb[i]);

        if (dd > boost::math::constants::pi<double>()) {
            dd = 2.0 * boost::math::constants::pi<double>() - dd;
        }

        dist += dd * dd;
    }

    return std::sqrt(dist);
}

double ompl::geometric::Eigs::distanceFunctionJoints(const KDL::JntArray a, const KDL::JntArray b) const{
    double dist = 0.0;

    for (uint i = 0; i < ikSolver_.getDoF(); i++) {
        double dd = fabs(a(i)-b(i));

        if (dd > M_PI) {
            dd = 2.0*M_PI - dd;
        }

        dist += dd * dd;
    }

    return std::sqrt(dist);
}

KDL::JntArray ompl::geometric::Eigs::stateToJnt(const Vertex a){
    std::vector<double> ca;
    KDL::JntArray q(ikSolver_.getDoF());
    si_->getStateSpace()->copyToReals(ca, stateProperty_[a]);
    for(int i = 0; i < ca.size(); i++){
        q(i) = ca[i];
    }
    return q;
}

void ompl::geometric::Eigs::calculateCost(){
    std::ofstream output;
    output.open("/home/mincheul/catkin_ws/src/eigs/src/data/output/ours_square.txt", std::ios::out);
    output.precision(17);
    double distance = 0.0;

    // path to point
    std::vector<KDL::JntArray> q_point;
    std::vector<KDL::Frame> e_point;
    q_point.push_back(stateToJnt(path_[0]));
    e_point.push_back(referPoses_[0]);
    for(int i = 1; i < path_.size(); i++){
        int a = layerProperty_[path_[i-1]];
        int b = layerProperty_[path_[i]];
        std::vector<double> ca, cb;
        int num;
        if(a < b){
            num = b - a - 1;
            si_->getStateSpace()->copyToReals(ca, stateProperty_[path_[i-1]]);
            si_->getStateSpace()->copyToReals(cb, stateProperty_[path_[i]]);
            for(int j = a+1; j <= b; j++){
                e_point.push_back(referPoses_[j]);
            }
        }
        else{
            num = a - b - 1;
            si_->getStateSpace()->copyToReals(ca, stateProperty_[path_[i]]);
            si_->getStateSpace()->copyToReals(cb, stateProperty_[path_[i-1]]);
            for(int j = a; j > b; j--){
                e_point.push_back(referPoses_[j]);
            }
        }
        std::vector<double> theta(ikSolver_.getDoF());
        for(int j = 0; j < ikSolver_.getDoF(); j++){
            double diff = cb[j]-ca[j];
            if(std::abs(diff) > M_PI){
                if(diff < 0){
                    diff = 2*M_PI - std::abs(diff);
                }
                else{
                    diff = 2*M_PI - std::abs(diff);
                    diff = -diff;
                }
            }
            theta[j] = diff/(num+1);
        }
        KDL::JntArray q(ikSolver_.getDoF());
        for(int j = 0; j < num; j++){
            for(int k = 0; k < ikSolver_.getDoF(); k++){
                q(k) = ca[k] + theta[k] * (j+1);
            }
            q_point.push_back(q);
        }
        q_point.push_back(stateToJnt(path_[i]));
    }
    for(int i = 0; i < q_point.size(); i++){
        output << "1.0;";
        for(uint j = 0; j < ikSolver_.getDoF(); j++){
            if(j == ikSolver_.getDoF()-1){
                output << q_point[i](j) << ";";
            }
            else{
                output << q_point[i](j) << ",";
            }
        }
        output << "0,0,0;1,0,0,0" << std::endl;
    }
    output.close();

    // pos, ori error
    double poseError = 0.0, posError = 0.0, oriError = 0.0;
    KDL::JntArray q_c(ikSolver_.getDoF()), q_t(ikSolver_.getDoF());
    std::vector<KDL::JntArray> qq;
    std::vector<KDL::Frame> ee;

    for (int i = 1; i < q_point.size(); i++){
        q_c = q_point[i-1];
        q_t = q_point[i];
        double dd = distanceFunctionJoints(q_c, q_t);
        distance += dd;
        int num = int(dd / 0.03);
        std::vector<double> theta(ikSolver_.getDoF());
        for(int j = 0; j < ikSolver_.getDoF(); j++){
            double diff = q_t(j)-q_c(j);
            if(std::abs(diff) > M_PI){
                if(diff < 0){
                    diff = 2*M_PI - std::abs(diff);
                }
                else{
                    diff = 2*M_PI - std::abs(diff);
                    diff = -diff;
                }
            }
            theta[j] = diff/(num+1);
        }
        std::vector<double> cart(6);
        for(int j = 0; j < 3; j++){
            cart[j] = (e_point[i].p.data[j]-e_point[i-1].p.data[j])/(num+1);
        }
        double rot1[3], rot2[3];
        e_point[i-1].M.GetRPY(rot1[0], rot1[1], rot1[2]);
        e_point[i].M.GetRPY(rot2[0], rot2[1], rot2[2]);
        for(int j = 3; j < 6; j++){
            double diff = rot2[j-3] - rot1[j-3];
            if(std::abs(diff) > M_PI){
                if(diff < 0){
                    diff = 2*M_PI - std::abs(diff);
                }
                else{
                    diff = 2*M_PI - std::abs(diff);
                    diff = -diff;
                }
            }
            cart[j] = diff/(num+1);
        }
        for(int j = 0; j < num; j++){
            KDL::JntArray q(ikSolver_.getDoF());
            KDL::Frame e;

            for(int k = 0; k < ikSolver_.getDoF(); k++){
                q(k) = q_c(k) + (j+1) * theta[k];
            }

            for(int k = 0; k < 3; k++){
                e.p.data[k] = e_point[i-1].p.data[k] + (j+1) * cart[k];
            }

            e.M.DoRotX(rot1[0] + (j+1) * cart[3]);
            e.M.DoRotY(rot1[1] + (j+1) * cart[4]);
            e.M.DoRotZ(rot1[2] + (j+1) * cart[5]);

            qq.push_back(q);
            ee.push_back(e);
        }
        qq.push_back(q_t);
        ee.push_back(e_point[i]);
    }

    for (int i = 0; i < qq.size(); i++){
        // forward kinematics
        KDL::Frame e_c;
        ikSolver_.fkSolver(qq[i], e_c);

        KDL::Twist dt = diff(e_c, ee[i]);

        // pos, ori error
        double dd = 0.0;
        for(int j = 0; j < 6; j++){
            dd += dt(j)*dt(j);
        }
        poseError += std::sqrt(dd);

        posError += dt.vel.Norm();
        oriError += dt.rot.Norm();
    }
//    std::cout << q_point.size() << " ";
//    std::cout << poseError/qq.size() << " ";
//    std::cout << posError/qq.size() << " ";
//    std::cout << oriError/qq.size() << " ";

    /////////////////////////////////////////////////////////////////////////

    // calculate velocity
    double vt = 0.2;
    std::vector<std::vector<double> > vels;
    double a_vel = 0.0;

    for (uint i = 1; i < q_point.size(); i++){
        std::vector<double> vel;
        double v = 0.0;
        q_c = q_point[i-1];
        q_t = q_point[i];

        for (uint j = 0; j < ikSolver_.getDoF(); j++){
            double mt = q_t(j) - q_c(j);
            double t = std::fabs(mt);
            if(t > 2.0*M_PI - t){
                if(mt > 0){
                    mt = -(2.0*M_PI - t);
                }
                else{
                    mt = 2.0*M_PI - t;
                }
            }
            mt /= vt;
            vel.push_back(mt);
            a_vel += std::abs(mt);
        }
        vels.push_back(vel);
    }
    a_vel /= (float)vels.size()*ikSolver_.getDoF();

    // calculate acceleration
    std::vector<std::vector<double> > accs;
    double a_acc = 0.0;
    for (uint i = 0; i < vels.size()-1; i++){
        std::vector<double> acc;
        for (uint j = 0; j < ikSolver_.getDoF(); j++){
            double mt = (vels[i+1][j] - vels[i][j])/vt;
            acc.push_back(mt);
            a_acc += std::abs(mt);
        }
        accs.push_back(acc);
    }
    a_acc /= (float)accs.size()*ikSolver_.getDoF();

    // calculate jerk
    std::vector<std::vector<double> > jerks;
    double a_jerk = 0.0;
    for (uint i = 0; i < accs.size()-1; i++){
        std::vector<double> jerk;
        for (uint j = 0; j < ikSolver_.getDoF(); j++){
            double mt = (accs[i+1][j] - accs[i][j])/vt;
            jerk.push_back(mt);
            a_jerk += std::abs(mt);
        }
        jerks.push_back(jerk);
    }
    a_jerk /= (float)jerks.size()*ikSolver_.getDoF();
//    std::cout << a_vel << " ";
//    std::cout << a_acc << " ";
//    std::cout << a_jerk << " ";

    // calculate velocity
    vels.clear();
    a_vel = 0.0;

    for (uint i = 1; i < qq.size(); i++){
        std::vector<double> vel;
        double v = 0.0;
        q_c = qq[i-1];
        q_t = qq[i];

        for (uint j = 0; j < ikSolver_.getDoF(); j++){
            double mt = q_t(j) - q_c(j);
            double t = std::fabs(mt);
            if(t > 2.0*M_PI - t){
                if(mt > 0){
                    mt = -(2.0*M_PI - t);
                }
                else{
                    mt = 2.0*M_PI - t;
                }
            }
            mt /= vt;
            vel.push_back(mt);
            a_vel += std::abs(mt);
        }
        vels.push_back(vel);
    }
    a_vel /= (float)vels.size()*ikSolver_.getDoF();

    // calculate acceleration
    accs.clear();
    a_acc = 0.0;
    for (uint i = 0; i < vels.size()-1; i++){
        std::vector<double> acc;
        for (uint j = 0; j < ikSolver_.getDoF(); j++){
            double mt = (vels[i+1][j] - vels[i][j])/vt;
            acc.push_back(mt);
            a_acc += std::abs(mt);
        }
        accs.push_back(acc);
    }
    a_acc /= (float)accs.size()*ikSolver_.getDoF();

    // calculate jerk
    jerks.clear();
    a_jerk = 0.0;
    for (uint i = 0; i < accs.size()-1; i++){
        std::vector<double> jerk;
        for (uint j = 0; j < ikSolver_.getDoF(); j++){
            double mt = (accs[i+1][j] - accs[i][j])/vt;
            jerk.push_back(mt);
            a_jerk += std::abs(mt);
        }
        jerks.push_back(jerk);
    }
    a_jerk /= (float)jerks.size()*ikSolver_.getDoF();
//    std::cout << a_vel << " ";
//    std::cout << a_acc << " ";
//    std::cout << a_jerk << " ";
//    std::cout << distance << std::endl;
    std::cout << ", Cost: " << posError/qq.size() + 0.17*oriError/qq.size() << std::endl;
}

double ompl::geometric::Eigs::_c(Eigen::MatrixXd &co, int i, int j, std::vector<KDL::Frame> &ee, std::vector<KDL::JntArray> &qq) const {
    if(co(i, j) > -1){
        return co(i, j);
    }
    else if(i == 0 && j == 0){
        co(i, j) = distanceFunctionCart(ee[0], qq[0]);
    }
    else if(i > 0 && j == 0){
        co(i, j) = std::max(_c(co, i-1, 0, ee, qq), distanceFunctionCart(ee[i], qq[0]));
    }
    else if(i == 0 && j > 0){
        co(i, j) = std::max(_c(co, 0, j-1, ee, qq), distanceFunctionCart(ee[0], qq[j]));
    }
    else if(i > 0 && j > 0){
        co(i, j) = std::max(std::min(std::min(_c(co, i-1, j, ee, qq), _c(co, i-1, j-1, ee, qq)), _c(co, i, j-1, ee, qq)), distanceFunctionCart(ee[i], qq[j]));
    }
    else{
        co(i, j) = std::numeric_limits<double>::infinity();
    }
    return co(i, j);
}

double ompl::geometric::Eigs::distanceFunctionFrechet(const Vertex a, const Vertex b, int s, int e) const {
    // P: end_effector
    // Q: joints

    double q_dist = distanceFunctionJoints(stateProperty_[a], stateProperty_[b]);
    int q_num = int(q_dist/0.1);
    if(q_num < 3){
        q_num = 3;
    }
    std::vector<KDL::JntArray> qq;
    linearInterpolation(stateProperty_[a], stateProperty_[b], qq, q_num);

    std::vector<KDL::Frame> ee;
    ee.assign(referPoses_.begin() + s, referPoses_.begin() + e);

    Eigen::MatrixXd co = Eigen::MatrixXd::Ones(ee.size(), qq.size()) * -1;

    return _c(co, ee.size()-1, q_num-1, ee, qq);
}

void ompl::geometric::Eigs::linearInterpolation(const base::State *a, const base::State *b, std::vector<KDL::JntArray> &confs, int num) const {
    std::vector<double> ca, cb;
    si_->getStateSpace()->copyToReals(ca, a);
    si_->getStateSpace()->copyToReals(cb, b);

    std::vector<double> theta(ikSolver_.getDoF());
    for (int i = 0; i < ikSolver_.getDoF(); i++){
        double diff = (cb[i] - ca[i]);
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
        KDL::JntArray conf(ikSolver_.getDoF());
        for (int j = 0; j < ikSolver_.getDoF(); j++){
            conf(j) = ca[j] + (i) * theta[j];
        }
        confs.push_back(conf);
    }
}

bool ompl::geometric::Eigs::checkMotion(base::State *s1, base::State *s2) const {
//    /* Assume motion starts/ends in a valid configuration so v1/v2 are valid */
    bool result = true;
    int dim = si_->getStateDimension();

    int nd = validSegmentCount_compare(distanceFunctionJoints(s1, s2), 0.005);
    if (nd > 1) {
        /* Temporary storage for the checked state */
        base::State *test = si_->allocState();
        std::queue<std::pair<unsigned int, unsigned int> > q;
        q.push(std::make_pair(1, nd - 1));

        while (!q.empty()) {
            std::pair<unsigned int, unsigned int> range = q.front();
            unsigned int mid;

            mid = (range.first + range.second) / 2;
//            si_->getStateSpace()->interpolate(s1, s2, (double)mid / (double)nd, test);
            interpolate(s1, s2, (double)mid / (double)nd, test);

            if (!si_->isValid(test)) {
                result = false;
                break;
            }

            q.pop();
            if (range.first < mid)
                q.push(std::make_pair(range.first, mid - 1));
            if (mid < range.second) {
                q.push(std::make_pair(mid + 1, range.second));
            } // if mid == first, no more recursion.
        }
    }

    return result;
}

unsigned int ompl::geometric::Eigs::validSegmentCount_compare(const double dist, const double longestValidSegment) const {
    return si_->getStateSpace()->getValidSegmentCountFactor() * (unsigned int)ceil(dist / longestValidSegment);
}

void ompl::geometric::Eigs::interpolate(const base::State *from, const base::State *to, const double t, base::State *state) const
{
    const base::RealVectorStateSpace::StateType *rfrom = static_cast<const base::RealVectorStateSpace::StateType*>(from);
    const base::RealVectorStateSpace::StateType *rto = static_cast<const base::RealVectorStateSpace::StateType*>(to);
    const base::RealVectorStateSpace::StateType *rstate = static_cast<base::RealVectorStateSpace::StateType*>(state);

    for (unsigned int i = 0 ; i < ikSolver_.getDoF(); ++i){
        double diff = rto->values[i] - rfrom->values[i];
        if(std::abs(diff) > M_PI){
            if(diff < 0){
                diff = 2*M_PI - std::abs(diff);
            }
            else{
                diff = 2*M_PI - std::abs(diff);
                diff = -diff;
            }
        }
        rstate->values[i] = rfrom->values[i] + diff * t;
    }
}