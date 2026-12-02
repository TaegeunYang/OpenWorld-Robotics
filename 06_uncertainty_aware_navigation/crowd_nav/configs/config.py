

class BaseConfig(object):
    def __init__(self):
        pass


class Config(object):
    env = BaseConfig()
    env.env_name = 'CrowdSimDict-v0'
    env.time_limit = 50
    env.time_step = 0.1
    env.val_size = 100
    env.test_size = 100
    env.randomize_attributes = False
    env.seed = 0

    reward = BaseConfig()
    reward.success_reward = 10
    reward.collision_penalty = -20
    reward.discomfort_dist_front = 0.25
    reward.discomfort_dist_back = 0.25
    reward.discomfort_penalty_factor = 10
    reward.gamma = 0.99

    sim = BaseConfig()
    sim.render = False
    sim.train_val_sim = "circle_crossing"
    sim.test_sim = "circle_crossing"
    sim.square_width = 5
    sim.circle_radius = 4
    sim.human_num = 20
    sim.group_human = False

    humans = BaseConfig()
    humans.visible = True
    humans.policy = "orca"
    humans.radius = 0.2
    humans.v_pref = 0.8
    humans.sensor = "coordinates"
    humans.FOV = 2.

    humans.random_goal_changing = True
    humans.goal_change_chance = 0.25

    humans.end_goal_changing = False
    humans.end_goal_change_chance = 0.0

    humans.random_radii = False
    humans.random_v_pref = False

    humans.random_unobservability = False
    humans.unobservable_chance = 0.3

    humans.random_policy_changing = False

    humans.real_data=False
    humans.id = False

    robot = BaseConfig()
    robot.visible = True
    robot.policy = 'srnn'
    robot.radius = 0.15
    robot.v_pref = 1
    robot.sensor = "coordinates"
    robot.FOV = 2.

    noise = BaseConfig()
    noise.add_noise = False
    noise.type = "uniform"
    noise.magnitude = 0.1

    action_space = BaseConfig()
    action_space.kinematics = "holonomic"

    orca = BaseConfig()
    orca.neighbor_dist = 10
    orca.safety_space = 0.15
    orca.time_horizon = 5
    orca.time_horizon_obst = 5

    sf = BaseConfig()
    sf.A = 2.
    sf.B = 1
    sf.KI = 1

    ppo = BaseConfig()
    ppo.num_mini_batch = 2
    ppo.num_steps = 30
    ppo.recurrent_policy = True
    ppo.epoch = 5
    ppo.clip_param = 0.2
    ppo.value_loss_coef = 0.5
    ppo.entropy_coef = 0.0
    ppo.use_gae = True
    ppo.gae_lambda = 0.95

    SRNN = BaseConfig()

    SRNN.human_node_rnn_size = 128
    SRNN.human_human_edge_rnn_size = 256

    SRNN.human_node_input_size = 3
    SRNN.human_human_edge_input_size = 2
    SRNN.human_node_output_size = 256

    SRNN.human_node_embedding_size = 64
    SRNN.human_human_edge_embedding_size = 64

    SRNN.attention_size = 64

    training = BaseConfig()
    training.lr = 4e-5
    training.eps = 1e-5
    training.alpha = 0.99
    training.max_grad_norm = 0.5
    training.num_env_steps = 20e7
    training.use_linear_lr_decay = False
    training.save_interval = 200
    training.log_interval = 10
    training.use_proper_time_limits = False
    training.cuda_deterministic = False
    training.cuda = True
    training.num_processes = 12
    training.output_dir = 'data/human5circle'
    training.resume = False
    training.load_path = 'data/checkpoints/47000.pth'
    training.overwrite = True
    training.num_threads = 1
