
from crowd_nav.policy.policy import Policy
import numpy as np
from crowd_sim.envs.utils.action import ActionRot, ActionXY


class SRNN(Policy):
	def __init__(self, config):
		super().__init__(config)
		self.time_step = self.config.env.time_step
		self.name = 'srnn'
		self.trainable = True
		self.multiagent_training = True


	def clip_action(self, raw_action, v_pref):
		"""
        Input state is the joint state of robot concatenated by the observable state of other agents

        To predict the best action, agent samples actions and propagates one step to see how good the next state is
        thus the reward function is needed

        """
		holonomic = True if self.config.action_space.kinematics == 'holonomic' else False
		if holonomic:
			act_norm = np.linalg.norm(raw_action)
			if act_norm > v_pref:
				raw_action[0] = raw_action[0] / act_norm * v_pref
				raw_action[1] = raw_action[1] / act_norm * v_pref
			return ActionXY(raw_action[0], raw_action[1])
		else:
			raw_action[0] = np.clip(raw_action[0], -0.1, 0.1)
			raw_action[1] = np.clip(raw_action[1], -0.1, 0.1)

			return ActionRot(raw_action[0], raw_action[1])


