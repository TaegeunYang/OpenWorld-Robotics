import logging
import argparse
import os
import sys
from matplotlib import pyplot as plt
import torch
import matplotlib.patches as patches


from pytorchBaselines.a2c_ppo_acktr.envs import make_vec_envs
from pytorchBaselines.evaluation import evaluate
from crowd_sim import *
from pytorchBaselines.a2c_ppo_acktr.model import Policy


def main():
	parser = argparse.ArgumentParser('Parse configuration file')
	parser.add_argument('--model_dir', type=str, default='data/')
	parser.add_argument('--visualize', default=False, action='store_true')
	parser.add_argument('--test_case', type=int, default=-1)
	parser.add_argument('--test_model', type=str, default='1st_stage.pt')

	test_args = parser.parse_args()

	from importlib import import_module
	model_dir_temp = test_args.model_dir
	if model_dir_temp.endswith('/'):
		model_dir_temp = model_dir_temp[:-1]
	try:
		model_dir_string = model_dir_temp.replace('/', '.') + '.configs.config'
		model_arguments = import_module(model_dir_string)
		Config = getattr(model_arguments, 'Config')
	except:
		from crowd_nav.configs.config import Config


	config = Config()


	log_file = os.path.join(test_args.model_dir,'test')
	if not os.path.exists(log_file):
		os.mkdir(log_file)
	if test_args.visualize:
		log_file = os.path.join(test_args.model_dir, 'test', 'test_visual.log')
	else:
		log_file = os.path.join(test_args.model_dir, 'test', 'test_'+test_args.test_model+'.log')


	file_handler = logging.FileHandler(log_file, mode='w')
	stdout_handler = logging.StreamHandler(sys.stdout)
	level = logging.INFO
	logging.basicConfig(level=level, handlers=[stdout_handler, file_handler],
						format='%(asctime)s, %(levelname)s: %(message)s', datefmt="%Y-%m-%d %H:%M:%S")

	logging.info('robot FOV %f', config.robot.FOV)
	logging.info('humans FOV %f', config.humans.FOV)

	torch.manual_seed(config.env.seed)
	torch.cuda.manual_seed_all(config.env.seed)
	if config.training.cuda:
		if config.training.cuda_deterministic:
			torch.backends.cudnn.benchmark = False
			torch.backends.cudnn.deterministic = True
		else:
			torch.backends.cudnn.benchmark = True
			torch.backends.cudnn.deterministic = False


	torch.set_num_threads(1)
	device = torch.device("cpu")

	logging.info('Create other envs with new settings')


	if test_args.visualize:
		fig, ax = plt.subplots(figsize=(10, 10))
		ax.set_xlim(-5, 5)
		ax.set_ylim(-5, 5)
		ax.set_xlabel('x(m)', fontsize=16)
		ax.set_ylabel('y(m)', fontsize=16)

		rec1 = patches.Rectangle((-5,-5),2.5,10)
		rec2 = patches.Rectangle((2.5,-5),2.5,10)


		ax.add_patch(rec1)
		ax.add_patch(rec2)


		ax.plot()
		plt.ion()
	else:
		ax = None


	load_path=os.path.join(test_args.model_dir,'checkpoints', test_args.test_model)
	print('load_path:',load_path)
	env_name = config.env.env_name
	recurrent_cell = 'GRU'

	eval_dir = os.path.join(test_args.model_dir,'eval')
	if not os.path.exists(eval_dir):
		os.mkdir(eval_dir)

	envs = make_vec_envs(env_name, config.env.seed, 1,
						 config.reward.gamma, eval_dir, device, allow_early_resets=True,
						 config=config, ax=ax, test_case=test_args.test_case)

	actor_critic = Policy(
		envs.observation_space.spaces,
		envs.action_space,
		base_kwargs=config,
		base=config.robot.policy)

	actor_critic.load_state_dict(torch.load(load_path, map_location='cpu'))
	actor_critic.base.nenv = 1

	actor_critic.to(device)

	ob_rms = False

	evaluate(actor_critic, ob_rms, envs, 1, device, config, logging, test_args.visualize, recurrent_cell)


if __name__ == '__main__':
	main()
