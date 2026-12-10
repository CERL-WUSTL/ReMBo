import numpy as np
import jax.numpy as jnp
import collections
import gymnasium as gym
import json, os
from util.myfunctools import get_actions_1hot_batch, get_types_1hot_flat


class LossLogger(object):

    def __init__(self, log_dir, suffix=''):
        self._log_dir = log_dir
        self._log_path = log_dir + '/loss_info.json'
        self._suffix = suffix
        self.reset()

    def reset(self):
        self._data_dict = dict()
        self._data_dict['train_step'] = list() 

    def log(self, step, **kwargs):
        for name, data in kwargs.items():
            if name not in self._data_dict:
                self._data_dict[name] = list()

        for name, _ in self._data_dict.items():
            if name not in kwargs and name != 'train_step':
                self._data_dict[name].append(None)
            elif name != 'train_step':
                self._data_dict[name].append(np.asarray(kwargs[name]).item())

        self._data_dict['train_step'].append(step)

    def save(self):
        with open(self._log_path, 'w') as f:
            json.dump(self._data_dict, f, indent=4, sort_keys=True)


class MatrixEvalLogger(object):

    def __init__(self, log_dir, suffix=''):
        self._log_dir = log_dir
        self._log_path = log_dir + '/eval_info.json'
        self._suffix = suffix
        self.reset()

    def reset(self):
        self._data_dict = dict()

        self._data_dict['agent_rewards'] = dict()
        self._data_dict['total_rewards'] = dict()
        self._data_dict['ir1_loss'] = dict()
        self._data_dict['ir2_loss'] = dict()
        self._data_dict['ic1_loss'] = dict()
        self._data_dict['ic2_loss'] = dict()
        self._data_dict['eval_step'] = list() 

    def log(self, step, _type, agent_rewards, total_rewards, ir1_loss, ir2_loss, ic1_loss, ic2_loss):

        for name, data in total_rewards.items():
            if " ".join([str(i) for i in name]) not in self._data_dict['total_rewards']:
                self._data_dict['total_rewards'][" ".join([str(i) for i in name])] = list()
            self._data_dict['total_rewards'][" ".join([str(i) for i in name])].append(data)

        for name, data in ir1_loss.items():
            if " ".join([str(i) for i in name]) not in self._data_dict['ir1_loss']:
                self._data_dict['ir1_loss'][" ".join([str(i) for i in name])] = list()
            self._data_dict['ir1_loss'][" ".join([str(i) for i in name])].append(data)

        for name, data in ir2_loss.items():
            if " ".join([str(i) for i in name]) not in self._data_dict['ir2_loss']:
                self._data_dict['ir2_loss'][" ".join([str(i) for i in name])] = list()
            self._data_dict['ir2_loss'][" ".join([str(i) for i in name])].append(data)

        for name, data in ic1_loss.items():
            if " ".join([str(i) for i in name]) not in self._data_dict['ic1_loss']:
                self._data_dict['ic1_loss'][" ".join([str(i) for i in name])] = list()
            self._data_dict['ic1_loss'][" ".join([str(i) for i in name])].append(data)

        for name, data in ic2_loss.items():
            if " ".join([str(i) for i in name]) not in self._data_dict['ic2_loss']:
                self._data_dict['ic2_loss'][" ".join([str(i) for i in name])] = list()
            self._data_dict['ic2_loss'][" ".join([str(i) for i in name])].append(data)

        self._data_dict['eval_step'].append(step*100)

    def save(self):
        with open(self._log_path, 'w') as f:
            json.dump(self._data_dict, f, indent=4, sort_keys=True)


class CongestionEvalLogger(object):

    def __init__(self, log_dir, suffix=''):
        self._log_dir = log_dir
        self._log_path = log_dir + '/eval_info' + suffix + '.json'
        self._suffix = suffix
        self.reset()

    def reset(self):
        self._data_dict = dict()
        self._data_dict['agent_rewards'] = list()
        self._data_dict['total_rewards'] = list()
        self._data_dict['ir1_loss'] = list()
        self._data_dict['ir2_loss'] = list()
        self._data_dict['ic1_loss'] = list()
        self._data_dict['ic2_loss'] = list()
        self._data_dict['eval_step'] = list() 
        self._data_dict['success'] = list() 

    def log(self, step, agent_rewards, total_rewards, ir1_loss, ir2_loss, ic1_loss, ic2_loss, success):
        for i, data in enumerate(agent_rewards):
            if 'agent_rewards_' + str(i) not in self._data_dict.keys():
                self._data_dict['agent_rewards_' + str(i)] = list()

            self._data_dict['agent_rewards_' + str(i)].append(data.item())

        self._data_dict['total_rewards'].append(total_rewards)

        self._data_dict['ir1_loss'].append(ir1_loss)

        self._data_dict['ir2_loss'].append(ir2_loss)

        self._data_dict['ic1_loss'].append(ic1_loss)

        self._data_dict['ic2_loss'].append(ic2_loss)

        self._data_dict['eval_step'].append(step)

        self._data_dict['success'].append(success)

    def save(self):
        with open(self._log_path, 'w') as f:
            json.dump(self._data_dict, f, indent=4, sort_keys=True)



class MeanMatrixEvalLogger(object):

    def __init__(self, log_dir, suffix=''):
        self._log_dir = log_dir
        self._log_path = log_dir + '/eval_info.json'
        self._suffix = suffix
        self.reset()

    def reset(self):
        self._data_dict = dict()
        self._data_dict['agent_rewards'] = list()
        self._data_dict['total_rewards'] = list()
        self._data_dict['ir1_loss'] = list()
        self._data_dict['ir2_loss'] = list()
        self._data_dict['ic1_loss'] = list()
        self._data_dict['ic2_loss'] = list()
        self._data_dict['bf_ir1_loss'] = list()
        self._data_dict['bf_ir2_loss'] = list()
        self._data_dict['bf_ic1_loss'] = list()
        self._data_dict['bf_ic2_loss'] = list()
        self._data_dict['eval_step'] = list() 

    def reset_no_bf(self):
        self._data_dict['agent_rewards'] = list()
        self._data_dict['total_rewards'] = list()
        self._data_dict['ir1_loss'] = list()
        self._data_dict['ir2_loss'] = list()
        self._data_dict['ic1_loss'] = list()
        self._data_dict['ic2_loss'] = list()
        self._data_dict['eval_step'] = list() 

    def log(self, step, agent_rewards, total_rewards, ir1_loss, ir2_loss, ic1_loss, ic2_loss):

        for i, data in enumerate(agent_rewards):
            if 'agent_rewards_' + str(i) not in self._data_dict.keys():
                self._data_dict['agent_rewards_' + str(i)] = list()

            self._data_dict['agent_rewards_' + str(i)].append(data.item())

        self._data_dict['total_rewards'].append(total_rewards)

        self._data_dict['ir1_loss'].append(ir1_loss)

        self._data_dict['ir2_loss'].append(ir2_loss)

        self._data_dict['ic1_loss'].append(ic1_loss)

        self._data_dict['ic2_loss'].append(ic2_loss)

        self._data_dict['eval_step'].append(step)

    def bf_log(self, bf_ir1_loss, bf_ir2_loss, bf_ic1_loss, bf_ic2_loss):

        self._data_dict['bf_ir1_loss'].append(bf_ir1_loss)

        self._data_dict['bf_ir2_loss'].append(bf_ir2_loss)

        self._data_dict['bf_ic1_loss'].append(bf_ic1_loss)

        self._data_dict['bf_ic2_loss'].append(bf_ic2_loss)

    def save(self):
        with open(self._log_path, 'w') as f:
            json.dump(self._data_dict, f, indent=4, sort_keys=True)


