import time
import numpy as np
import itertools


def test_mech_congestion(idx, env, mech):
    rewards_ind_list = []
    rewards_total_list = []

    num_eval = mech.num_eval

    for n_eval in range(num_eval):
        obs, types, action_mask = env.reset()
        rewards_ind = 0.
        rewards_total = 0.
        dones = np.full_like(obs, False)
        num_step = 0

        while (dones == False).any():
            actions = mech.greedy_policy(obs, types, action_mask)
            nopart_actions = mech.greedy_nopart_policy(obs, types, action_mask)
            ic_actions = mech.greedy_ic_policy(obs, types, action_mask)

            obs_next, rewards, dones, action_mask_next = env.step(actions)

            rewards_ind += rewards
            rewards_total += rewards.sum()

            mech.insert_eval_transition(idx, n_eval, num_step, obs, actions, rewards, obs_next, dones, types, 
                                        nopart_actions, ic_actions, action_mask, action_mask_next, env.success.astype(np.float32).mean())

            obs = obs_next
            action_mask = action_mask_next
            num_step += 1

        rewards_ind_list.append(rewards_ind)
        rewards_total_list.append(rewards_total)

    return np.array(rewards_ind_list).mean(axis=0), np.array(rewards_total_list).mean(axis=0)



def compute_eval_mech_congestion(mech, eval_logger, start=0):
    rewards_ind = dict()
    rewards_total = dict()
    num_eval = mech.num_eval
    buffer = mech.eval_buffer
    buffer_size = buffer.size

    for i in range(start, buffer_size):
        rewards_ind_list = []
        rewards_total_list = []
        ir1_loss_list = []
        ir2_loss_list = []
        ic1_loss_list = []
        ic2_loss_list = []
        success_list = []
        for j in range(num_eval):
            batch = buffer.get(i, j)
            _rewards_ind = batch.rewards
            _rewards_total = batch.rewards.sum(axis=-1)
            _success = batch.success

            _ir1_loss, _ir2_loss, _ic1_loss, _ic2_loss = mech.compute_loss(batch.obs, batch.types, batch.actions, batch.nopart_actions, 
                                                                           batch.ic_actions, batch.action_mask)

            rewards_ind_list += [_rewards_ind.sum(axis=-2)]
            rewards_total_list += [_rewards_total.sum().item()]
            ir1_loss_list += [_ir1_loss]
            ir2_loss_list += [_ir2_loss]
            ic1_loss_list += [_ic1_loss]
            ic2_loss_list += [_ic2_loss]
            success_list += [_success.item()]

        rewards_ind = np.array(rewards_ind_list).mean(axis=0)
        rewards_total = np.array(rewards_total_list).mean(axis=0)
        ir1_loss = np.array(ir1_loss_list).mean(axis=0)
        ir2_loss = np.array(ir2_loss_list).mean(axis=0)
        ic1_loss = np.array(ic1_loss_list).mean(axis=0)
        ic2_loss = np.array(ic2_loss_list).mean(axis=0)
        success = np.array(success_list).mean(axis=0)

        eval_logger.log(i, rewards_ind, rewards_total, ir1_loss, ir2_loss, ic1_loss, ic2_loss, success)
