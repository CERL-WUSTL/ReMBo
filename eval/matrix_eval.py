import time, sys
import numpy as np
import importlib
import itertools


def test_bruteforce_matrix(payoff0, payoff1):
    payoff0 = payoff0
    payoff1 = payoff1
    num_agents = 2
    num_act = 2
    num_type = 2
    type_comb = list(itertools.product(range(2), repeat=2))
    single_type_comb = list(itertools.product(range(2), repeat=1))
    action_comb = list(itertools.product(range(2), repeat=2))
    single_action_comb = list(itertools.product(range(2), repeat=1))
    mech_comb = list(itertools.product(action_comb, repeat=len(type_comb)))
    ir1_mech_comb = list(itertools.product(single_action_comb, repeat=len(type_comb)))
    rewards_ind_0 = dict()
    rewards_ind_1 = dict()
    rewards_total = dict()
    nash_eq = dict()
    ir1_actions = dict()
    ir2_loss = dict()
    ic1_loss = dict()
    ic2_loss = dict()

    ir1_bestresponse = [dict() for i in range(num_agents)]
    ir1_bestresponse_payoff = [dict() for i in range(num_agents)]



    for types in type_comb:
        rewards_ind_0[types] = dict()
        rewards_ind_1[types] = dict()
        rewards_total[types] = dict()
        p0 = np.array(payoff0[str(types[0]) + ' ' + str(types[1])])
        p1 = np.array(payoff1[str(types[0]) + ' ' + str(types[1])])
        for action in action_comb:
            rewards_ind_0[types][action] = p0[action[0], action[1]]
            rewards_ind_1[types][action] = p1[action[0], action[1]]
            rewards_total[types][action] = p0[action[0], action[1]] + p1[action[0], action[1]]


    for mech in mech_comb:
        ir2_loss[mech] = 0
        for i, types in enumerate(type_comb):
            ir2_loss_type = -np.inf
            for j, act in enumerate(range(num_act)):
                ir2_loss_type = max(ir2_loss_type, max(0, rewards_ind_0[types][(act, mech[i][1])] - rewards_ind_0[types][mech[i]]))
                ir2_loss_type = max(ir2_loss_type, max(0, rewards_ind_1[types][(mech[i][0], act)] - rewards_ind_1[types][mech[i]]))
            ir2_loss[mech] += ir2_loss_type
        ir2_loss[mech] /= len(type_comb)


    for i, mech in enumerate(mech_comb):
        ic1_loss[mech] = 0
        for j, types in enumerate(type_comb):
            ic1_loss_type = -np.inf
            for k, t in enumerate(range(num_type)):
                ic1_loss_type = max(ic1_loss_type, max(0, rewards_ind_0[types][mech[2 * t + types[1]]] - rewards_ind_0[types][mech[j]]))
                ic1_loss_type = max(ic1_loss_type, max(0, rewards_ind_1[types][mech[2 * types[0] + t]] - rewards_ind_1[types][mech[j]]))
            ic1_loss[mech] += ic1_loss_type
        ic1_loss[mech] /= len(type_comb)
    

    for i, mech in enumerate(mech_comb):
        ic2_loss[mech] = 0
        for j, types in enumerate(type_comb):
            ic2_loss_type = -np.inf
            for k, t in enumerate(range(num_type)):
                for m, act in enumerate(range(num_act)):
                    ic2_loss_type = max(ic2_loss_type, max(0, rewards_ind_0[types][(act, mech[2 * t + types[1]][1])]  - rewards_ind_0[types][mech[j]]))
                    ic2_loss_type = max(ic2_loss_type, max(0, rewards_ind_1[types][(mech[2 * types[0] + t][0], act)] - rewards_ind_1[types][mech[j]]))
            ic2_loss[mech] += ic2_loss_type
        ic2_loss[mech] /= len(type_comb)        
        


    for i, mech in enumerate(mech_comb):
        ic2_loss[mech] = 0
        for j, types in enumerate(type_comb):
            ic2_loss_type = 0
            for k, t in enumerate(range(num_type)):
                for m, act in enumerate(range(num_act)):
                    act0 = (act, mech[2 * t + types[1]][1])
                    act1 = (mech[2 * types[0] + t][0], act)

                    r0_d = rewards_ind_0[types][act0]
                    r1_d = rewards_ind_1[types][act1]
                    r0_m = rewards_ind_0[types][mech[j]]
                    r1_m = rewards_ind_1[types][mech[j]]

                    r0_inc = r0_d  - r0_m
                    r1_inc = r1_d - r1_m

                    ic2_loss_type = max(ic2_loss_type, max(r0_inc, r1_inc))
                    
            ic2_loss[mech] += ic2_loss_type
        ic2_loss[mech] /= len(type_comb)  

    
    for s_mech in ir1_mech_comb:
        ir1_bestresponse[0][s_mech] = {}
        ir1_bestresponse_payoff[0][s_mech] = {}
        for i, types in enumerate(type_comb):
            ir1_bestresponse[0][s_mech][types] = None
            ir1_bestresponse_payoff[0][s_mech][types] = -np.inf
            for a in range(num_act):
                if rewards_ind_0[types][(a, s_mech[i][0])] > ir1_bestresponse_payoff[0][s_mech][types]:
                    ir1_bestresponse[0][s_mech][types] = a
                    ir1_bestresponse_payoff[0][s_mech][types] = rewards_ind_0[types][(a, s_mech[i][0])]

    for s_mech in ir1_mech_comb:
        ir1_bestresponse[1][s_mech] = {}
        ir1_bestresponse_payoff[1][s_mech] = {}
        for i, types in enumerate(type_comb):
            ir1_bestresponse[1][s_mech][types] = None
            ir1_bestresponse_payoff[1][s_mech][types] = -np.inf
            for a in range(num_act):
                if rewards_ind_1[types][(s_mech[i][0], a)] > ir1_bestresponse_payoff[1][s_mech][types]:
                    ir1_bestresponse[1][s_mech][types] = a
                    ir1_bestresponse_payoff[1][s_mech][types] = rewards_ind_1[types][(s_mech[i][0], a)]

    return rewards_total, [rewards_ind_0, rewards_ind_1], ir2_loss, ic1_loss, ic2_loss, ir1_bestresponse_payoff


def compute_ir1_loss(s_mech, mech, rewards_ind, br_payoff):
    ir1_loss = 0

    type_comb = list(itertools.product(range(2), repeat=2))

    for i, types in enumerate(type_comb):
        ir1_loss_type = 0
        ir1_loss_agent_0 = br_payoff[0][s_mech[0]][types] - rewards_ind[0][types][mech[i]]
        ir1_loss_agent_1 = br_payoff[1][s_mech[1]][types] - rewards_ind[1][types][mech[i]]

        ir1_loss_type = max(0, max(ir1_loss_agent_0, ir1_loss_agent_1))
        ir1_loss += ir1_loss_type

    return (ir1_loss) / (len(type_comb))



def test_mech_matrix(idx, env, mech, bf=False, print_mech=False):
    if bf:
        bf_rewards_total, bf_rewards_ind, bf_ir2, bf_ic1, bf_ic2, bf_ir1_br_payoff = test_bruteforce_matrix(env.payoff_dict_0, env.payoff_dict_1)

    type_list = list(itertools.product(range(env.num_types), repeat=env.num_agents))
    rewards_ind_list = []
    rewards_total_list = []

    if bf:
        bf_ir1_loss_list = []
        bf_ir2_loss_list = []
        bf_ic1_loss_list = []
        bf_ic2_loss_list = []

    num_eval = mech.num_eval
    
    obs, types = env.reset()

    for n_eval in range(num_eval):
        _type = type_list[n_eval % len(type_list)]
        obs, types = env.reset_with_types(_type)
        rewards_ind = 0.
        rewards_total = 0.
        dones = np.full_like(obs, False)
        num_step = 0

        if bf:
            bf_ir1_loss = 0
            bf_ir2_loss = 0
            bf_ic1_loss = 0
            bf_ic2_loss = 0

        while (dones == False).any():
            actions = mech.greedy_policy(obs, types)
            nopart_actions = mech.greedy_nopart_policy(obs, types)
            ic_actions = mech.greedy_ic_policy(obs, types)

            if bf:
                full_mech = []
                full_nopart_mech = [[] for i in range(mech.num_agents)]
                for t in type_list:
                    act = mech.greedy_policy(obs, np.array(t))
                    nopart_act = mech.greedy_nopart_policy(obs, np.array(t))

                    for i in range(mech.num_agents):
                        full_nopart_mech[i] += [tuple((nopart_act[i][1 - i].item(),))]
                    full_mech += [tuple(act.tolist())]
                

                full_mech = tuple(full_mech)   
                full_nopart_mech = [tuple(nopart_mech) for nopart_mech in full_nopart_mech]
                full_nopart_mech = tuple(full_nopart_mech)   

                # if print_mech:
                #     print('$' * 50)
                #     print('n eval, obs, types, full_mech, full_nopart_mech: ', n_eval, obs, types, actions, full_mech, full_nopart_mech)

                bf_ir1_loss += compute_ir1_loss(full_nopart_mech, full_mech, bf_rewards_ind, bf_ir1_br_payoff)
                bf_ir2_loss += bf_ir2[full_mech]
                bf_ic1_loss += bf_ic1[full_mech]
                bf_ic2_loss += bf_ic2[full_mech]

            obs_next, rewards, dones, info = env.step(actions)

            rewards_ind += rewards
            rewards_total += rewards.sum()

            mech.insert_eval_transition(idx, n_eval, num_step, obs, actions, rewards, obs_next, dones, types, nopart_actions, ic_actions)

            obs = obs_next
            num_step += 1

        assert num_step > 0
        
        if bf:
            bf_ir1_loss_list.append(bf_ir1_loss / num_step)
            bf_ir2_loss_list.append(bf_ir2_loss / num_step)
            bf_ic1_loss_list.append(bf_ic1_loss / num_step)
            bf_ic2_loss_list.append(bf_ic2_loss / num_step)


        rewards_ind_list.append(rewards_ind)
        rewards_total_list.append(rewards_total)

    if bf:
        return type_list, np.array(rewards_ind_list).mean(axis=0), np.array(rewards_total_list).mean(axis=0), \
            np.array(bf_ir1_loss_list).mean(axis=0), np.array(bf_ir2_loss_list).mean(axis=0), \
            np.array(bf_ic1_loss_list).mean(axis=0), np.array(bf_ic2_loss_list).mean(axis=0)
    else:
        return type_list, np.array(rewards_ind_list).mean(axis=0), np.array(rewards_total_list).mean(axis=0)



def compute_eval_mech_matrix(mech, eval_logger):
    rewards_ind = dict()
    rewards_total = dict()
    num_eval = mech.num_eval
    buffer = mech.eval_buffer
    buffer_size = buffer.size

    for i in range(buffer_size):
        rewards_ind_list = []
        rewards_total_list = []
        ir1_loss_list = []
        ir2_loss_list = []
        ic1_loss_list = []
        ic2_loss_list = []
        for j in range(num_eval):
            batch = buffer.get(i, j)
            _rewards_ind = batch.rewards
            _rewards_total = batch.rewards.sum(axis=-1)

            _ir1_loss, _ir2_loss, _ic1_loss, _ic2_loss = mech.compute_loss(batch.obs, batch.types, 
                                                                           batch.actions, batch.nopart_actions, 
                                                                           batch.ic_actions)

            # print("obs: ", batch.obs, "types:", batch.types, "actions: ", batch.actions, "rewards: ", batch.rewards)

            rewards_ind_list += [_rewards_ind.sum(axis=-2)]
            rewards_total_list += [_rewards_total.sum().item()]
            ir1_loss_list += [_ir1_loss]
            ir2_loss_list += [_ir2_loss]
            ic1_loss_list += [_ic1_loss]
            ic2_loss_list += [_ic2_loss]

        rewards_ind = np.array(rewards_ind_list).mean(axis=0)
        rewards_total = np.array(rewards_total_list).mean(axis=0)
        ir1_loss = np.array(ir1_loss_list).mean(axis=0)
        ir2_loss = np.array(ir2_loss_list).mean(axis=0)
        ic1_loss = np.array(ic1_loss_list).mean(axis=0)
        ic2_loss = np.array(ic2_loss_list).mean(axis=0)

        eval_logger.log(i, rewards_ind, rewards_total, ir1_loss, ir2_loss, ic1_loss, ic2_loss)


def test_mech_general_matrix(env, mech):
    type_list = list(itertools.product(range(env.num_types), repeat=env.num_agents))
    rewards_ind = dict()
    rewards_total = dict()
    ir1_loss = dict()
    ir2_loss = dict()
    ic1_loss = dict()
    ic2_loss = dict()

    obs, types = env.reset()

    for _type in type_list:
        obs, types = env.reset_with_types(_type)
        rewards_ind[_type] = 0.
        rewards_total[_type] = 0.
        dones = np.full_like(obs, False)
        num_step = 0
        while (dones == False).any():
            actions = mech.greedy_policy(obs, types)

            obs_next, rewards, dones, info = env.step(actions)
            ir1_loss, ir2_loss, ic1_loss, ic2_loss = mech.compute_loss(obs, types, actions)

            rewards_ind[_type] += rewards

            rewards_total[_type] += rewards.sum()

            ir1_loss[_type] += ir1_loss
            ir2_loss[_type] += ir2_loss
            ic1_loss[_type] += ic1_loss
            ic2_loss[_type] += ic2_loss

            obs = obs_next
            num_step += 1

        rewards_ind[_type] /= num_step
        rewards_total[_type] /= num_step
        ir1_loss[_type] /= num_step
        ir2_loss[_type] /= num_step
        ic1_loss[_type] /= num_step
        ic2_loss[_type] /= num_step

    return type_list, rewards_ind, rewards_total


if __name__ == "__main__":
    config_file = importlib.import_module('.' + sys.argv[1], 'config')
    config = config_file.get_config()
    test_bruteforce_matrix(config.env.payoff_dict_0, config.env.payoff_dict_1)