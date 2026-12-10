from typing import Sequence, Tuple, Callable, Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
from functools import partial


from util.myfunctools import PRNGKey, Params, Shape, Dtype, InfoDict
from network.common import MLP, default_init
from util.myfunctools import get_actions_nonflat_1hot_batch


class ActorMLP(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int

    @nn.compact
    def __call__(self, 
                 obs: jnp.ndarray,
                 types: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
        x = jnp.concatenate([obs, types], axis=-1)
        outputs = MLP(hiddens)(x)
        logits = outputs.reshape(-1, self.num_agents, self.num_actions)
        probs = nn.softmax(logits)
        probs = (1 - epsilon) * probs + epsilon / self.num_actions
        log_probs = jnp.log(probs)
        return log_probs.reshape(-1, self.num_agents * self.num_actions)
    

class ActorMLP1AgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_actions)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]

    
    def __call__(self, 
                 obs: jnp.ndarray,
                 types_list: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        output_list = []
        
        for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
            concat = jnp.concatenate([obs, types], axis=-1)
            out = mlp(concat)
            probs = nn.softmax(out)
            probs = (1 - epsilon) * probs + epsilon / self.num_actions
            log_probs = jnp.log(probs)
            output_list.append(log_probs)

        return jnp.array(output_list)
    

class ActorMLPNAgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    num_types: int
    n_h1: int
    n_h2: int

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]

    
    def __call__(self, 
                 obs: jnp.ndarray,
                 types_list: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        output_list = []
        
        for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
            masked_types = types.at[..., i*self.num_types:(i+1)*self.num_types].set(0)
            concat = jnp.concatenate([obs, masked_types], axis=-1)

            out = mlp(concat)
            out = out.at[..., i*self.num_actions:(i+1)*self.num_actions].set(1/self.num_actions)
            logits = out.reshape(*out.shape[:-1], self.num_agents, self.num_actions)
            probs = nn.softmax(logits)
            probs = (1 - epsilon) * probs + epsilon / self.num_actions
            log_probs = jnp.log(probs)
            out =  log_probs.reshape(*out.shape[:-1], self.num_agents * self.num_actions)
            output_list.append(out)

        return jnp.array(output_list)


class CritictMLP(nn.Module):
    num_agents: int
    n_h1: int
    n_h2: int
    shared_reward: bool

    @nn.compact
    def __call__(self, obs: jnp.ndarray, types: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([obs, types, actions], axis=-1)
        if self.shared_reward:
            hiddens = (self.n_h1, self.n_h2, 1)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents)
        output = MLP(hiddens)(x)
        return output
    

class CritictMLPVDN(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int

    @nn.compact
    def __call__(self, obs: jnp.ndarray, types: jnp.ndarray) -> jnp.ndarray:
        x = jnp.concatenate([obs, types], axis=-1)
        hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
        output = MLP(hiddens)(x)
        return output
    

class CritictMLPNAgent(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int
    bayes: False

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_actions)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        output_list = []
        
        if self.bayes:
            for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
                other_act = actions.at[..., i*self.num_actions:(i+1)*self.num_actions].set(0)
                concat = jnp.concatenate([obs, types, other_act], axis=-1)
                out = mlp(concat)
                output_list.append(out)
        else:
            types = jnp.swapaxes(types_list, 0, 1)
            types = types.reshape(types.shape[0], -1)
            for i, (mlp) in enumerate(self.mlp_list):
                other_act = actions.at[..., i*self.num_actions:(i+1)*self.num_actions].set(0)
                concat = jnp.concatenate([obs, types, other_act], axis=-1)
                out = mlp(concat)
                output_list.append(out)

        return jnp.swapaxes(jnp.array(output_list), 0, 1)
    

class CritictMLP1AgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int
    bayes: False

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, 1)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray, actions_list: jnp.ndarray) -> jnp.ndarray:
        output_list = []

        if self.bayes:
            for i, (mlp, types, actions) in enumerate(zip(self.mlp_list, types_list, actions_list)):
                concat = jnp.concatenate([obs, types, actions], axis=-1)
                out = mlp(concat)
                output_list.append(out)
        else:
            types = jnp.swapaxes(types_list, 0, 1)
            types = types.reshape(types.shape[0], -1)
            for i, (mlp, actions) in enumerate(zip(self.mlp_list, actions_list)):
                concat = jnp.concatenate([obs, types, actions], axis=-1)
                out = mlp(concat)
                output_list.append(out)

        return jnp.array(output_list)
    

class CritictMLP1AgentNoPartVDN(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_actions)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray) -> jnp.ndarray:
        output_list = []

        types = jnp.swapaxes(types_list, 0, 1)
        types = types.reshape(types.shape[0], -1)
        for i, mlp in enumerate(self.mlp_list):
            concat = jnp.concatenate([obs, types], axis=-1)
            out = mlp(concat)
            output_list.append(out)

        return jnp.array(output_list)
    

class CritictMLPNAgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    n_h1: int
    n_h2: int
    shared_reward: bool

    def setup(self):
        if self.shared_reward:
            hiddens = (self.n_h1, self.n_h2, 1)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray, actions_list: jnp.ndarray) -> jnp.ndarray:
        output_list = []

        for i, (mlp, types, actions) in enumerate(zip(self.mlp_list, types_list, actions_list)):
            concat = jnp.concatenate([obs, types, actions], axis=-1)
            out = mlp(concat)
            output_list.append(out)

        return jnp.array(output_list)
    

class CritictMLPNAgentNoPartVDN(nn.Module):
    num_agents: int
    num_actions: int
    num_types: int
    n_h1: int
    n_h2: int

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
        self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray) -> jnp.ndarray:
        output_list = []

        for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
            masked_types = types.at[..., i*self.num_types:(i+1)*self.num_types].set(0)
            concat = jnp.concatenate([obs, masked_types], axis=-1)
            out = mlp(concat)
            output_list.append(out)

        return jnp.array(output_list)

    