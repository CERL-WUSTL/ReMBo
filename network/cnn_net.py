from typing import Sequence, Tuple, Callable, Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from ml_collections import ConfigDict
from functools import partial


from util.myfunctools import PRNGKey, Params, Shape, Dtype, InfoDict
from network.common import MLP, CNN, default_init
from util.myfunctools import get_actions_nonflat_1hot_batch
from util.myfunctools import index_agent


class ActorCNN(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: False


    def setup(self):
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            hiddens = (self.n_h1, self.n_h2, self.num_actions)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
        self.mlp = MLP(hiddens)


    def __call__(self, 
                 obs: jnp.ndarray,
                 types: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        
        if len(obs.shape) == 2:
            obs = jnp.expand_dims(obs, axis=0)
        if len(types.shape) == 2:
            types = jnp.expand_dims(types, axis=0)


        if self.index:
            def compute_output(i):
                x = jnp.concatenate([obs, types], axis=-1)
                _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                _x = x.copy()
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                conv_out = self.cnn(_x)
                indexed_agent = index_agent(i.astype(int), self.num_agents)

                out = jnp.concatenate([conv_out, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                out = self.mlp(out)
                return out
        
            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))))
            logits = jnp.swapaxes(output, 0, 1)


        else:
            x = jnp.concatenate([obs, types], axis=-1)

            conv_out = CNN(self.n_filters,
                                self.kernel,
                                self.stride)(x)
                
            outputs = self.mlp(conv_out)

            logits = outputs.reshape(-1, self.num_agents, self.num_actions)

        probs = nn.softmax(logits)

        probs = (1 - epsilon) * probs + epsilon / self.num_actions
        log_probs = jnp.log(probs)
        return log_probs.reshape(-1, self.num_agents * self.num_actions)
    

class ActorCNN1AgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool = False

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_actions)
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            self.mlp = MLP(hiddens)
        else:
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]

    
    def __call__(self, 
                 obs: jnp.ndarray,
                 types_list: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        output = []

        b_s, a_s, o_s = obs.shape

        if self.index:
            def compute_output(i, types):

                _exc_i = jnp.expand_dims(obs[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(obs[:, 0, :], axis=-2)
                _obs = obs.copy()
                _obs = jax.lax.dynamic_update_slice_in_dim(_obs, _exc_i, 0, axis=-2)
                _obs = jax.lax.dynamic_update_slice_in_dim(_obs, _exc_0, i, axis=-2)
                conv_out = self.cnn(_obs)
                indexed_agent = index_agent(i, self.num_agents)
                out = jnp.concatenate([conv_out, types, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                out = self.mlp(out)
                probs = nn.softmax(out)
                probs = (1 - epsilon) * probs + epsilon / self.num_actions
                log_probs = jnp.log(probs)
                return log_probs
            
            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list)

        else:

            for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
                conv_out = self.cnn(obs)
                out = jnp.concatenate([conv_out, types], axis=-1)
                out = mlp(out)
                probs = nn.softmax(out)
                probs = (1 - epsilon) * probs + epsilon / self.num_actions
                log_probs = jnp.log(probs)
                output.append(log_probs)

        return jnp.array(output)


class ActorCNNNAgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    num_types: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool =  False

    def setup(self):
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            hiddens = (self.n_h1, self.n_h2, self.num_actions)
            self.mlp = MLP(hiddens)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]

    
    def __call__(self, 
                 obs: jnp.ndarray,
                 types_list: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        output = []
        
        if self.index:

            def compute_output(i, types):
                masked_types = jax.lax.dynamic_update_slice_in_dim(types, jnp.zeros((types.shape[0], 1, self.num_types), dtype=jnp.int32), i, axis=-2)

                x = jnp.concatenate([obs, masked_types], axis=-1)

                _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                _x = x.copy()
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                indexed_agent = index_agent(i.astype(int), self.num_agents)


                def compute_suboutput(j):
                    __exc_j = jnp.expand_dims(_x[:, j, :], axis=-2)
                    __exc_0 = jnp.expand_dims(_x[:, 0, :], axis=-2)
                    __exc_last = jnp.expand_dims(_x[:, 0, :], axis=-2)
                    __x = _x.copy()
                    __x = jax.lax.dynamic_update_slice_in_dim(__x, __exc_j, 0, axis=-2)
                    __x = jax.lax.dynamic_update_slice_in_dim(__x, __exc_0, -1, axis=-2)
                    __x = jax.lax.dynamic_update_slice_in_dim(__x, __exc_last, j, axis=-2)

                    conv_out = self.cnn(__x)
                    _indexed_agent = index_agent(j.astype(int), self.num_agents)

                    out = jnp.concatenate([conv_out, jnp.tile(_indexed_agent, (conv_out.shape[0], 1)), 
                                           jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                    out = self.mlp(out)
                    return out


                output = jax.vmap(compute_suboutput)(jnp.array(list(range(self.num_agents))))

                out = jnp.swapaxes(output, 0, 1)

                out = jax.lax.dynamic_update_slice_in_dim(out, jnp.full((out.shape[0], 1, self.num_actions), 1/self.num_actions), i, axis=-2)

                logits = out
                probs = nn.softmax(logits)
                probs = (1 - epsilon) * probs + epsilon / self.num_actions
                log_probs = jnp.log(probs)

                out =  log_probs.reshape(out.shape[0], self.num_agents * self.num_actions)
                return out

            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list)

        else:
            for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
                masked_types = types.at[..., i, :].set(jnp.zeros((self.num_types), dtype=jnp.int32))
                x = jnp.concatenate([obs, masked_types], axis=-1)
                conv_out = self.cnn(x)
                out = mlp(conv_out)
                out = out.at[..., i*self.num_actions:(i+1)*self.num_actions].set(1/self.num_actions)
                logits = out.reshape(*out.shape[:-1], self.num_agents, self.num_actions)
                probs = nn.softmax(logits)
                probs = (1 - epsilon) * probs + epsilon / self.num_actions
                log_probs = jnp.log(probs)
                out =  log_probs.reshape(*out.shape[:-1], self.num_agents * self.num_actions)
                output.append(out)

        return jnp.array(output)


class CritictCNN(nn.Module):
    num_agents: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    shared_reward: bool

    @nn.compact
    def __call__(self, obs: jnp.ndarray, types: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        if self.shared_reward:
            hiddens = (self.n_h1, self.n_h2, 1)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents)
        x = jnp.concatenate([obs, types, actions], axis=-1)
        conv_out = CNN(self.n_filters,
                           self.kernel,
                           self.stride)(x)
        output = MLP(hiddens)(conv_out)
        return output
    


class CritictCNNVDN(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool = False

    def setup(self):
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            hiddens = (self.n_h1, self.n_h2, self.num_actions)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
        self.mlp = MLP(hiddens)


    def __call__(self, obs: jnp.ndarray, types: jnp.ndarray) -> jnp.ndarray:
        if len(obs.shape) == 2:
            obs = jnp.expand_dims(obs, axis=0)
        if len(types.shape) == 2:
            types = jnp.expand_dims(types, axis=0)

        if self.index:
            def compute_output(i):
                x = jnp.concatenate([obs, types], axis=-1)
                _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                _x = x.copy()
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                conv_out = self.cnn(_x)
                indexed_agent = index_agent(i.astype(int), self.num_agents)

                out = jnp.concatenate([conv_out, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                out = self.mlp(out)
                return out
        
            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))))
            outputs = jnp.swapaxes(output, 0, 1).reshape(-1, self.num_agents * self.num_actions)

        else:
            x = jnp.concatenate([obs, types], axis=-1)

            conv_out = self.cnn(x)
                
            outputs = self.mlp(conv_out)

        return outputs



    

class CritictCNNNAgent(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool = False
    bayes: bool = False

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_actions)
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            self.mlp = MLP(hiddens)
        else:
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        output = []

        if self.index:
            
            if self.bayes:
                def compute_output(i, types):
                    other_act = jax.lax.dynamic_update_slice_in_dim(actions, jnp.zeros((actions.shape[0], 1, self.num_actions), dtype=actions.dtype), i, axis=-2)
                    x = jnp.concatenate([obs, other_act], axis=-1)

                    _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                    _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                    _x = x.copy()
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                    conv_out = self.cnn(_x)
                    indexed_agent = index_agent(i.astype(int), self.num_agents)
                    out = jnp.concatenate([conv_out, types, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                    out = self.mlp(out)
                    return out
                
                output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list)
            else:
                def compute_output(i):
                    types = jnp.swapaxes(types_list, 0, 1)
                    other_act = jax.lax.dynamic_update_slice_in_dim(actions, jnp.zeros((actions.shape[0], 1, self.num_actions), dtype=actions.dtype), i, axis=-2)

                    x = jnp.concatenate([obs, types, other_act], axis=-1)

                    _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                    _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                    _x = x.copy()
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                    conv_out = self.cnn(_x)

                    indexed_agent = index_agent(i.astype(int), self.num_agents)

                    out = jnp.concatenate([conv_out, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                    out = self.mlp(out)
                    return out
                
                output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))))

        else:

            if self.bayes:
                for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
                    other_act = actions.at[..., i, :].set(jnp.zeros((self.num_actions), dtype=jnp.int32))
                    x = jnp.concatenate([obs, other_act], axis=-1)
                    conv_out = self.cnn(x)
                    out = jnp.concatenate([conv_out, types], axis=-1)
                    out = mlp(out)
                    output.append(out)

            else:
                types = jnp.swapaxes(types_list, 0, 1)
                for i, mlp in enumerate(self.mlp_list):
                    other_act = actions.at[..., i, :].set(jnp.zeros((self.num_actions), dtype=jnp.int32))
                    x = jnp.concatenate([obs, types, other_act], axis=-1)
                    conv_out = self.cnn(x)
                    out = mlp(conv_out)
                    output.append(out)
                
            output = jnp.array(output)

        return jnp.swapaxes(output, 0, 1)
    

class CritictCNN1AgentNoPartVDN(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool = False

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, self.num_actions)
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            self.mlp = MLP(hiddens)
        else:
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]

    
    def __call__(self, 
                 obs: jnp.ndarray,
                 types_list: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        output = []

        b_s, a_s, o_s = obs.shape

        if self.index:
            def compute_output(i, types):

                _exc_i = jnp.expand_dims(obs[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(obs[:, 0, :], axis=-2)
                _obs = obs.copy()
                _obs = jax.lax.dynamic_update_slice_in_dim(_obs, _exc_i, 0, axis=-2)
                _obs = jax.lax.dynamic_update_slice_in_dim(_obs, _exc_0, i, axis=-2)
                conv_out = self.cnn(_obs)
                indexed_agent = index_agent(i, self.num_agents)
                out = jnp.concatenate([conv_out, types, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                out = self.mlp(out)
                return out
            
            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list)

        else:

            for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
                conv_out = self.cnn(obs)
                out = jnp.concatenate([conv_out, types], axis=-1)
                out = mlp(out)
                output.append(out)

        return jnp.array(output)
    

class CritictCNN1AgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool = False
    bayes: bool = False

    def setup(self):
        hiddens = (self.n_h1, self.n_h2, 1)
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            self.mlp = MLP(hiddens)
        else:
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray, actions_list: jnp.ndarray) -> jnp.ndarray:
        output = []
        
        if self.index:
            if self.bayes:
                def compute_output(i, types, actions):

                    x = jnp.concatenate([obs, actions], axis=-1)

                    _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                    _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                    _x = x.copy()
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                    conv_out = self.cnn(_x)
                    indexed_agent = index_agent(i.astype(int), self.num_agents)
                    out = jnp.concatenate([conv_out, types[:, i, :].reshape(conv_out.shape[0], -1), jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                    out = self.mlp(out)
                    return out
                
                output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list, actions_list)
            else:
                def compute_output(i, types, actions):

                    x = jnp.concatenate([obs, types, actions], axis=-1)

                    _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                    _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                    _x = x.copy()
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                    _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                    conv_out = self.cnn(_x)
                    indexed_agent = index_agent(i.astype(int), self.num_agents)
                    out = jnp.concatenate([conv_out, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                    out = self.mlp(out)
                    return out
                
                output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list, actions_list)

        else:

            if self.bayes:
                for i, (mlp, types, actions) in enumerate(zip(self.mlp_list, types_list, actions_list)):
                    x = jnp.concatenate([obs, actions], axis=-1)
                    conv_out = self.cnn(x)
                    out = jnp.concatenate([conv_out, types[:, i, :].reshape(conv_out.shape[0], -1)], axis=-1)
                    out = mlp(out)
                    output.append(out)
            else:
                for i, (mlp, types, actions) in enumerate(zip(self.mlp_list, types_list, actions_list)):
                    x = jnp.concatenate([obs, types, actions], axis=-1)
                    conv_out = self.cnn(x)
                    out = mlp(conv_out)
                    output.append(out)

            output = jnp.array(output)

        return output
    

class CritictCNNNAgentNoPartVDN(nn.Module):
    num_agents: int
    num_actions: int
    num_types: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool = False

    def setup(self):
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            hiddens = (self.n_h1, self.n_h2, self.num_actions)
            self.mlp = MLP(hiddens)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents * self.num_actions)
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]

    
    def __call__(self, 
                 obs: jnp.ndarray,
                 types_list: jnp.ndarray,
                 epsilon: float = 0.0) -> jnp.ndarray:
        output = []
        
        if self.index:

            def compute_output(i, types):
                masked_types = jax.lax.dynamic_update_slice_in_dim(types, jnp.zeros((types.shape[0], 1, self.num_types), dtype=jnp.int32), i, axis=-2)

                x = jnp.concatenate([obs, masked_types], axis=-1)

                _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                _x = x.copy()
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                indexed_agent = index_agent(i.astype(int), self.num_agents)

                def compute_suboutput(j):
                    __exc_j = jnp.expand_dims(_x[:, j, :], axis=-2)
                    __exc_0 = jnp.expand_dims(_x[:, 0, :], axis=-2)
                    __exc_last = jnp.expand_dims(_x[:, 0, :], axis=-2)
                    __x = _x.copy()
                    __x = jax.lax.dynamic_update_slice_in_dim(__x, __exc_j, 0, axis=-2)
                    __x = jax.lax.dynamic_update_slice_in_dim(__x, __exc_0, -1, axis=-2)
                    __x = jax.lax.dynamic_update_slice_in_dim(__x, __exc_last, j, axis=-2)

                    conv_out = self.cnn(__x)
                    _indexed_agent = index_agent(j.astype(int), self.num_agents)


                    out = jnp.concatenate([conv_out, jnp.tile(_indexed_agent, (conv_out.shape[0], 1)), 
                                           jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                    out = self.mlp(out)
                    return out

                
                output = jax.vmap(compute_suboutput)(jnp.array(list(range(self.num_agents))))

                output = jnp.swapaxes(output, 0, 1)
                out = output.reshape(output.shape[0], self.num_agents * self.num_actions)
                out = jax.lax.dynamic_update_slice_in_dim(out, jnp.full((out.shape[0], self.num_actions), 0.), i*self.num_actions, axis=-1)
                return out

            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list)

        else:
            for i, (mlp, types) in enumerate(zip(self.mlp_list, types_list)):
                masked_types = types.at[..., i, :].set(jnp.zeros((self.num_types), dtype=jnp.int32))
                x = jnp.concatenate([obs, masked_types], axis=-1)
                conv_out = self.cnn(x)
                out = mlp(conv_out)
                out = out.at[..., i*self.num_actions:(i+1)*self.num_actions].set(0)
                output.append(out)

        return jnp.array(output)
    

class CritictCNNNAgentNoPart(nn.Module):
    num_agents: int
    num_actions: int
    n_filters: int
    kernel: Sequence[int]
    stride: Sequence[int]
    n_h1: int
    n_h2: int
    index: bool
    shared_reward: bool
    

    def setup(self):
        if self.shared_reward:
            hiddens = (self.n_h1, self.n_h2, 1)
        else:
            hiddens = (self.n_h1, self.n_h2, self.num_agents)
        self.cnn = CNN(self.n_filters,
                           self.kernel,
                           self.stride)
        if self.index:
            self.mlp = MLP(hiddens)
        else:
            self.mlp_list = [MLP(hiddens) for _ in range(self.num_agents)]


    def __call__(self, obs: jnp.ndarray, types_list: jnp.ndarray, actions_list: jnp.ndarray) -> jnp.ndarray:
        output = []
        
        if self.index:
            def compute_output(i, types, actions):
                x = jnp.concatenate([obs, types, actions], axis=-1)

                _exc_i = jnp.expand_dims(x[:, i, :], axis=-2)
                _exc_0 = jnp.expand_dims(x[:, 0, :], axis=-2)
                _x = x.copy()
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_i, 0, axis=-2)
                _x = jax.lax.dynamic_update_slice_in_dim(_x, _exc_0, i, axis=-2)

                conv_out = self.cnn(_x)

                indexed_agent = index_agent(i.astype(int), self.num_agents)
                out = jnp.concatenate([conv_out, jnp.tile(indexed_agent, (conv_out.shape[0], 1))], axis=-1)
                out = self.mlp(out)
                return out
            
            output = jax.vmap(compute_output)(jnp.array(list(range(self.num_agents))), types_list, actions_list)

        else:

            for i, (mlp, types, actions) in enumerate(zip(self.mlp_list, types_list, actions_list)):
                x = jnp.concatenate([obs, types, actions], axis=-1)
                conv_out = self.cnn(x)
                out = mlp(conv_out)
                output.append(out)

            output = jnp.array(output)

        return output
