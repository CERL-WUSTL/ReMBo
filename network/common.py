import os
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

from functools import partial
from util.myfunctools import get_actions_nonflat_1hot_batch


from flax.training import train_state


PRNGKey = Any
Params = flax.core.FrozenDict[str, Any]
PRNGKey = Any
Shape = Sequence[int]
Dtype = Any  
InfoDict = Dict[str, float]



def default_init(scale: Optional[float] = jnp.sqrt(2)):
    return nn.initializers.orthogonal(scale)

# def default_init():
#     return nn.initializers.glorot_uniform()

# def default_init():
#     return nn.initializers.variance_scaling(scale=2.0, mode='fan_in', distribution='uniform')


class MLP(nn.Module):
    hidden_dims: Sequence[int]
    activations: Callable[[jnp.ndarray], jnp.ndarray] = nn.tanh
    activate_final: int = False
    dropout_rate: Optional[float] = None
    kernel_init: Callable = default_init()

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        for i, size in enumerate(self.hidden_dims):
            x = nn.Dense(size, kernel_init=self.kernel_init)(x)
            # x = nn.Dense(size)(x)
            if i + 1 < len(self.hidden_dims) or self.activate_final:
                x = self.activations(x)
                if self.dropout_rate is not None:
                    x = nn.Dropout(rate=self.dropout_rate)(
                        x, deterministic=not training)
        return x
    

class CNN(nn.Module):
    feature: int
    kernel: Sequence[int]
    stride: Sequence[int]
    padding: str = "SAME"
    kernel_init: Callable = default_init()

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        x = x.astype(jnp.float32)
        if len(x.shape) == 3:
            x = jnp.expand_dims(x, axis=-1)
        x = nn.Conv(self.feature,
                    kernel_size=self.kernel,
                    strides=self.stride,
                    kernel_init=self.kernel_init,
                    padding=self.padding)(x)
        x = nn.relu(x)
        if len(x.shape) == 4:
            x = x.reshape([x.shape[0], -1])
        else:
            x = x.reshape([-1])
        return x
    

# @partial(jax.jit, static_argnums=(2,))
def sample_actions(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types,
                        epsilon)

    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8

    log_probs = log_probs.reshape((-1, num_agents, num_actions))

    actions = jax.random.categorical(key, log_probs)
    actions = actions.reshape(-1, num_agents)
    return actions


# @partial(jax.jit, static_argnums=(2,))
def sample_nopart_multi_actions(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types, epsilon)

    if action_mask is not None:
        action_mask = jnp.tile(action_mask, (num_agents, 1, 1))
        
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8

    log_probs = log_probs.reshape((num_agents, -1, num_agents, num_actions))

    actions = jax.random.categorical(key, log_probs)
    actions = actions.reshape(num_agents, -1, num_agents)

    return actions


# @partial(jax.jit, static_argnums=(2,))
def sample_nopart_single_actions(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types, epsilon)
    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8

    actions = jax.random.categorical(key, log_probs)

    return actions


def sample_gumbel(
        key: PRNGKey,
        shape: Any, 
        eps: float = 1e-20) -> Tuple[PRNGKey, jnp.ndarray]:
    
    U = jax.random.uniform(key, shape)

    return -jnp.log(-jnp.log(U + eps) + eps)


def gumbel_softmax_sample(
        key: PRNGKey,
        logits: jnp.ndarray,
        temperature: float) -> Tuple[PRNGKey, jnp.ndarray]:
    
    y = logits + sample_gumbel(key, logits.shape)
    
    return jax.nn.softmax(y /  temperature, -1)


def gumbel_softmax(
        key: PRNGKey,
        logits: jnp.ndarray,
        num_actions: int,
        temperature: float,
        hard: bool = False) -> Tuple[PRNGKey, jnp.ndarray]:

    y = gumbel_softmax_sample(key, logits, temperature)

    if hard:
        ind = y.argmax(-1, keepdims=True)
        if len(ind.shape) == 3:
            y_hard = get_actions_nonflat_1hot_batch(ind, num_actions)
        elif len(ind.shape) == 4:
            y_hard = jax.vmap(get_actions_nonflat_1hot_batch, (0, None), 0)(ind, num_actions)
        else:
            raise NotImplementedError
        y = y_hard - jax.lax.stop_gradient(y) + y
    
    return y


# @partial(jax.jit, static_argnums=(2,))
def sample_actions_gumbel(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None,
        temperature: float = 1.,
        hard: bool = True,) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types,
                        epsilon)

    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8
    log_probs = log_probs.reshape((-1, num_agents, num_actions))

    actions = gumbel_softmax(key, log_probs, num_actions, temperature, hard)
    actions = actions.reshape(-1, num_agents * num_actions)    
    return actions

    # logits = log_probs.reshape(-1, num_agents, num_actions)
    # probs = nn.softmax(logits)
    # return probs.reshape(-1, num_agents * num_actions)


def sample_q_actions_gumbel(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        q_def: nn.Module,
        q_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None,
        temperature: float = 1.,
        hard: bool = True,) -> Tuple[PRNGKey, jnp.ndarray]:
    

    q_val = q_def.apply({'params': q_params}, obs, types)
    q_val = q_val.reshape((-1, num_agents * num_actions))
    if action_mask is not None:
        q_val = q_val * action_mask + (1 - action_mask) * -1e8
                            
    q_val = q_val.reshape((-1, num_agents, num_actions))

    actions = gumbel_softmax(key, q_val, num_actions, temperature, hard)
    actions = actions.reshape(-1, num_agents * num_actions)    
    return actions


# @partial(jax.jit, static_argnums=(1, 2, 3,))
def sample_nopart_single_actions_gumbel(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None,
        temperature: float = 1.0,
        hard: bool = True) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types)

    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8
    actions = gumbel_softmax(key, log_probs, num_actions, temperature, hard)

    return actions

def sample_nopart_single_q_actions_gumbel(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        q_def: nn.Module,
        q_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None,
        temperature: float = 1.0,
        hard: bool = True) -> Tuple[PRNGKey, jnp.ndarray]:

    q_val = q_def.apply({'params': q_params}, obs, types)

    if action_mask is not None:
        q_val = q_val * action_mask + (1 - action_mask) * -1e8
    actions = gumbel_softmax(key, q_val, num_actions, temperature, hard)

    return actions

# @partial(jax.jit, static_argnums=(2,))
def sample_nopart_multi_actions_gumbel(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        q_def: nn.Module,
        q_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None,
        temperature: float = 1.0,
        hard: bool = True) -> Tuple[PRNGKey, jnp.ndarray]:

    q_val = q_def.apply({'params': q_params}, obs, types)

    if action_mask is not None:
        q_val = q_val * action_mask + (1 - action_mask) * -1e8
    q_val = q_val.reshape((num_agents, -1, num_agents, num_actions))

    actions = gumbel_softmax(key, q_val, num_actions, temperature, hard)

    actions = actions.reshape(num_agents, -1, num_agents * num_actions)    
    return actions


def sample_nopart_multi_q_actions_gumbel(
        key: PRNGKey,
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None,
        temperature: float = 1.0,
        hard: bool = True) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types)
    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8
    log_probs = log_probs.reshape((num_agents, -1, num_agents, num_actions))

    actions = gumbel_softmax(key, log_probs, num_actions, temperature, hard)

    actions = actions.reshape(num_agents, -1, num_agents * num_actions)    
    return actions


@partial(jax.jit, static_argnums=(0, 1, 2))
def greedy_nopart_single_actions(
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None
        ) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types, epsilon)
    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8
    probs = nn.softmax(log_probs)

    actions = probs.argmax(-1)

    return actions


@partial(jax.jit, static_argnums=(0, 1, 2))
def greedy_nopart_multi_actions(
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types, epsilon)
    if action_mask is not None:
       log_probs = log_probs * action_mask + (1 - action_mask) * -1e8

    probs = nn.softmax(log_probs.reshape((num_agents, -1, num_agents, num_actions)))
    actions = probs.argmax(-1)
    actions = actions = actions.reshape(num_agents, -1, num_agents)

    return actions


@partial(jax.jit, static_argnums=(0, 1, 2))
def greedy_nopart_single_q_actions(
        num_agents: int,
        num_actions: int,
        q_def: nn.Module,
        q_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None
        ) -> Tuple[PRNGKey, jnp.ndarray]:

    q_val = q_def.apply({'params': q_params}, obs, types)
    if action_mask is not None:
        q_val = q_val * action_mask + (1 - action_mask) * -1e8

    actions = q_val.argmax(-1)

    return actions


@partial(jax.jit, static_argnums=(0, 1, 2))
def greedy_nopart_multi_q_actions(
        num_agents: int,
        num_actions: int,
        q_def: nn.Module,
        q_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    q_val = q_def.apply({'params': q_params}, obs, types)
    if action_mask is not None:
       q_val = q_val * action_mask + (1 - action_mask) * -1e8

    q_val = q_val.reshape((num_agents, -1, num_agents, num_actions))
    actions = q_val.argmax(-1)
    actions = actions = actions.reshape(num_agents, -1, num_agents)

    return actions


@partial(jax.jit, static_argnums=(0, 1, 2))
def greedy_actions(
        num_agents: int,
        num_actions: int,
        actor_def: nn.Module,
        actor_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        epsilon: float = 0.0,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    log_probs = actor_def.apply({'params': actor_params}, obs, types, epsilon)
    if action_mask is not None:
        log_probs = log_probs * action_mask + (1 - action_mask) * -1e8
    probs = nn.softmax(log_probs.reshape((-1, num_agents, num_actions)))
                            
    actions = probs.argmax(-1)
    actions = actions.reshape(-1, num_agents)
    
    return actions



@partial(jax.jit, static_argnums=(0, 1, 2))
def greedy_q_actions(
        num_agents: int,
        num_actions: int,
        q_def: nn.Module,
        q_params: Params,
        obs: jnp.ndarray,
        types: jnp.ndarray,
        action_mask: jnp.ndarray = None) -> Tuple[PRNGKey, jnp.ndarray]:

    q_val = q_def.apply({'params': q_params}, obs, types)
    q_val = q_val.reshape((-1, num_agents * num_actions))
    if action_mask is not None:
        q_val = q_val * action_mask + (1 - action_mask) * -1e8
                            
    q_val = q_val.reshape((-1, num_agents, num_actions))
    actions = q_val.argmax(-1)
    actions = actions.reshape(-1, num_agents)
    
    return actions



@flax.struct.dataclass
class Model:
    step: int
    apply_fn: Callable[..., Any] = flax.struct.field(pytree_node=False)
    params: Params
    tx: Optional[optax.GradientTransformation] = flax.struct.field(
        pytree_node=False)
    opt_state: Optional[optax.OptState] = None

    @classmethod
    def create(cls,
               model_def: nn.Module,
               inputs: Sequence[jnp.ndarray],
               tx: Optional[optax.GradientTransformation] = None) -> 'Model':
        variables = model_def.init(*inputs)

        # print((variables))
        # input()

        params = variables.pop('params')

        if tx is not None:
            opt_state = tx.init(params)
        else:
            opt_state = None

        return cls(step=1,
                   apply_fn=model_def,
                   params=params,
                   tx=tx,
                   opt_state=opt_state)

    def __call__(self, *args, **kwargs):
        return self.apply_fn.apply({'params': self.params}, *args, **kwargs)

    def apply(self, *args, **kwargs):
        return self.apply_fn.apply(*args, **kwargs)

    def apply_gradient(self, loss_fn) -> Tuple[Any, 'Model']:
        grad_fn = jax.grad(loss_fn, has_aux=True)
        grads, info = grad_fn(self.params)

        updates, new_opt_state = self.tx.update(grads, self.opt_state,
                                                self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(step=self.step + 1,
                            params=new_params,
                            opt_state=new_opt_state), info
    
    def apply_gradient_grads(self, loss_fn) -> Tuple[Any, 'Model']:
        grad_fn = jax.grad(loss_fn, has_aux=True)
        grads, info = grad_fn(self.params)

        updates, new_opt_state = self.tx.update(grads, self.opt_state,
                                                self.params)
        new_params = optax.apply_updates(self.params, updates)

        return self.replace(step=self.step + 1,
                            params=new_params,
                            opt_state=new_opt_state), info, grads

    def apply_gradient_params(self, loss_fn, clip_grad=False) -> Tuple[Any, 'Model']:
        grad_fn = jax.grad(loss_fn, has_aux=True)
        grads, info = grad_fn(self.params)

        if clip_grad:
            grads = self.grad_clip(grads)

        updates, new_opt_state = self.tx.update(grads, self.opt_state,
                                                self.params)
        new_params = optax.apply_updates(self.params, updates)

        return new_params, info