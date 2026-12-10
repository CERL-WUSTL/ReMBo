import numpy as np
import jax
import jax.numpy as jnp
import flax

from functools import partial
from typing import Any, Callable, Dict, Optional, Sequence, Tuple


PRNGKey = Any
Params = flax.core.FrozenDict[str, Any]
Shape = Sequence[int]
Dtype = Any 
InfoDict = Dict[str, float]


def make_onehot(index: int, max_size: int):
    return jnp.zeros(shape=(max_size,), dtype=jnp.int32).at[index].set(1)

@partial(jax.jit, static_argnums=(1,))
def index_agent(index: int, num_agents: int):
    return jnp.zeros(shape=(num_agents,), dtype=jnp.int32).at[index].set(1).reshape(1, -1)


def process_actions(index: jnp.array, max_size: int):
    return jax.vmap(make_onehot, (0, None), 0)(index, max_size)

def process_types(index: jnp.array, max_size: int):
    return jax.vmap(make_onehot, (0, None), 0)(index, max_size)

def get_actions_1hot_flat(actions, num_actions):
    actions = jnp.array(actions)
    actions_1hot = process_actions(actions, num_actions)
    return actions_1hot.flatten()

@partial(jax.jit, static_argnums=(1,))
def get_actions_1hot_batch(batch_actions, num_actions):
    batch_actions = jnp.array(batch_actions)
    actions_1hot = jax.vmap(get_actions_1hot_flat, (0, None), 0)(batch_actions, num_actions)
    return actions_1hot

@partial(jax.jit, static_argnums=(1,))
def get_types_1hot_batch(batch_types, num_types):
    batch_types = jnp.array(batch_types)
    types_1hot = jax.vmap(get_types_1hot_flat, (0, None), 0)(batch_types, num_types)
    return types_1hot

@partial(jax.jit, static_argnums=(1,))
def get_types_nonflat_1hot_batch(batch_types, num_types):
    batch_types = jnp.array(batch_types)
    types_1hot = jax.vmap(get_types_1hot, (0, None), 0)(batch_types, num_types)
    return types_1hot


@partial(jax.jit, static_argnums=(1,))
def get_single_types_1hot_batch(batch_types, num_types):
    batch_types = jnp.array(batch_types)
    types_1hot = jax.vmap(get_types_1hot, (0, None), 0)(batch_types, num_types)
    return types_1hot


@partial(jax.jit, static_argnums=(1,))
def get_types_1hot_flat(types, num_types):
    types = jnp.array(types)
    types_1hot = process_types(types, num_types)
    return types_1hot.flatten()


@partial(jax.jit, static_argnums=(1,))
def get_types_1hot(types, num_types):
    types = jnp.array(types)
    types_1hot = process_types(types, num_types)
    return types_1hot


# @partial(jax.jit, static_argnums=(1,))
def get_actions_1hot(actions, num_actions):
    actions = jnp.array(actions)
    actions_1hot = process_actions(actions, num_actions)
    return actions_1hot

@partial(jax.jit, static_argnums=(1,))
def get_actions_nonflat_1hot_batch(batch_actions, num_actions):
    batch_actions = jnp.array(batch_actions)
    actions_1hot = jax.vmap(get_actions_1hot, (0, None), 0)(batch_actions, num_actions)
    return actions_1hot

@partial(jax.jit, static_argnums=(1,))
def get_cong_obs_1hot_flat(obs, num_vertices):
    obs = jnp.array(obs)
    obs_1hot = process_types(obs, num_vertices)
    return obs_1hot.flatten()


@partial(jax.jit, static_argnums=(1,))
def get_cong_obs_1hot_batch(batch_obs, num_vertices):
    batch_obs = jnp.array(batch_obs)
    obs_1hot = jax.vmap(get_cong_obs_1hot_flat, (0, None), 0)(batch_obs, num_vertices)
    return obs_1hot