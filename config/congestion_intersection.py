"""Intersection congestion game, 10 agents (random start-destination pairs). Paper Fig. 4, bottom."""
from config.congestion_3dest import get_config as get_base_config


def get_config():

    config = get_base_config()

    config.env.name = 'congestion_maintest0'
    config.main.exp_name = 'congestion_intersection'

    return config
