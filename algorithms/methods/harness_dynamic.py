"""No-vector, per-observation dynamic Harness for the official Agent."""

from algorithms.harness import DynamicHarness


def create_algorithm(config):
    return DynamicHarness(config)
