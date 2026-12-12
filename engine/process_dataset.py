from engine.get_dataset import get_dataset
from engine.execute_algorithms import DEFAULT_STEPS, execute_algorithms

def process_dataset(source, steps=DEFAULT_STEPS):
    return execute_algorithms(get_dataset(source), steps)
