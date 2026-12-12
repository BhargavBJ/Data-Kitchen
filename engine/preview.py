import argparse

from engine.execute_algorithms import ALGORITHMS, DEFAULT_STEPS
from engine.process_dataset import process_dataset

def preview(source, steps=DEFAULT_STEPS):
    dataset = process_dataset(source, steps)
    print(f'Rows: {dataset.shape[0]}')
    print(f'Columns: {dataset.shape[1]}')
    return dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Clean a dataset")
    parser.add_argument("source", help="file path or kaggle:owner/dataset")
    parser.add_argument("--steps", nargs="+", choices=ALGORITHMS, default=DEFAULT_STEPS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(preview(args.source, args.steps))
