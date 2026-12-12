from data_store.ingest_raw import save_raw
from data_store.save_processed import save_processed
from engine.execute_algorithms import DEFAULT_STEPS, execute_algorithms
from engine.get_dataset import get_dataset
from engine.preview import parse_args

def save_dataset(source, steps=DEFAULT_STEPS):
    """Store the cleaned dataset in MongoDB, plus the raw one for local files.

    Kaggle originals are not kept: they can always be downloaded again.
    """
    raw = get_dataset(source)
    cleaned = execute_algorithms(raw, steps)
    raw_count = 0 if str(source).startswith("kaggle:") else save_raw(raw)
    clean_count = save_processed(cleaned)
    print(f'{raw_count} raw and {clean_count} cleaned documents saved')
    return raw_count, clean_count


if __name__ == "__main__":
    args = parse_args()
    save_dataset(args.source, args.steps)
