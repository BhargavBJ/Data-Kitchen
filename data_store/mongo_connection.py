import datetime
import os

import bson
import certifi
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
CLEANED_DATA = os.getenv("CLEANED_DATA", "cleaned_data")
CLEANED_DATA_COLLECTION = os.getenv("CLEANED_DATA_COLLECTION", "datasets")
RAW_DATA = os.getenv("RAW_DATA", "raw_data")
RAW_DATA_COLLECTION = os.getenv("RAW_DATA_COLLECTION", "datasets")
MAX_DOCUMENT = 16 * 1024 * 1024  # MongoDB's limit for one document

_client = None


def open_client(uri):
    """A client for a local (mongodb://) or cloud (mongodb+srv://) server."""
    if not uri.startswith(("mongodb://", "mongodb+srv://")):
        raise ValueError("A MongoDB link starts with mongodb:// or mongodb+srv://")
    options = {"serverSelectionTimeoutMS": 5000}
    if uri.startswith("mongodb+srv://"):
        options["tlsCAFile"] = certifi.where()
    return MongoClient(uri, **options)


def get_client():
    global _client
    if _client is None:
        _client = open_client(MONGO_URI)
    return _client


def get_clean_db(client=None, collection=None):
    return (get_client() if client is None else client)[CLEANED_DATA][collection or CLEANED_DATA_COLLECTION]


def get_raw_db(client=None, collection=None):
    return (get_client() if client is None else client)[RAW_DATA][collection or RAW_DATA_COLLECTION]


def _to_bson(value):
    # MongoDB cannot store plain dates or times (Excel files can contain both).
    if isinstance(value, (datetime.date, datetime.time)) and not isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, int) and not -2**63 <= value < 2**63:
        return str(value)  # MongoDB stores whole numbers of up to 64 bits
    return value


def to_records(df):
    """DataFrame -> list of documents, with missing values stored as null."""
    values = df.astype(object).where(df.notna(), None)
    names = [str(column) for column in df.columns]
    if "_id" in names:
        # MongoDB keeps `_id` for its own key, which must be new on every save.
        spare = "original_id"
        while spare in names:
            spare += "_"
        names[names.index("_id")] = spare
    return [
        {name: _to_bson(value) for name, value in zip(names, row)}
        for row in values.itertuples(index=False, name=None)
    ]


def has_oversized_row(df):
    """True if a row is too big to be one MongoDB document."""
    size = 0
    for position in range(df.shape[1]):
        size = size + df.iloc[:, position].map(lambda v: len(v) if isinstance(v, str) else 0)
    if not df.shape[1]:
        return False
    # A character is at most four bytes, so only long rows need measuring exactly.
    suspects = df[(size > MAX_DOCUMENT // 4).to_numpy()]
    return any(len(bson.encode(record)) > MAX_DOCUMENT for record in to_records(suspects))


def insert_frame(collection, df):
    records = to_records(df)
    if records:
        collection.insert_many(records)
    return len(records)
