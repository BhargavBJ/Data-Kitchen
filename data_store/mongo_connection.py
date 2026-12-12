import datetime
import os

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
CLEANED_DATA = os.getenv("CLEANED_DATA", "cleaned_data")
CLEANED_DATA_COLLECTION = os.getenv("CLEANED_DATA_COLLECTION", "datasets")
RAW_DATA = os.getenv("RAW_DATA", "raw_data")
RAW_DATA_COLLECTION = os.getenv("RAW_DATA_COLLECTION", "datasets")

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
    return value


def to_records(df):
    """DataFrame -> list of documents, with missing values stored as null."""
    values = df.astype(object).where(df.notna(), None)
    names = [str(column) for column in df.columns]
    return [
        {name: _to_bson(value) for name, value in zip(names, row)}
        for row in values.itertuples(index=False, name=None)
    ]


def insert_frame(collection, df):
    records = to_records(df)
    if records:
        collection.insert_many(records)
    return len(records)
