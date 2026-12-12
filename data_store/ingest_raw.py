from data_store.mongo_connection import get_raw_db, insert_frame

def save_raw(df, client=None, collection=None):
    return insert_frame(get_raw_db(client, collection), df)
