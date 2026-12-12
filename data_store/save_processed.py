from data_store.mongo_connection import get_clean_db, insert_frame

def save_processed(df, client=None, collection=None):
    return insert_frame(get_clean_db(client, collection), df)
