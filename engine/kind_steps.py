"""Which table steps make sense for data that is not really a table.

Video is loaded as one row of details per file, so only some table steps
apply. Each entry is step -> settings to start with. CSV and Excel get every table step;
images, text and audio have their own steps.
"""


def _plain(names):
    return {name: {} for name in names.split()}


FILE_DETAILS = {
    **_plain("filter_rows filter_many sample_rows drop_columns keep_columns rename_columns "
             "drop_columns_all drop_constant_columns split_data kfold"),
    "drop_rows_missing_in": {"columns": "duration_seconds"},  # drops files that could not be read
    "sort_rows": {"columns": "duration_seconds"},
    "out_of_range": {"columns": "duration_seconds"},
    "remove_iqr": {"columns": "duration_seconds"},
    "flag_outliers": {"columns": "duration_seconds"},
}

KIND_STEPS = {"video": FILE_DETAILS}
