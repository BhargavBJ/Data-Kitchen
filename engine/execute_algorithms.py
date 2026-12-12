import pandas as pd

from algortihms import advanced, custom, impute_mean, impute_median, missing, outliers, remove_duplicates, structure, text, transform, types
from algortihms.clean_nulls import (
    drop_columns_all,
    drop_columns_any,
    drop_rows_all,
    drop_rows_any,
    drop_threshold,
)


def number(name, label, default):
    return {"name": name, "label": label, "type": "number", "default": default}


def choice(name, label, *choices):
    return {"name": name, "label": label, "type": "choice", "choices": list(choices), "default": choices[0]}


def words(name, label, default="", placeholder=""):
    return {"name": name, "label": label, "type": "text", "default": default, "placeholder": placeholder}


COLUMNS = words("columns", "Columns", placeholder="all (or: age, salary)")
REQUIRED_COLUMNS = words("columns", "Columns", placeholder="required, e.g. id")

# name -> (function, label, description). Settings are in PARAMS, headings in GROUPS.
# The order here is the order the UI runs them in.
ALGORITHMS = {}
PARAMS = {}
GROUPS = {}


def register(group, name, function, label, description, *params):
    ALGORITHMS[name] = (function, label, description)
    PARAMS[name] = list(params)
    GROUPS[name] = group


G = "Text and format"
register(G, "normalize_column_names", text.normalize_column_names, "Tidy column names", "'First Name' becomes first_name")
register(G, "fix_unicode", text.fix_unicode, "Fix odd characters", "Normalise unicode and remove invisible characters", COLUMNS)
register(G, "remove_html", text.remove_html, "Remove HTML", "Strip tags and decode entities", COLUMNS)
register(G, "trim_whitespace", text.trim_whitespace, "Trim spaces", "Remove leading, trailing and repeated spaces", COLUMNS)
register(G, "missing_tokens", text.missing_tokens, "Mark placeholders as missing", "N/A, null, ?, -, unknown, none, error and blanks",
         COLUMNS, words("extra", "Also treat as missing", placeholder="e.g. 999, TBD"))
register(G, "unify_categories", text.unify_categories, "Unify spellings", "'delhi ' and 'Delhi' become one value", COLUMNS)
register(G, "change_case", text.change_case, "Change letter case", "Lower, upper or title case", COLUMNS, choice("case", "Case", "lower", "upper", "title"))
register(G, "remove_punctuation", text.remove_punctuation, "Remove punctuation", "Keep only letters, digits and spaces", COLUMNS)
register(G, "invalid_emails", text.invalid_emails, "Blank invalid emails", "Uses columns with 'mail' in the name", COLUMNS)

G = "Data types"
register(G, "fix_numbers", types.fix_numbers, "Fix number columns", "'$1,200' or '45%' become numbers; bad values go missing",
         COLUMNS, number("ratio", "Convert if % numeric", 80))
register(G, "fix_booleans", types.fix_booleans, "Fix yes/no columns", "yes, no, true, false become booleans", COLUMNS)
register(G, "fix_dates", types.fix_dates, "Fix date columns", "Mixed date formats become real dates",
         COLUMNS, choice("day_first", "Day comes first", "no", "yes"), number("ratio", "Convert if % dates", 80))

G = "Columns and duplicates"
register(G, "drop_columns", structure.drop_columns, "Drop chosen columns", "Remove the columns you name", REQUIRED_COLUMNS)
register(G, "drop_columns_all", drop_columns_all.execute, "Drop empty columns", "Columns with no values at all")
register(G, "drop_rows_all", drop_rows_all.execute, "Drop empty rows", "Rows with no values at all")
register(G, "drop_constant_columns", structure.drop_constant_columns, "Drop constant columns", "Columns with a single value")
register(G, "drop_duplicate_columns", structure.drop_duplicate_columns, "Drop duplicate columns", "Columns identical to an earlier one")
register(G, "remove_duplicates", remove_duplicates.execute, "Remove duplicates", "Rows that exactly repeat an earlier row")
register(G, "remove_duplicates_by", structure.remove_duplicates_by, "Duplicates by key", "Rows repeating the same key columns",
         REQUIRED_COLUMNS, choice("keep", "Keep", "first", "last", "none"))

G = "Find, replace and reshape"
register(G, "replace_values", advanced.replace_values, "Find and replace", "Swap one value for another (empty = missing)", COLUMNS, words("find", "Find"), words("replace", "Replace with"))
register(G, "regex_replace", advanced.regex_replace, "Pattern replace", "Regular expression find and replace", COLUMNS, words("pattern", "Pattern", placeholder=r"e.g. \s*kg$"), words("replacement", "Replace with"))
register(G, "keep_digits", advanced.keep_digits, "Keep digits only", "Strip everything but numbers", REQUIRED_COLUMNS)
register(G, "standard_phone", advanced.standard_phone, "Standardise phone numbers", "Last N digits; shorter ones go missing", REQUIRED_COLUMNS, number("digits", "Digits", 10))
register(G, "remove_stopwords", advanced.remove_stopwords, "Remove stop words", "Drop 'the', 'and', 'of' from text", REQUIRED_COLUMNS)
register(G, "convert_type", advanced.convert_type, "Change column type", "Force text, number, date, yes/no or category", REQUIRED_COLUMNS, choice("to", "To", "text", "number", "date", "boolean", "category"))
register(G, "format_dates", advanced.format_dates, "Format dates", "Write dates one way", COLUMNS, words("pattern", "Format", "%Y-%m-%d"))
register(G, "rename_columns", advanced.rename_columns, "Rename columns", "old:new, other:better", words("changes", "Renames", placeholder="old:new, other:better"))
register(G, "keep_columns", advanced.keep_columns, "Keep only columns", "Drop all the others", REQUIRED_COLUMNS)
register(G, "split_column", advanced.split_column, "Split a column", "'New York, NY' into two", words("column", "Column"), words("separator", "Split on", ", "))
register(G, "merge_columns", advanced.merge_columns, "Merge columns", "Join several into one", REQUIRED_COLUMNS, words("separator", "Between", " "), words("name", "New column", "merged"))
register(G, "drop_id_columns", advanced.drop_id_columns, "Drop ID columns", "Every value different")

G = "Rows"
register(G, "filter_rows", advanced.filter_rows, "Filter rows", "Keep rows that match", words("column", "Column"),
         choice("operator", "Condition", "equals", "not equals", "contains", "does not contain", "greater than", "less than"), words("value", "Value"))
register(G, "sort_rows", advanced.sort_rows, "Sort rows", "Order by columns", REQUIRED_COLUMNS, choice("order", "Order", "ascending", "descending"))
register(G, "sample_rows", advanced.sample_rows, "Random sample", "Keep a random subset", number("rows", "Rows", 1000))
register(G, "fuzzy_duplicates", advanced.fuzzy_duplicates, "Near-duplicate rows", "Spelling-variant copies", REQUIRED_COLUMNS, number("similarity", "Similarity %", 90))

G = "Outliers"
register(G, "out_of_range", outliers.out_of_range, "Blank impossible values", "Numbers outside a range go missing",
         COLUMNS, words("minimum", "Minimum", "0"), words("maximum", "Maximum"))
register(G, "remove_outliers_iqr", outliers.remove_iqr, "Remove outliers (IQR)", "Drop rows far outside the middle half", COLUMNS, number("factor", "IQR factor", 1.5))
register(G, "cap_outliers_iqr", outliers.cap_iqr, "Cap outliers (IQR)", "Pull extreme values back to the limit", COLUMNS, number("factor", "IQR factor", 1.5))
register(G, "remove_outliers_zscore", outliers.remove_zscore, "Remove outliers (z-score)", "Drop rows many deviations from the mean", COLUMNS, number("limit", "z limit", 3))
register(G, "remove_mad", advanced.remove_mad, "Remove outliers (median)", "Modified z-score", COLUMNS, number("limit", "Limit", 3.5))
register(G, "local_outlier", advanced.local_outlier, "Local outlier factor", "Rows unlike their neighbours", COLUMNS, number("neighbors", "Neighbours", 20))
register(G, "winsorize", outliers.winsorize, "Winsorize", "Clip to percentiles", COLUMNS, number("lower", "Lower %", 1), number("upper", "Upper %", 99))
register(G, "isolation_forest", outliers.isolation_forest, "Isolation forest", "Machine-learned unusual rows", COLUMNS, number("percent", "% to remove", 5))

G = "Missing values"
register(G, "drop_threshold", drop_threshold.execute, "Drop by threshold", "Keep only rows or columns that are filled enough",
         number("threshold", "Minimum filled %", 50), choice("axis", "Apply to", "rows", "columns"))
register(G, "drop_rows_missing_in", structure.drop_rows_missing_in, "Require values", "Drop rows missing a named column", REQUIRED_COLUMNS)
register(G, "missing_flags", missing.missing_flags, "Flag missing values", "Add a was_missing column", COLUMNS)
register(G, "impute_mean", impute_mean.execute, "Impute mean", "Fill missing numbers with the column mean", COLUMNS)
register(G, "impute_median", impute_median.execute, "Impute median", "Fill missing numbers with the column median", COLUMNS)
register(G, "knn_impute", missing.knn_impute, "Impute from neighbours (KNN)", "Estimate numbers from similar rows", COLUMNS, number("neighbors", "Neighbours", 5))
register(G, "interpolate", missing.interpolate, "Interpolate", "Fill numbers between known neighbours", COLUMNS)
register(G, "impute_mode", missing.impute_mode, "Impute most common", "Fill any column with its most frequent value", COLUMNS)
register(G, "forward_fill", missing.forward_fill, "Forward fill", "Copy the previous value down", COLUMNS)
register(G, "backward_fill", missing.backward_fill, "Backward fill", "Copy the next value up", COLUMNS)
register(G, "fill_constant", missing.fill_constant, "Fill with a value", "Use your own replacement", COLUMNS, words("value", "Value", "0"))
register(G, "group_impute", advanced.group_impute, "Impute by group", "e.g. salary median per department", COLUMNS, words("group_by", "Group by"), choice("method", "Use", "median", "mean", "mode"))
register(G, "iterative_impute", advanced.iterative_impute, "Iterative impute (MICE)", "Estimate from all other numbers", COLUMNS)
register(G, "random_impute", advanced.random_impute, "Random sample impute", "Keeps the column's spread", COLUMNS)
register(G, "drop_rows_any", drop_rows_any.execute, "Drop incomplete rows", "Rows with any missing value")
register(G, "drop_columns_any", drop_columns_any.execute, "Drop incomplete columns", "Columns with any missing value")

G = "Transform (for modelling)"
register(G, "date_parts", types.date_parts, "Split dates", "Add year, month, day, weekday", COLUMNS)
register(G, "drop_correlated_columns", structure.drop_correlated_columns, "Drop correlated columns", "Remove near-copies among numbers", number("threshold", "Correlation above", 0.95))
register(G, "log_transform", transform.log_transform, "Log transform", "Reduce skew in non-negative numbers", COLUMNS)
register(G, "min_max", transform.min_max, "Scale 0 to 1", "Min-max scaling", COLUMNS)
register(G, "standardize", transform.standardize, "Standardize", "Mean 0, deviation 1", COLUMNS)
register(G, "robust_scale", transform.robust_scale, "Robust scale", "Scale using median and IQR", COLUMNS)
register(G, "round_numbers", types.round_numbers, "Round numbers", "Limit decimal places", COLUMNS, number("decimals", "Decimals", 2))
register(G, "power_transform", advanced.power_transform, "Power transform", "Yeo-Johnson, for skewed data", COLUMNS)
register(G, "quantile_transform", advanced.quantile_transform, "Quantile transform", "Map to a normal shape", COLUMNS)
register(G, "max_abs", advanced.max_abs, "Max-abs scale", "Divide by the largest size", COLUMNS)
register(G, "normalize_rows", advanced.normalize_rows, "Normalise rows", "Each row to length 1", COLUMNS)
register(G, "bin_numbers", advanced.bin_numbers, "Bin numbers", "Add ranges as a new column", COLUMNS, number("bins", "Bins", 5), choice("method", "Method", "equal width", "equal count"))
register(G, "cyclical_dates", advanced.cyclical_dates, "Cyclical dates", "Month and weekday as sine and cosine", COLUMNS)
register(G, "low_variance", advanced.low_variance, "Drop low variance", "Numbers that barely change", number("threshold", "Variance at most", 0.01))
register(G, "pca", advanced.pca, "PCA", "Compress numbers into components", COLUMNS, number("components", "Components", 2))
register(G, "group_rare", advanced.group_rare, "Group rare categories", "Uncommon values become Other", COLUMNS, number("percent", "Below %", 1))
register(G, "ordinal_encode", advanced.ordinal_encode, "Ordinal encode", "low, medium, high become 0, 1, 2", words("column", "Column"), words("order", "Order, low to high", placeholder="low, medium, high"))
register(G, "frequency_encode", advanced.frequency_encode, "Frequency encode", "Category becomes how common it is", COLUMNS)
register(G, "label_encode", transform.label_encode, "Label encode", "Categories become integers", COLUMNS)
register(G, "one_hot", transform.one_hot, "One-hot encode", "One 0/1 column per category", COLUMNS, number("max_values", "Max categories", 20))

G = "Ready for training"
register(G, "balance_classes", advanced.balance_classes, "Balance classes", "Undersample, oversample or SMOTE", words("target", "Target column"), choice("method", "Method", "undersample", "oversample", "smote"))
register(G, "split_data", advanced.split_data, "Train / validation / test", "Adds a split column", words("target", "Keep proportions of", placeholder="optional target column"), number("validation", "Validation %", 15), number("test", "Test %", 15))

DEFAULT_STEPS = ("drop_rows_all",)


def _cells_changed(before, after):
    if before.shape != after.shape or not before.index.equals(after.index):
        return 0
    total = 0
    for position in range(before.shape[1]):
        a, b = before.iloc[:, position], after.iloc[:, position]
        same = (a.astype(object) == b.astype(object)) | (a.isna() & b.isna())
        total += int((~same.fillna(False).astype(bool)).sum())
    return total


def run_steps(df, steps=DEFAULT_STEPS):
    """Run the steps in order. A step is a name, or a (name, params) pair.

    Returns the cleaned frame and a per-step report of what changed.
    """
    report = []
    for step in steps:
        name, params = (step, {}) if isinstance(step, str) else step
        if name == "custom":  # the user's own code; "title" is only its label
            function, label = custom.execute, params.get("title") or "My step"
            params = {"code": params.get("code", "")}
        elif name in ALGORITHMS:
            function, label = ALGORITHMS[name][:2]
        else:
            raise ValueError(f"Unknown step: {name}")
        before = df
        try:
            df = function(df, **params)
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError(f"{label} failed: {error}") from error
        report.append({
            "step": name,
            "label": label,
            "rows_removed": len(before) - len(df),
            "columns_removed": before.shape[1] - df.shape[1],
            "cells_changed": _cells_changed(before, df),
        })
    return df, report


def execute_algorithms(df, steps=DEFAULT_STEPS):
    return run_steps(df, steps)[0]
