"""The table cleaning steps: what each is called, what it asks for, and how they run."""
from collections import namedtuple

from algortihms import (anonymise, cells, custom, derived, detect, encode, encoders, engineer, excel, featsel, features, geo, impute, labels, layout, linkage, missing, outliers, remove_duplicates, rows, scaling, series, standardise, validate,
                        structure, text, training, transform, types)
from algortihms.clean_nulls import (
    drop_columns_all,
    drop_columns_any,
    drop_rows_all,
    drop_rows_any,
    drop_threshold,
)
from algortihms.common import PROTECTED, Learned, as_list, pick, training_rows


# A set of steps the engine can run: tables here, text in engine/text_steps.py.
Family = namedtuple("Family", "algorithms params splits uses_split")


def number(name, label, default):
    return {"name": name, "label": label, "type": "number", "default": default}


def choice(name, label, *choices):
    return {"name": name, "label": label, "type": "choice", "choices": list(choices), "default": choices[0]}


def words(name, label, default="", placeholder="", needed=False):
    return {"name": name, "label": label, "type": "text", "default": default, "placeholder": placeholder, "needed": needed}


def column(name="column", label="Column", placeholder="column name", needed=True):
    return {"name": name, "label": label, "type": "column", "default": "", "placeholder": placeholder, "needed": needed}


def lines(name, label, placeholder=""):
    return {"name": name, "label": label, "type": "lines", "default": "", "placeholder": placeholder, "needed": True}


OTHER_TABLE = {"name": "table", "label": "Other file", "type": "table", "default": "", "needed": True}
COLUMNS = words("columns", "Columns", placeholder="all (or: age, salary)")
REQUIRED_COLUMNS = words("columns", "Columns", placeholder="required, e.g. id")
TARGET = column("target", "Target column", "what you want to predict")
GROUP_BY = column("group_by", "Group by")
OPTIONAL_GROUP = column("group_by", "Within each", "optional", needed=False)
ORDER_BY = column("order_by", "In order of", "optional date column", needed=False)
ACTION = choice("action", "Then", "remove", "flag")

# name -> (function, label, description). Settings are in PARAMS, headings in GROUPS.
# The order here is the order the UI runs them in.
ALGORITHMS = {}
PARAMS = {}
GROUPS = {}


def register(group, name, function, label, description, *params):
    ALGORITHMS[name] = (function, label, description)
    PARAMS[name] = list(params)
    GROUPS[name] = group


def rows_only(function):
    """Run a row-removing step without looking at the columns the app added."""
    def step(df, **settings):
        kept = function(df.drop(columns=[c for c in PROTECTED if c in df.columns]), **settings)
        return df.loc[kept.index]

    return step


def _by_threshold():
    """Which columns are filled enough is learned; rows are judged one at a time."""
    by_rows = rows_only(drop_threshold.execute)

    def fit(train, threshold=0.5, axis="rows"):
        if axis == "rows":
            return {"axis": axis, "threshold": threshold}
        base = train.drop(columns=[c for c in PROTECTED if c in train.columns])
        kept = drop_threshold.execute(base, threshold, axis)
        return {"axis": axis, "drop": [str(c) for c in base.columns if c not in kept.columns]}

    def apply(df, state):
        if state["axis"] == "rows":
            return by_rows(df, threshold=state["threshold"])
        return df.drop(columns=[c for c in df.columns if str(c) in state["drop"]])

    return Learned(fit, apply)


G = "Spreadsheet layout"
register(G, "promote_header", excel.promote_header, "Find the header row", "When titles sit above the real column names", number("row", "Row (0 = find it)", 0))
register(G, "join_header_rows", excel.join_header_rows, "Join header rows", "A header spread over several rows becomes one", number("rows", "Header rows", 2))
register(G, "drop_edges", rows.drop_edges, "Drop first or last rows", "Titles and footnotes", number("first", "From the top", 0), number("last", "From the bottom", 0))
register(G, "drop_total_rows", excel.drop_total_rows, "Drop totals and notes", "Total, subtotal, note and source rows")
register(G, "fill_merged", excel.fill_merged, "Fill merged cells", "Copy the value down into the blanks", COLUMNS)
register(G, "excel_errors", excel.excel_errors, "Clear error codes", "#DIV/0!, #REF!, #VALUE! become missing", COLUMNS)

G = "Text and format"
register(G, "normalize_column_names", text.normalize_column_names, "Tidy column names", "'First Name' becomes first_name")
register(G, "fix_unicode", text.fix_unicode, "Fix odd characters", "Normalise unicode and remove invisible characters", COLUMNS)
register(G, "remove_html", text.remove_html, "Remove HTML", "Strip tags and decode entities", COLUMNS)
register(G, "remove_noise", text.remove_noise, "Remove links and emojis", "URLs, @mentions, #hashtags, emojis", COLUMNS, choice("what", "Remove", "all", "urls", "emojis", "mentions", "hashtags"))
register(G, "remove_accents", text.remove_accents, "Remove accents", "'café' becomes 'cafe'", COLUMNS)
register(G, "trim_whitespace", text.trim_whitespace, "Trim spaces", "Remove leading, trailing and repeated spaces", COLUMNS)
register(G, "missing_tokens", text.missing_tokens, "Mark placeholders as missing", "N/A, null, ?, -, unknown, none, error and blanks",
         COLUMNS, words("extra", "Also treat as missing", placeholder="e.g. 999, TBD"))
register(G, "unify_categories", text.unify_categories, "Unify spellings", "'delhi ' and 'Delhi' become one value", COLUMNS)
register(G, "group_similar", text.group_similar, "Group similar spellings", "Near-identical values become the commonest one", COLUMNS, number("similarity", "Similarity %", 85))
register(G, "merge_similar_values", linkage.merge_similar_values, f"Merge spellings ({len(linkage.KEY_METHODS)} ways)", "Fingerprint, phonetic codes, nearest neighbour…", COLUMNS,
         choice("method", "Method", *linkage.KEY_METHODS), number("similarity", "Similarity % (nearest-…)", 85))
register(G, "change_case", text.change_case, "Change letter case", "Lower, upper or title case", COLUMNS, choice("case", "Case", "lower", "upper", "title"))
register(G, "remove_punctuation", text.remove_punctuation, "Remove punctuation", "Keep only letters, digits and spaces", COLUMNS)
register(G, "remove_stopwords", text.remove_stopwords, "Remove stop words", "Drop 'the', 'and', 'of' from text", REQUIRED_COLUMNS)
register(G, "spell_correct", text.spell_correct, "Correct spelling", "English words; check the result", REQUIRED_COLUMNS)

register("Text and format", "standardise_values", standardise.standardise_values, f"Standardise a kind of value ({len(standardise.KIND_NAMES)} kinds)",
         "Emails, URLs, IBAN, ISBN, postcodes, names, amounts in words…", REQUIRED_COLUMNS, choice("kind", "Kind", *standardise.KIND_NAMES),
         choice("invalid", "Values that do not fit", "blank", "keep"), choice("day_first", "Dates are day first", "no", "yes"))

register("Text and format", "transform_text", cells.transform_text, f"Change text ({len(cells.OPERATION_NAMES)} operations)", "Case styles, stems, sound codes, shapes, brackets, numbers inside text…", COLUMNS,
         choice("operation", "Operation", *cells.OPERATION_NAMES), number("count", "How many (words, repeats)", 1), words("text", "Text (prefix, suffix)"),
         words("left", "Left delimiter", "("), words("right", "Right delimiter", ")"))
register("Text and format", "detect_language", cells.detect_language, "Detect the language", "Adds a column with the language code", REQUIRED_COLUMNS, number("minimum", "Only when at least this sure (0 to 1)", 0.8))

G = "Rules and checks"
register(G, "check_rule", validate.check_rule, f"Check a rule ({len(validate.RULES)} rules)", "Find values that break a rule, then flag, blank or remove them", COLUMNS,
         choice("rule", "Rule: a value…", *validate.RULES), words("value", "Rule detail (range, pattern, list, number, column)", placeholder="e.g. 0, 100  or  [A-Z]{3}\\d+  or  red, blue"),
         choice("action", "Then", "flag", "blank", "remove", "count only"))
register(G, "data_check", validate.data_check, f"Look for problems ({len(validate.CHECKS)} checks)", "Reports what it finds in the report; the data stays as it is",
         choice("check", "Check", *validate.CHECKS), column("target", "Target column (class balance)", needed=False), number("limit", "Share or correlation that counts as too much", 0.9))

G = "Privacy"
register(G, "anonymise_values", anonymise.anonymise_values, f"Hide values ({len(anonymise.METHOD_NAMES)} methods)", "Masks, hashes, pseudonyms, bands, noise, date shifts, shuffles…", COLUMNS,
         choice("method", "Method", *anonymise.METHOD_NAMES), number("strength", "Strength (0 = standard for the method)", 0), words("salt", "Secret (for hashes, tokens, noise)"),
         column("group_by", "Group column (swap values in group)", needed=False))
register(G, "k_anonymity", anonymise.k_anonymity, "Make rows hard to single out (k-anonymity)", "Rows whose identifying columns are shared by fewer than k rows are removed, blanked or marked Other", COLUMNS,
         number("k", "k (smallest group)", 5), choice("action", "Then", "blank values", "remove rows", "replace with Other", "report only"),
         column("sensitive", "Sensitive column (l-diversity)", needed=False), number("different", "Different sensitive values needed", 2))

G = "Find, extract and check"
register(G, "replace_values", text.replace_values, "Find and replace", "Swap one value for another (empty = missing)", COLUMNS, words("find", "Find", needed=True), words("replace", "Replace with"))
register(G, "map_values", text.map_values, "Replace many values", "A list of old => new", column(), lines("mapping", "old => new, one per line", "Bengaluru => Bangalore"))
register(G, "regex_replace", text.regex_replace, "Pattern replace", "Regular expression find and replace", COLUMNS, words("pattern", "Pattern", placeholder=r"e.g. \s*kg$", needed=True), words("replacement", "Replace with"))
register(G, "extract_pattern", text.extract_pattern, "Extract into a column", "Copy what matches a pattern", column(), words("pattern", "Pattern", placeholder=r"e.g. \d{4}", needed=True), words("name", "New column", "extracted"))
register(G, "keep_digits", text.keep_digits, "Keep digits only", "Strip everything but numbers", REQUIRED_COLUMNS)
register(G, "standard_phone", text.standard_phone, "Standardise phone numbers", "Last N digits; shorter ones go missing", REQUIRED_COLUMNS, number("digits", "Digits", 10))
register(G, "phone_by_country", text.phone_by_country, "Check phone numbers", "By country rules; written as +code", REQUIRED_COLUMNS, words("country", "Country code", "IN"))
register(G, "validate_format", text.validate_format, "Check URLs, IPs, postcodes", "Badly formed values go missing", REQUIRED_COLUMNS, choice("kind", "Check", "url", "ip address", "postcode"), words("country", "Country (postcodes)", "US"))
register(G, "invalid_emails", text.invalid_emails, "Blank invalid emails", "Uses columns with 'mail' in the name", COLUMNS)
register(G, "pad_text", text.pad_text, "Zero-pad codes", "'42' becomes '000042'", REQUIRED_COLUMNS, number("width", "Length", 6), words("character", "Pad with", "0"))
register(G, "cut_text", text.cut_text, "Cut long text", "Keep the first N characters", COLUMNS, number("length", "Characters", 100))
register(G, "split_names", text.split_names, "Split full names", "First, middle and last name", column())
register(G, "country_codes", text.country_codes, "Standardise countries", "Names and spellings to ISO codes", REQUIRED_COLUMNS, choice("to", "To", "alpha-2", "alpha-3", "name"))

G = "Data types and dates"
register(G, "percentages", text.percentages, "Percentages to fractions", "'45%' becomes 0.45", COLUMNS)
register(G, "convert_units", text.convert_units, "Numbers with units", "'5 lb' and '2 kg' into one unit", REQUIRED_COLUMNS, words("to", "To unit", "kg"), words("assume", "Unit of bare numbers", placeholder="same as above"))
register(G, "fix_numbers", types.fix_numbers, "Fix number columns", "'$1,200' or '45%' become numbers; bad values go missing",
         COLUMNS, number("ratio", "Convert if % numeric", 80))
register(G, "fix_booleans", types.fix_booleans, "Fix yes/no columns", "yes, no, true, false become booleans", COLUMNS)
register(G, "fix_dates", types.fix_dates, "Fix date columns", "Mixed date formats become real dates",
         COLUMNS, choice("day_first", "Day comes first", "no", "yes"), number("ratio", "Convert if % dates", 80))
register(G, "excel_dates", types.excel_dates, "Excel serial dates", "44562 becomes 2022-01-01", REQUIRED_COLUMNS)
register(G, "unix_dates", types.unix_dates, "Unix timestamps", "Seconds since 1970 become dates", REQUIRED_COLUMNS, choice("unit", "Unit", "seconds", "milliseconds"))
register(G, "time_zone", types.time_zone, "Convert time zone", "Shift date-times between zones", COLUMNS, words("from_zone", "From", "UTC"), words("to_zone", "To", "Asia/Kolkata"))
register(G, "durations", types.durations, "Durations to numbers", "'2h 30m' becomes 150", REQUIRED_COLUMNS, choice("unit", "Unit", "minutes", "seconds", "hours", "days"))
register(G, "date_difference", types.date_difference, "Time between dates", "End minus start, as a new column", column("start", "Start"), column("end", "End"),
         choice("unit", "Unit", "days", "hours", "minutes", "years"), words("name", "New column", "difference"))
register(G, "age_from_date", types.age_from_date, "Age from birth date", "Whole years, as a new column", column(), words("as_of", "As of", placeholder="today"))
register(G, "convert_type", types.convert_type, "Change column type", "Force text, number, date, yes/no or category", REQUIRED_COLUMNS, choice("to", "To", "text", "number", "date", "boolean", "category"))

G = "Columns"
register(G, "drop_columns", structure.drop_columns, "Drop chosen columns", "Remove the columns you name", REQUIRED_COLUMNS)
register(G, "keep_columns", structure.keep_columns, "Keep only columns", "Drop all the others", REQUIRED_COLUMNS)
register(G, "drop_pattern", structure.drop_pattern, "Drop by name pattern", "e.g. every 'Unnamed' column", words("pattern", "Pattern", placeholder="^unnamed", needed=True))
register(G, "reorder_columns", structure.reorder_columns, "Reorder columns", "The ones you name come first", REQUIRED_COLUMNS)
register(G, "rename_columns", structure.rename_columns, "Rename columns", "old:new, other:better", words("changes", "Renames", placeholder="old:new, other:better", needed=True))
register(G, "split_column", structure.split_column, "Split a column", "'New York, NY' into two", column(), words("separator", "Split on", ", "))
register(G, "merge_columns", structure.merge_columns, "Merge columns", "Join several into one", REQUIRED_COLUMNS, words("separator", "Between", " "), words("name", "New column", "merged"))
register(G, "drop_columns_all", missing.dropped_columns(drop_columns_all.execute), "Drop empty columns", "Columns with no values at all")
register(G, "drop_constant_columns", structure.drop_constant_columns, "Drop constant columns", "Columns with a single value")
register(G, "drop_duplicate_columns", structure.drop_duplicate_columns, "Drop duplicate columns", "Columns that repeat another exactly")
register(G, "drop_id_columns", structure.drop_id_columns, "Drop ID columns", "Every value different")

G = "Rows and rules"
register(G, "drop_rows_all", rows_only(drop_rows_all.execute), "Drop empty rows", "Rows with no values at all")
register(G, "remove_duplicates", rows_only(remove_duplicates.execute), "Remove duplicates", "Identical rows")
register(G, "remove_duplicates_by", rows.remove_duplicates_by, "Duplicates by key", "Same values in chosen columns",
         REQUIRED_COLUMNS, choice("keep", "Keep", "first", "last", "none"))
register(G, "fuzzy_duplicates", rows.fuzzy_duplicates, "Near-duplicate rows", "Spelling-variant copies", REQUIRED_COLUMNS, number("similarity", "Similarity %", 90))
register(G, "fuzzy_dedupe", linkage.fuzzy_dedupe, f"Find look-alike rows ({len(linkage.METRICS)} measures)", "Pick the measure, the blocking, the grouping and which row to keep", REQUIRED_COLUMNS,
         choice("metric", "Measure", *linkage.METRICS), number("similarity", "Similarity %", 90), choice("blocking", "Compare only", *linkage.BLOCKINGS),
         number("window", "Window (sorted-neighbourhood)", 5), choice("clustering", "Group by", *linkage.CLUSTERINGS),
         choice("keep", "Keep", *linkage.KEEPS), column("date_column", "Date column (newest, oldest)", "optional", needed=False))
register(G, "probabilistic_dedupe", linkage.probabilistic_dedupe, "Statistical matching (Fellegi-Sunter)", "Learns how much each column's agreement says", REQUIRED_COLUMNS,
         number("agree", "Counts as agreeing at %", 88), column("blocking_column", "Only compare rows sharing", "optional", needed=False),
         number("probability", "Merge above probability %", 90), choice("keep", "Keep", *linkage.KEEPS), column("date_column", "Date column (newest, oldest)", "optional", needed=False))
register(G, "near_duplicate_numbers", linkage.near_duplicate_numbers, "Near-duplicate numbers", "Rows equal up to small differences", COLUMNS,
         choice("method", "Method", *linkage.NUMERIC_METHODS), number("tolerance", "Tolerance (in standard deviations)", 0.01), choice("keep", "Keep", "first", "last", "most-complete"))
register(G, "subset_rows", linkage.subset_rows, "Rows contained in other rows", "A row that is a part of a fuller row", COLUMNS)
register(G, "filter_rows", rows.filter_rows, "Filter rows", "Keep rows that match", column(), choice("operator", "Condition", *rows.OPERATORS), words("value", "Value"))
register(G, "filter_many", rows.filter_many, "Filter with several rules", "AND / OR conditions", lines("conditions", "One per line", "age >= 18\ncity contains pur"), choice("match", "Keep rows matching", "all", "any"))
register(G, "cross_rule", rows.cross_rule, "Rule across columns", "e.g. end after start, parts add to total", words("left", "Column(s)", placeholder="start  (or: a, b)", needed=True),
         choice("operator", "Must be", "<=", "<", "=", ">=", ">", "add up to"), words("right", "Column or value", placeholder="end", needed=True), choice("action", "Broken rows", "flag", "remove"))
register(G, "sort_rows", rows.sort_rows, "Sort rows", "Order by columns", REQUIRED_COLUMNS, choice("order", "Order", "ascending", "descending"))
register(G, "top_n", rows.top_n, "Keep the top rows", "Largest or smallest, per group", column("order_by", "By"), OPTIONAL_GROUP, number("count", "How many", 3), choice("order", "Keep", "largest", "smallest"))
register(G, "sample_rows", rows.sample_rows, "Random sample", "Keep a random subset", number("rows", "Rows", 1000))
register(G, "stratified_sample", rows.stratified_sample, "Sample keeping classes", "Same mix of classes, fewer rows", column("column", "Class column"), number("percent", "Keep %", 50))

G = "Table shape and other files"
register(G, "unpivot", structure.unpivot, "Wide to long", "Turn columns into rows", REQUIRED_COLUMNS, words("name", "Name column", "variable"), words("value", "Value column", "value"))
register(G, "pivot", structure.pivot, "Long to wide", "Turn row values into columns", words("index", "Rows by", placeholder="column(s)", needed=True), column("column", "New columns from"), column("value", "Values from"),
         choice("how", "If repeated", "first", "sum", "mean", "count", "min", "max"))
register(G, "summarise", structure.summarise, "Group and summarise", "One row per group", words("group_by", "Group by", placeholder="column(s)", needed=True), COLUMNS,
         choice("how", "Using", "sum", "mean", "median", "count", "min", "max", "nunique", "first", "last"))
register(G, "explode_column", structure.explode_column, "Split lists into rows", "'a; b' becomes two rows", column(), words("separator", "Split on", ";"))
register(G, "resample", features.resample, "Resample time series", "One row per hour, day, week or month", column("date_column", "Date column"),
         choice("frequency", "Every", "day", "hour", "week", "month", "year"), choice("how", "Using", "sum", "mean", "median", "min", "max", "count"), OPTIONAL_GROUP)
register(G, "lookup", structure.lookup, "Look up from another file", "Bring columns across by a key", OTHER_TABLE, column("key", "Key here"), column("other_key", "Key there", "same name", needed=False), words("columns", "Columns to bring", placeholder="all"))
register(G, "check_exists", structure.check_exists, "Check IDs exist", "Is each key in another file?", OTHER_TABLE, column("key", "Key here"), column("other_key", "Key there", "same name", needed=False), choice("action", "Missing ones", "flag", "remove"))

register(G, "aggregate_rows", layout.aggregate_rows, f"Summarise by group ({len(layout.AGGREGATE_NAMES)} summaries)", "Sums, spreads, shares, joined text… one row per group or on every row",
         words("group_by", "Group by", placeholder="column(s)", needed=True), COLUMNS, choice("how", "Summary", *layout.AGGREGATE_NAMES), choice("result", "Show as", "one row per group", "repeat on every row"))
register(G, "add_numbers", layout.add_numbers, f"Number or rank rows ({len(layout.NUMBERING)} ways)", "Row numbers, ranks, quartiles, ids, first and last in group…",
         choice("method", "Way", *layout.NUMBERING), words("name", "New column", placeholder="named after the way"), column("column", "Column (to rank or count)", needed=False), OPTIONAL_GROUP, number("count", "n (every n-th row)", 2))
register(G, "select_columns", layout.select_columns, f"Keep or drop columns that… ({len(layout.CRITERIA_NAMES)} descriptions)", "Mostly empty, constant, a type, a name pattern, copies…",
         choice("action", "Action", "drop", "keep"), choice("criterion", "Columns that are", *layout.CRITERIA_NAMES), number("number", "Number (percent, count or size)", 50), words("pattern", "Pattern (for name or values)"))
register(G, "rename_style", layout.rename_style, f"Rename columns ({len(layout.STYLES)} styles)", "Naming conventions, prefixes, suffixes, shortening…", COLUMNS, choice("style", "Style", *layout.STYLES),
         words("text", "Text (prefix, suffix, find)"), words("replacement", "Replace with"), number("count", "Characters (for shortening)", 20))
register(G, "split_text", layout.split_text, f"Split text into columns ({len(layout.SPLITS)} ways)", "Separators, patterns, positions, emails, web addresses, JSON, paths…", column(),
         choice("method", "Way", *layout.SPLITS), words("text", "Separator, pattern or positions", placeholder="e.g. ,  or  (\\d+)-(\\w+)  or  3, 6"), number("count", "How many characters", 1), choice("keep", "Original column", "keep the original", "replace it"))
register(G, "combine_tables", layout.combine_tables, f"Join or compare with another file ({len(layout.COMBINES)} ways)", "Left, inner, outer joins, anti-join, stack, intersect, nearest match…", OTHER_TABLE,
         choice("method", "Way", *layout.COMBINES), column("key", "Key here", needed=False), column("other_key", "Key there", "same name", needed=False), words("columns", "Columns to bring", placeholder="all"))
register(G, "reshape_table", layout.reshape_table, f"Reshape the table ({len(layout.RESHAPES)} ways)", "Totals, transpose, stack, wide to long, count and share tables…", choice("method", "Way", *layout.RESHAPES), COLUMNS,
         column("rows_by", "Rows (count/sum tables)", needed=False), column("columns_by", "Columns (count/sum tables)", needed=False), column("values", "Values (sum table)", needed=False), words("name", "Name of stacked column", "stacked"))

G = "Places and labels"
register(G, "check_coordinates", geo.check_coordinates, f"Check coordinates ({len(geo.PROBLEMS)} problems)", "Out of range, 0/0, swapped, too coarse, outside a box, far from the rest…",
         column("lat", "Latitude column"), column("lon", "Longitude column"), choice("problem", "Problem", *geo.PROBLEMS),
         choice("action", "Then", "flag", "blank", "swap latitude and longitude", "remove", "count only"), number("number", "Decimals or repeats", 2), words("box", "Box: south, north, west, east", placeholder="e.g. 8, 37, 68, 97"))
register(G, "geo_features", geo.geo_features, f"Add place columns ({len(geo.METHODS)} ways)", "Geohash, plus code, UTM, distances, bearings, nearest rows, clusters…",
         column("lat", "Latitude column"), column("lon", "Longitude column"), choice("method", "Way", *geo.METHODS), column("lat2", "Second latitude column", needed=False), column("lon2", "Second longitude column", needed=False),
         number("point_lat", "Point latitude", 0), number("point_lon", "Point longitude", 0), number("size", "Size (precision, km, decimals)", 5), column("time_column", "Time column (speed)", needed=False),
         words("box", "Box: south, north, west, east"))
register(G, "label_quality", labels.label_quality, f"Find wrong labels ({len(labels.METHODS)} ways)", "Rows whose target value probably is a mistake; flag, remove or relabel",
         TARGET, choice("method", "Way", *labels.METHODS), choice("action", "Then", "flag", "remove", "relabel", "blank the label"), number("strength", "Strictness (0 = standard)", 0))

G = "Outliers"
register(G, "out_of_range", outliers.out_of_range, "Blank impossible values", "Numbers outside a range become missing (e.g. negative age)",
         COLUMNS, words("minimum", "Minimum", "0"), words("maximum", "Maximum"))
register(G, "remove_iqr", outliers.remove_iqr, "Remove outliers (IQR)", "Rows far outside the middle half", COLUMNS, number("factor", "IQR factor", 1.5))
register(G, "cap_iqr", outliers.cap_iqr, "Cap outliers (IQR)", "Pull extreme values to the limit", COLUMNS, number("factor", "IQR factor", 1.5))
register(G, "remove_zscore", outliers.remove_zscore, "Remove outliers (z-score)", "Rows far from the mean", COLUMNS, number("limit", "Z limit", 3))
register(G, "remove_mad", outliers.remove_mad, "Remove outliers (median)", "Modified z-score", COLUMNS, number("limit", "Limit", 3.5))
register(G, "winsorize", outliers.winsorize, "Winsorize", "Clip to percentiles", COLUMNS, number("lower", "Lower percentile", 1), number("upper", "Upper percentile", 99))
register(G, "trim_percentile", outliers.trim_percentile, "Trim by percentile", "Remove the far tails", COLUMNS, number("lower", "Lower percentile", 1), number("upper", "Upper percentile", 99))
register(G, "grubbs", outliers.grubbs, "Grubbs test", "Statistical test for extreme values", COLUMNS, number("significance", "Significance", 0.05))
register(G, "group_outliers", outliers.group_outliers, "Outliers within groups", "Judge each group on its own", COLUMNS, GROUP_BY,
         choice("method", "Method", "iqr", "zscore", "mad"), number("factor", "Factor", 1.5), choice("action", "Then", "remove", "cap", "flag"))
register(G, "hampel", outliers.hampel, "Hampel filter", "Time series: smooth away spikes", COLUMNS, number("window", "Window", 7), number("limit", "Limit", 3))
register(G, "flag_outliers", outliers.flag_outliers, "Flag outliers", "Mark them instead of removing", COLUMNS, choice("method", "Method", "iqr", "zscore", "mad"), number("factor", "Factor", 1.5))
register(G, "isolation_forest", outliers.isolation_forest, "Isolation forest", "Model-based detection across all numbers", COLUMNS, number("percent", "Expected outliers %", 5), ACTION)
register(G, "local_outlier", outliers.local_outlier, "Local outlier factor", "Rows unlike their neighbours", COLUMNS, number("neighbors", "Neighbours", 20), ACTION)
register(G, "mahalanobis", outliers.mahalanobis, "Elliptic envelope", "Mahalanobis distance from the centre", COLUMNS, number("confidence", "Confidence %", 99), ACTION)
register(G, "dbscan", outliers.dbscan, "DBSCAN", "Rows away from every dense cluster", COLUMNS, number("distance", "Distance", 1.5), number("samples", "Cluster size", 5), ACTION)
register(G, "one_class_svm", outliers.one_class_svm, "One-class SVM", "A boundary around normal rows", COLUMNS, number("percent", "Expected outliers %", 5), ACTION)
register(G, "column_outliers", detect.column_outliers, f"Column outliers ({len(detect.COLUMN_METHODS)} methods)", "Judge each column on its own with the method you pick", COLUMNS,
         choice("method", "Method", *detect.COLUMN_METHODS), number("factor", "Strictness (0 = standard)", 0),
         choice("action", "Then", "remove", "cap", "blank", "median", "flag"))
register(G, "row_outliers", detect.row_outliers, f"Row outliers ({len(detect.ROW_METHODS)} models)", "Rows unusual across all numbers, scored by the model you pick", COLUMNS,
         choice("method", "Method", *detect.ROW_METHODS), number("percent", "Expected outliers %", 5), number("neighbors", "Neighbours", 20), ACTION)
register(G, "regression_outliers", detect.regression_outliers, "Outliers against a target", "Rows a straight-line fit cannot explain", TARGET,
         choice("method", "Method", *detect.REGRESSION_METHODS), number("limit", "Limit", 3), choice("action", "Then", "remove", "flag", "blank"))

G = "Missing values"
register(G, "drop_threshold", _by_threshold(), "Drop by threshold", "Keep only rows or columns that are filled enough",
         number("threshold", "Minimum filled %", 50), choice("axis", "Apply to", "rows", "columns"))
register(G, "drop_columns_any", missing.dropped_columns(drop_columns_any.execute), "Drop incomplete columns", "Any missing value drops the column")
register(G, "drop_rows_any", rows_only(drop_rows_any.execute), "Drop incomplete rows", "Any missing value drops the row")
register(G, "drop_rows_missing_in", missing.drop_rows_missing_in, "Require values", "Drop rows missing these columns", REQUIRED_COLUMNS)
register(G, "missing_flags", missing.missing_flags, "Flag missing values", "Add columns marking the gaps", COLUMNS)
register(G, "impute_mean", missing.impute_mean, "Impute mean", "Fill numbers with the average", COLUMNS)
register(G, "impute_median", missing.impute_median, "Impute median", "Fill numbers with the middle value", COLUMNS)
register(G, "impute_mode", missing.impute_mode, "Impute most common", "Fill with the most frequent value", COLUMNS)
register(G, "group_impute", missing.group_impute, "Impute by group", "e.g. salary median per department", COLUMNS, GROUP_BY, choice("method", "Use", "median", "mean", "mode"))
register(G, "knn_impute", missing.knn_impute, "Impute from neighbours (KNN)", "Numbers, from similar rows", COLUMNS, number("neighbors", "Neighbours", 5))
register(G, "knn_category", missing.knn_category, "KNN for categories", "Text gaps, from similar rows", COLUMNS, number("neighbors", "Neighbours", 5))
register(G, "iterative_impute", missing.iterative_impute, "Iterative impute (MICE)", "Estimate from all other numbers", COLUMNS)
register(G, "regression_impute", missing.regression_impute, "Regression impute", "Predict from the other columns", COLUMNS)
register(G, "forest_impute", missing.forest_impute, "Random forest impute", "MissForest; numbers and text", COLUMNS)
register(G, "hot_deck", missing.hot_deck, "Hot-deck impute", "Copy from the most similar row", COLUMNS)
register(G, "random_impute", missing.random_impute, "Random sample impute", "Keeps the column's spread", COLUMNS)
register(G, "end_of_distribution", missing.end_of_distribution, "End of distribution", "A value far outside the usual", COLUMNS, choice("side", "Side", "high", "low"), number("deviations", "Std deviations", 3))
register(G, "fill_extreme", missing.fill_extreme, "Fill with min or max", "The column's smallest or largest", COLUMNS, choice("end", "Use", "maximum", "minimum"))
register(G, "interpolate", missing.interpolate, "Interpolate", "Estimate from neighbouring rows", COLUMNS,
         choice("method", "Method", "linear", "time", "spline", "polynomial", "nearest"), number("order", "Order (spline, polynomial)", 2), column("time_column", "Date column (time)", "for time", needed=False))
register(G, "forward_fill", missing.forward_fill, "Forward fill", "Copy the value above", COLUMNS)
register(G, "backward_fill", missing.backward_fill, "Backward fill", "Copy the value below", COLUMNS)
register(G, "group_fill", missing.group_fill, "Fill within groups", "Never across customers or sensors", COLUMNS, GROUP_BY, choice("method", "Method", "forward", "backward", "interpolate"))
register(G, "rolling_fill", missing.rolling_fill, "Rolling average fill", "From the values just before", COLUMNS, number("window", "Window", 5), choice("statistic", "Use", "mean", "median"))
register(G, "seasonal_fill", missing.seasonal_fill, "Seasonal fill", "Same point one period earlier", COLUMNS, number("period", "Period (rows)", 7))
register(G, "missing_category", missing.missing_category, "Missing as a category", "Blank text becomes 'Missing'", COLUMNS, words("label", "Label", "Missing"))
register(G, "fill_constant", missing.fill_constant, "Fill with a value", "Use a value you choose", COLUMNS, words("value", "Value", "0"))
register(G, "impute_statistic", impute.impute_statistic, f"Impute other averages ({len(impute.STATISTICS)} kinds)", "Trimmed, geometric, harmonic, Huber, Hodges-Lehmann…", COLUMNS,
         choice("method", "Average", *impute.STATISTICS), number("quantile", "Percentile (quantile)", 25))
register(G, "impute_model", impute.impute_model, f"Impute with a model ({len(impute.MODEL_METHODS)} methods)", "MICE variants, EM, SVD, PMM, autoencoder, mixtures…", COLUMNS,
         choice("method", "Method", *impute.MODEL_METHODS), number("neighbors", "Neighbours (knn)", 5), number("rank", "Rank (svd, pca, nmf; 0 = auto)", 0))
register(G, "impute_category", impute.impute_category, f"Predict missing categories ({len(impute.CATEGORY_METHODS)} models)", "Text gaps from the other columns", COLUMNS,
         choice("method", "Model", *impute.CATEGORY_METHODS))

G = "New columns"
register(G, "formula", features.formula, "Formula column", "e.g. price x quantity", column("left", "First", "column or number"),
         choice("operator", "Do", "multiply", "add", "subtract", "divide"), column("right", "Second", "column or number"), words("name", "New column", "result"))
register(G, "ratio", features.ratio, "Ratio column", "One column divided by another", column("top", "Top"), column("bottom", "Bottom"))
register(G, "date_parts", types.date_parts, "Split dates", "Year, month, day, weekday columns", COLUMNS)
register(G, "date_flags", features.date_flags, "Quarter, weekend, holiday", "Flags from date columns", COLUMNS, words("country", "Holiday country", placeholder="e.g. IN, US"))
register(G, "cyclical_dates", features.cyclical_dates, "Cyclical dates", "Month and weekday as sine and cosine", COLUMNS)
register(G, "text_length", features.text_length, "Text length", "Characters and word counts", COLUMNS)
register(G, "lag", features.lag, "Lag columns", "The value from earlier rows", REQUIRED_COLUMNS, number("periods", "Rows back", 1), ORDER_BY, OPTIONAL_GROUP)
register(G, "rolling", features.rolling, "Rolling columns", "Moving average, sum, min or max", REQUIRED_COLUMNS, number("window", "Window", 7),
         choice("statistic", "Use", "mean", "sum", "min", "max", "median", "std"), ORDER_BY, OPTIONAL_GROUP)
register(G, "interactions", features.interactions, "Interaction columns", "Multiply pairs of numbers", COLUMNS)
register(G, "polynomial", features.polynomial, "Polynomial columns", "Squares, cubes and higher", COLUMNS, number("degree", "Degree", 2))
register(G, "bin_numbers", encode.bin_numbers, "Bin numbers", "Add ranges as a new column", COLUMNS, number("bins", "Bins", 5), choice("method", "Method", "equal width", "equal count", "k-means"))
register(G, "custom_bins", encode.custom_bins, "Bins with your edges", "e.g. 18, 40, 65", column(), words("edges", "Edges", placeholder="18, 40, 65", needed=True), words("labels", "Labels", placeholder="optional: child, adult, ..."))
register(G, "tfidf", encode.tfidf, "TF-IDF", "Turn text into word weights", column(), number("words", "Words", 50))

register("New columns", "bin_columns", engineer.bin_columns, f"Bin by a method ({len(engineer.BIN_METHODS)} methods)", "Freedman-Diaconis, Jenks, MDLP, ChiMerge, tree, monotonic…", COLUMNS,
         choice("method", "Method", *engineer.BIN_METHODS), number("bins", "Bins (most methods)", 5), column("target", "Target (supervised methods)", "optional", needed=False),
         choice("labels", "Label as", "number", "range"))
register("New columns", "row_stats", engineer.row_stats, f"Across a row ({len(engineer.ROW_STATS)} summaries)", "Sum, spread, counts of blanks or zeros, which column is largest…", COLUMNS,
         choice("method", "Summary", *engineer.ROW_STATS), words("name", "New column", placeholder="optional"))
register("New columns", "group_stats", engineer.group_stats, f"Compare with the group ({len(engineer.GROUP_STATS)} ways)", "Group average, rank in group, share of group total…", COLUMNS,
         words("group_by", "Group by", placeholder="column(s)", needed=True), choice("method", "Add", *engineer.GROUP_STATS))
register("New columns", "cluster_features", engineer.cluster_features, f"Clusters and scores ({len(engineer.CLUSTER_METHODS)} kinds)", "K-means label or distances, mixture probabilities, outlier scores", COLUMNS,
         choice("method", "Add", *engineer.CLUSTER_METHODS), number("clusters", "Clusters", 5), number("neighbors", "Neighbours (LOF)", 10))
register("New columns", "basis_features", engineer.basis_features, f"Curve features ({len(engineer.BASIS_METHODS)} kinds)", "Splines, radial basis, random Fourier, hinges, steps", COLUMNS,
         choice("method", "Add", *engineer.BASIS_METHODS), number("count", "How many", 5), number("degree", "Spline degree", 3))
register("New columns", "date_features", derived.date_features, f"Read a date ({len(derived.DATE_PARTS)} ways)", "Week, season, fiscal quarter, part of day, days from a date…", COLUMNS,
         choice("part", "Add", *derived.DATE_PARTS), number("fiscal_start", "Financial year starts in month", 4), words("reference", "Reference date", placeholder="2024-01-01"),
         choice("south", "Seasons for", "northern hemisphere", "southern hemisphere"))
register("New columns", "text_features", derived.text_features, f"Measure text ({len(derived.TEXT_PARTS)} ways)", "Length, letters, entropy, has URL, count of a pattern…", COLUMNS,
         choice("part", "Add", *derived.TEXT_PARTS), words("pattern", "Text or pattern", placeholder="for count, contains, starts, ends"))

G = "Time series"
register(G, "fix_timestamps", series.fix_timestamps, f"Fix the time column ({len(series.TIME_FIX_METHODS)} ways)", "Sort, remove repeats, fill missing times, flag gaps…", column("order_by", "Date column", "date column", needed=False),
         choice("method", "How", *series.TIME_FIX_METHODS), words("frequency", "Frequency", "D", placeholder="D, H, 15min, W, MS"), OPTIONAL_GROUP)
register(G, "fill_series", series.fill_series, f"Fill gaps in a series ({len(series.FILL_METHODS)} methods)", "PCHIP, Akima, splines, Kalman, seasonal…", COLUMNS,
         choice("method", "Method", *series.FILL_METHODS), ORDER_BY, OPTIONAL_GROUP, number("order", "Order (polynomial)", 3), number("period", "Period (seasonal)", 7), number("window", "Window (averages)", 3))
register(G, "smooth_series", series.smooth_series, f"Smooth a series ({len(series.SMOOTH_METHODS)} methods)", "Savitzky-Golay, LOWESS, Gaussian, Butterworth, Whittaker…", COLUMNS,
         choice("method", "Method", *series.SMOOTH_METHODS), number("window", "Window", 5), number("strength", "Strength (0 = standard)", 0), ORDER_BY, OPTIONAL_GROUP)
register(G, "series_outliers", series.series_outliers, f"Spikes in a series ({len(series.SERIES_OUTLIER_METHODS)} methods)", "Rolling z-score, CUSUM, seasonal ESD, stuck sensors…", COLUMNS,
         choice("method", "Method", *series.SERIES_OUTLIER_METHODS), number("window", "Window", 7), number("limit", "Limit", 3.5), number("period", "Period (seasonal)", 7), ORDER_BY, OPTIONAL_GROUP,
         choice("action", "Then", "flag", "blank", "interpolate", "remove"))
register(G, "series_features", series.series_features, f"Columns from a series ({len(series.FEATURE_METHODS)} kinds)", "Differences, expanding and rolling statistics, decomposition, Fourier terms", COLUMNS,
         choice("method", "Add", *series.FEATURE_METHODS), number("window", "Window", 7), number("period", "Period", 7), number("quantile", "Percentile (rolling-quantile)", 50),
         number("harmonics", "Harmonics (fourier)", 2), ORDER_BY, OPTIONAL_GROUP)

G = "Scale and transform"
register(G, "round_numbers", types.round_numbers, "Round numbers", "Fix the decimal places", COLUMNS, number("decimals", "Decimals", 2))
register(G, "log_transform", transform.log_transform, "Log transform", "log(1 + x), skips negative columns", COLUMNS)
register(G, "sqrt_transform", transform.sqrt_transform, "Square root", "Skips negative columns", COLUMNS)
register(G, "reciprocal", transform.reciprocal, "Reciprocal", "1 / x, skips columns with zero", COLUMNS)
register(G, "boxcox_transform", transform.boxcox_transform, "Box-Cox", "For positive skewed numbers", COLUMNS)
register(G, "power_transform", transform.power_transform, "Power transform", "Yeo-Johnson, for skewed data", COLUMNS)
register(G, "quantile_transform", transform.quantile_transform, "Quantile transform", "Map to a normal shape", COLUMNS)
register(G, "min_max", transform.min_max, "Scale 0 to 1", "Min-max scaling", COLUMNS)
register(G, "standardize", transform.standardize, "Standardize", "Mean 0, deviation 1", COLUMNS)
register(G, "robust_scale", transform.robust_scale, "Robust scale", "Median and IQR; ignores outliers", COLUMNS)
register(G, "max_abs", transform.max_abs, "Max-abs scale", "Divide by the largest size", COLUMNS)
register(G, "normalize_rows", transform.normalize_rows, "Normalise rows", "Each row to length 1", COLUMNS)
register(G, "scale_columns", scaling.scale_columns, f"Scale columns ({len(scaling.SCALE_METHODS)} methods)", "Median-MAD, decimal, unit length, to a range…", COLUMNS,
         choice("method", "Method", *scaling.SCALE_METHODS), number("low", "Low (range, percentile)", 0), number("high", "High (range, percentile)", 1))
register(G, "transform_columns", scaling.transform_columns, f"Transform columns ({len(scaling.FORMULA_METHODS)} formulas)", "Signed log, asinh, logit, probit, Anscombe, cube root…", COLUMNS,
         choice("method", "Formula", *scaling.FORMULA_METHODS), number("constant", "Constant (scale, base, power)", 1))
register(G, "normal_scores", scaling.normal_scores, f"Reshape to a distribution ({len(scaling.DISTRIBUTION_METHODS)} ways)", "Rank-gauss, uniform, Johnson SU, logistic…", COLUMNS,
         choice("method", "Method", *scaling.DISTRIBUTION_METHODS), number("constant", "Clip at (z-then-clip)", 3))
register(G, "group_scale", scaling.group_scale, f"Scale within groups ({len(scaling.GROUP_SCALE_METHODS)} ways)", "e.g. salary compared with its own department", COLUMNS, GROUP_BY,
         choice("method", "Method", *scaling.GROUP_SCALE_METHODS))
register(G, "scale_rows", scaling.scale_rows, f"Scale across each row ({len(scaling.ROW_METHODS)} ways)", "Share of the row's total, row z-score…", COLUMNS,
         choice("method", "Method", *scaling.ROW_METHODS))

G = "Encode categories"
register(G, "group_rare", encode.group_rare, "Group rare categories", "Uncommon values become Other", COLUMNS, number("percent", "Below %", 1))
register(G, "ordinal_encode", encode.ordinal_encode, "Ordinal encode", "low, medium, high become 0, 1, 2", column(), words("order", "Order, low to high", placeholder="low, medium, high", needed=True))
register(G, "target_encode", encode.target_encode, "Target encode", "Average outcome per category", COLUMNS, TARGET, number("smoothing", "Smoothing", 10))
register(G, "woe_encode", encode.woe_encode, "Weight of evidence", "For a two-value target", COLUMNS, TARGET)
register(G, "frequency_encode", encode.frequency_encode, "Frequency encode", "Category becomes how common it is", COLUMNS)
register(G, "count_encode", encode.count_encode, "Count encode", "Category becomes how many rows", COLUMNS)
register(G, "hash_encode", encode.hash_encode, "Hash encode", "Categories into fixed buckets", COLUMNS, number("buckets", "Buckets", 16))
register(G, "binary_encode", encode.binary_encode, "Binary encode", "Category number written in bits", COLUMNS)
register(G, "label_encode", encode.label_encode, "Label encode", "Categories become integers", COLUMNS)
register(G, "one_hot", encode.one_hot, "One-hot encode", "One 0/1 column per category", COLUMNS, number("max_values", "Max categories", 20), choice("drop_first", "Drop first", "no", "yes"))
register(G, "encode_columns", encoders.encode_columns, f"Encode with a method ({len(encoders.METHODS)} ways)", "Leave-one-out, James-Stein, CatBoost, Helmert, base-N, multi-hot…", COLUMNS,
         choice("method", "Method", *encoders.METHODS), column("target", "Target (target methods)", "optional", needed=False),
         number("smoothing", "Smoothing (target methods)", 10), number("base", "Base (base-n)", 3),
         words("separator", "Separator (multi-hot)", "|"), number("quantile", "Percentile (target-quantile)", 50), number("top", "Top categories (similarity)", 10))

G = "Choose columns"
register(G, "drop_correlated_columns", features.drop_correlated_columns, "Drop correlated columns", "Near-identical numeric columns", number("threshold", "Correlation above", 0.95))
register(G, "low_variance", features.low_variance, "Drop low variance", "Numbers that barely change", number("threshold", "Variance at most", 0.01))
register(G, "vif_filter", features.vif_filter, "VIF filter", "Drop columns predicted by the others", number("limit", "VIF above", 10))
register(G, "mutual_information", features.mutual_information, "Best by mutual information", "Keep what tells most about the target", TARGET, number("keep", "Keep", 10))
register(G, "chi_square", features.chi_square, "Best by chi-square", "Keep what depends most on the class", TARGET, number("keep", "Keep", 10))
register(G, "target_leaks", training.target_leaks, "Catch target leaks", "Columns that give the answer away", TARGET, number("threshold", "Match at least", 0.98), choice("action", "Then", "drop", "warn"))
register(G, "pca", transform.pca, "PCA", "Compress numbers into components", COLUMNS, number("components", "Components", 2))
register(G, "truncated_svd", transform.truncated_svd, "Truncated SVD", "Compression without centring", COLUMNS, number("components", "Components", 2))
register(G, "ica", transform.ica, "ICA", "Independent components", COLUMNS, number("components", "Components", 2))
register(G, "select_features", featsel.select_features, f"Select features ({len(featsel.SELECT_METHODS)} methods)", "Filters, sparse models, forests, RFE, Boruta, mRMR…", COLUMNS,
         column("target", "Target column", "needed for most methods", needed=False), choice("method", "Method", *featsel.SELECT_METHODS), number("keep", "Keep the best", 10))
register(G, "reduce_dimensions", featsel.reduce_dimensions, f"Reduce dimensions ({len(featsel.REDUCE_METHODS)} methods)", "Kernel PCA, factor analysis, Isomap, LDA, NCA, autoencoder…", COLUMNS,
         choice("method", "Method", *featsel.REDUCE_METHODS), number("components", "Components", 2), number("neighbors", "Neighbours (isomap, lle)", 10),
         column("target", "Target (lda, nca, pls)", "optional", needed=False))

G = "Ready for training"
register(G, "split_data", training.split_data, "Train / validation / test", "Random split, adds a split column", column("target", "Keep proportions of", "optional target column", needed=False), number("validation", "Validation %", 15), number("test", "Test %", 15), choice("method", "How", *training.SPLIT_METHODS))
register(G, "time_split", training.time_split, "Split by time", "Oldest train, newest test", column("date_column", "Date column"), number("validation", "Validation %", 15), number("test", "Test %", 15))
register(G, "group_split", training.group_split, "Split by group", "A customer is never in two splits", column("group_column", "Group column"), number("validation", "Validation %", 15), number("test", "Test %", 15))
register(G, "kfold", training.kfold, "K-fold column", "For cross-validation", number("folds", "Folds", 5), column("target", "Keep proportions of", "optional", needed=False),
         choice("method", "How", *training.FOLD_METHODS), column("group_column", "Group column (group folds)", "optional", needed=False),
         column("date_column", "Date column (time blocks)", "optional", needed=False))
register(G, "balance_classes", training.balance_classes, "Balance classes", "Training rows only", TARGET,
         choice("method", "Method", *training.BALANCE_METHODS))

G = "Finishing"
register(G, "format_dates", types.format_dates, "Format dates", "Write dates one way", COLUMNS, words("pattern", "Format", "%Y-%m-%d"))
register(G, "downcast", types.downcast, "Use less memory", "Smaller number types and categories")

DEFAULT_STEPS = ("drop_rows_all",)

SPLITS = ("split_data", "time_split", "group_split")
# Learned steps that only choose columns do not need the split to exist first.
STRUCTURAL = {"drop_columns_all", "drop_constant_columns", "drop_duplicate_columns", "drop_id_columns",
              "drop_threshold", "drop_columns_any", "missing_flags"}
USES_SPLIT = ({name for name, (function, _, _) in ALGORITHMS.items() if isinstance(function, Learned)}
              - STRUCTURAL) | {"balance_classes", "target_leaks"}
NEEDS_OTHER_FILE = ("lookup", "check_exists", "combine_tables")


def _cells_changed(before, after):
    if before.shape != after.shape or not before.index.equals(after.index):
        return 0
    total = 0
    for position in range(before.shape[1]):
        a, b = before.iloc[:, position], after.iloc[:, position]
        same = (a.astype(object) == b.astype(object)) | (a.isna() & b.isna())
        total += int((~same.fillna(False).astype(bool)).sum())
    return total


def _as_triple(step):
    if isinstance(step, str):
        return step, {}, None
    if isinstance(step, tuple) and len(step) == 3:
        return step
    name, params, *state = step
    return name, params, state[0] if state else None


def arrange(steps, splits=SPLITS, uses_split=USES_SPLIT):
    """Put the train/test split just before the first step that learns from the data.

    Cleaning such as removing duplicates stays ahead of the split, so copies cannot
    end up on both sides; anything that learns comes after it.
    """
    steps = [_as_triple(step) for step in steps]
    chosen = [step for step in steps if step[0] in splits]
    if not chosen:
        return steps
    others = [step for step in steps if step[0] not in splits]
    at = next((i for i, step in enumerate(others) if step[0] in uses_split), len(others))
    return others[:at] + chosen + others[at:]


def _has(df, name):
    try:
        pick(df, [name])
        return True
    except ValueError:
        return False


TABLES = Family(ALGORITHMS, PARAMS, SPLITS, USES_SPLIT)


def run_steps(df, steps=DEFAULT_STEPS, references=None, found=None, family=TABLES, observe=None):
    """Run the steps. A step is a name, (name, settings), or (name, settings, learned).

    `learned` is what a step worked out last time; given it, the step is applied
    without learning again. `references` are other tables some steps can look in.
    Pass `found` (a dict) when the recipe is shared by several tables: a step naming
    columns then uses those this table has at that moment, and is skipped if it has
    none of them. `found` collects which names each step came across.
    `family` says which set of steps the names belong to, and `observe` is called with
    (name, label, before, after) for each step that ran.
    Returns the cleaned frame and a per-step report of what changed.
    """
    report = []
    given = [_as_triple(step) for step in steps]
    for step in arrange(given, family.splits, family.uses_split):
        name, params, state = step
        at = next(i for i, other in enumerate(given) if other is step)  # its place in the recipe as given
        if name == "custom":  # the user's own code; "title" is only its label
            function, label = custom.execute, params.get("title") or "My step"
            params = {"code": params.get("code", "")}
        elif name in family.algorithms:
            function, label = family.algorithms[name][:2]
        else:
            raise ValueError(f"Unknown step: {name}")
        unset = [p["label"] for p in family.params.get(name, ()) if p.get("needed") and not str(params.get(p["name"], "")).strip()]
        if unset:  # say so rather than quietly doing nothing
            report.append({"at": at, "step": name, "label": label, "rows_removed": 0, "columns_removed": 0, "cells_changed": 0,
                           "note": f"Not run: set {', '.join(unset)}", "learned": None})
            continue
        if name in NEEDS_OTHER_FILE:
            params = {**params, "references": references}
        if found is not None and as_list(params.get("columns", "")):
            present = [c for c in as_list(params["columns"]) if _has(df, c)]
            found.setdefault(at, set()).update(present)
            if not present:
                continue
            params = {**params, "columns": present}
        before = df
        learned = None
        try:
            if isinstance(function, Learned):
                learned = state if state is not None else function.fit(training_rows(df), **params)
                df = function.apply(df, learned)
            else:
                df = function(df, **params)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
            raise ValueError(f"{label} failed: {error}") from error
        note = df.attrs.pop("note", "") if df is not before else ""
        if observe:
            observe(name, label, before, df)
        report.append({
            "at": at,
            "step": name,
            "label": label,
            "rows_removed": len(before) - len(df),
            "columns_removed": before.shape[1] - df.shape[1],
            "cells_changed": _cells_changed(before, df),
            "note": note,
            "learned": learned,
        })
    return df, report


def execute_algorithms(df, steps=DEFAULT_STEPS):
    return run_steps(df, steps)[0]
