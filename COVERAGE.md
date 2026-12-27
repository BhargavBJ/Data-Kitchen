# Coverage of the cleaning steps

Generated from the step registries (tables: `engine/execute_algorithms.py`; text, image and audio: their `engine/*_steps.py`). A *step* is one entry in the app; a step with a *Way / Method / Kind* list does a different thing for each entry, and every entry counts as one method.
**214 steps, 1210 selectable methods.** Text, image and audio steps follow the tables, at the end. Video is not built yet.


Some lists are formats or variants rather than separate algorithms (for example, kinds of value to standardise, parts of a date, names of columns styles), so read the method count as *options you can pick*, not as 'distinct research papers'.

## Spreadsheet layout

| Step | What it does | Options | Where |
|---|---|---|---|
| `promote_header` | Find the header row — When titles sit above the real column names | 1 | algortihms/excel.py |
| `join_header_rows` | Join header rows — A header spread over several rows becomes one | 1 | algortihms/excel.py |
| `drop_edges` | Drop first or last rows — Titles and footnotes | 1 | algortihms/rows.py |
| `drop_total_rows` | Drop totals and notes — Total, subtotal, note and source rows | 1 | algortihms/excel.py |
| `fill_merged` | Fill merged cells — Copy the value down into the blanks | 1 | algortihms/excel.py |
| `excel_errors` | Clear error codes — #DIV/0!, #REF!, #VALUE! become missing | 1 | algortihms/excel.py |

## Text and format

| Step | What it does | Options | Where |
|---|---|---|---|
| `normalize_column_names` | Tidy column names — 'First Name' becomes first_name | 1 | algortihms/text.py |
| `fix_unicode` | Fix odd characters — Normalise unicode and remove invisible characters | 1 | algortihms/text.py |
| `remove_html` | Remove HTML — Strip tags and decode entities | 1 | algortihms/text.py |
| `remove_noise` | Remove links and emojis — URLs, @mentions, #hashtags, emojis | 5: all, urls, emojis, mentions, hashtags | algortihms/text.py |
| `remove_accents` | Remove accents — 'café' becomes 'cafe' | 1 | algortihms/text.py |
| `trim_whitespace` | Trim spaces — Remove leading, trailing and repeated spaces | 1 | algortihms/text.py |
| `missing_tokens` | Mark placeholders as missing — N/A, null, ?, -, unknown, none, error and blanks | 1 | algortihms/text.py |
| `unify_categories` | Unify spellings — 'delhi ' and 'Delhi' become one value | 1 | algortihms/text.py |
| `group_similar` | Group similar spellings — Near-identical values become the commonest one | 1 | algortihms/text.py |
| `merge_similar_values` | Merge spellings — Fingerprint, phonetic codes, nearest neighbour… | 11: fingerprint, ngram-fingerprint, soundex, metaphone, nysiis, match-rating-codex, sorted-words, no-vowels, nearest-levenshtein, nearest-jaro-winkler, nearest-token-set | algortihms/linkage.py |
| `change_case` | Change letter case — Lower, upper or title case | 1 | algortihms/text.py |
| `remove_punctuation` | Remove punctuation — Keep only letters, digits and spaces | 1 | algortihms/text.py |
| `remove_stopwords` | Remove stop words — Drop 'the', 'and', 'of' from text | 1 | algortihms/text.py |
| `spell_correct` | Correct spelling — English words; check the result | 1 | algortihms/text.py |
| `standardise_values` | Standardise a kind of value — Emails, URLs, IBAN, ISBN, postcodes, names, amounts in words… | 58: email, email-gmail-canonical, email-remove-plus-tag, url, url-domain, url-remove-tracking, ip-address-short, ip-address-full, mac-address, isbn-13, iban, credit-card-number, uuid, vehicle-vin, us-ssn, us-zip-code, uk-postcode, canada-postal-code, india-pin-code, us-state, gender, currency-code, language-code, colour-hex, time-24-hour, date-time-iso-8601, date-iso, day-name, day-number, month-name, month-number, quarter-label, person-name, name-last-first, company-name, address-abbreviate, address-expand, number-in-words, roman-numeral, ordinal-number, fraction, number-with-suffix, accounting-number, european-number, non-latin-digits, scientific-notation, byte-size, range-middle, range-low, range-high, coordinate-degrees-minutes-seconds, feet-and-inches-to-cm, age-text-to-years, unicode-nfc, unicode-nfkc, fix-mojibake, html-entities, smart-punctuation | algortihms/standardise.py |
| `transform_text` | Change text — Case styles, stems, sound codes, shapes, brackets, numbers inside text… | 46: snake_case, camelCase, PascalCase, kebab-case, CONSTANT_CASE, Sentence case, Smart Title Case, swap case, remove digits, remove non-ASCII characters, transliterate to ASCII, remove control characters, remove text in brackets, collapse repeated characters, collapse repeated words, remove duplicate words, sort words, reverse word order, first words, last words, cut at a word, remove leading zeros, strip trailing punctuation, newlines to spaces, expand contractions, expand abbreviations, fix spacing around punctuation, stem (Porter), stem (Lancaster), stem (Snowball), lemmatise (WordNet), sound code (Soundex), sound code (Metaphone), sound code (NYSIIS), pattern shape, first number, all numbers, text between delimiters, remove prefix, remove suffix, add prefix, add suffix, remove all spaces, tabs to spaces, keep letters and spaces, keep digits and letters | algortihms/cells.py |
| `detect_language` | Detect the language — Adds a column with the language code | 1 | algortihms/cells.py |

## Rules and checks

| Step | What it does | Options | Where |
|---|---|---|---|
| `check_rule` | Check a rule — Find values that break a rule, then flag, blank or remove them | 36: is missing, is a repeat of another value, is outside a range, is not above zero, is negative, is not a whole number, does not match a pattern, is not in a list, is shorter than, is longer than, is not a valid email, is not a valid web address, is a date in the future, is a date before a given date, is a date before another column, is lower than the row above, leaves a gap in the sequence, fails the card-number check, fails the ISBN check, fails the IBAN check, has spaces at the ends, contains digits, contains letters, contains non-ASCII characters, looks like a placeholder, is one character repeated, is a rare category, breaks a dependency on another column, differs from the same value in other cases, is a different type from most values, is not a multiple of, has more decimals than, is not a valid colour, is not a valid time of day, is not a valid IP address, is not a valid UUID | algortihms/validate.py |
| `data_check` | Look for problems — Reports what it finds in the report; the data stays as it is | 18: missing values, constant columns, columns that look like IDs, mixed types in a column, dominant value, Benford's law, skewed columns, strongly related column pairs, class balance, repeated rows, date range and gaps, case and spacing problems, values that are probably typos, drift between training and test, columns with negative values, text that looks numeric, very rare categories, outlier counts | algortihms/validate.py |

## Privacy

| Step | What it does | Options | Where |
|---|---|---|---|
| `anonymise_values` | Hide values — Masks, hashes, pseudonyms, bands, noise, date shifts, shuffles… | 40: mask-all-characters, mask-keep-last, mask-keep-first, mask-keep-ends, redact, first-letter-only, initials, length-only, hash-hmac-sha256, hash-hmac-sha1, hash-hmac-md5, hash-blake2b, token-in-order-of-appearance, token-random-number, token-random-words, pseudonym-person, pseudonym-email, keep-email-domain-only, format-preserving-random, truncate-ip-address, truncate-postcode, suppress-rare-values, shuffle-values, swap-values-in-group, round-to-multiple, bands-of-width, age-bands, top-and-bottom-code, laplace-noise-differential-privacy, gaussian-noise, multiplicative-noise, micro-aggregation, rank-swap, coarsen-coordinates, shift-dates-together, shift-dates-randomly, dates-to-month, dates-to-quarter, dates-to-year, dates-to-week | algortihms/anonymise.py |
| `k_anonymity` | Make rows hard to single out (k-anonymity) — Rows whose identifying columns are shared by fewer than k rows are removed, blanked or marked Other | 1 | algortihms/anonymise.py |

## Find, extract and check

| Step | What it does | Options | Where |
|---|---|---|---|
| `replace_values` | Find and replace — Swap one value for another (empty = missing) | 1 | algortihms/text.py |
| `map_values` | Replace many values — A list of old => new | 1 | algortihms/text.py |
| `regex_replace` | Pattern replace — Regular expression find and replace | 1 | algortihms/text.py |
| `extract_pattern` | Extract into a column — Copy what matches a pattern | 1 | algortihms/text.py |
| `keep_digits` | Keep digits only — Strip everything but numbers | 1 | algortihms/text.py |
| `standard_phone` | Standardise phone numbers — Last N digits; shorter ones go missing | 1 | algortihms/text.py |
| `phone_by_country` | Check phone numbers — By country rules; written as +code | 1 | algortihms/text.py |
| `validate_format` | Check URLs, IPs, postcodes — Badly formed values go missing | 1 | algortihms/text.py |
| `invalid_emails` | Blank invalid emails — Uses columns with 'mail' in the name | 1 | algortihms/text.py |
| `pad_text` | Zero-pad codes — '42' becomes '000042' | 1 | algortihms/text.py |
| `cut_text` | Cut long text — Keep the first N characters | 1 | algortihms/text.py |
| `split_names` | Split full names — First, middle and last name | 1 | algortihms/text.py |
| `country_codes` | Standardise countries — Names and spellings to ISO codes | 1 | algortihms/text.py |

## Data types and dates

| Step | What it does | Options | Where |
|---|---|---|---|
| `percentages` | Percentages to fractions — '45%' becomes 0.45 | 1 | algortihms/text.py |
| `convert_units` | Numbers with units — '5 lb' and '2 kg' into one unit | 1 | algortihms/text.py |
| `fix_numbers` | Fix number columns — '$1,200' or '45%' become numbers; bad values go missing | 1 | algortihms/types.py |
| `fix_booleans` | Fix yes/no columns — yes, no, true, false become booleans | 1 | algortihms/types.py |
| `fix_dates` | Fix date columns — Mixed date formats become real dates | 1 | algortihms/types.py |
| `excel_dates` | Excel serial dates — 44562 becomes 2022-01-01 | 1 | algortihms/types.py |
| `unix_dates` | Unix timestamps — Seconds since 1970 become dates | 1 | algortihms/types.py |
| `time_zone` | Convert time zone — Shift date-times between zones | 1 | algortihms/types.py |
| `durations` | Durations to numbers — '2h 30m' becomes 150 | 1 | algortihms/types.py |
| `date_difference` | Time between dates — End minus start, as a new column | 1 | algortihms/types.py |
| `age_from_date` | Age from birth date — Whole years, as a new column | 1 | algortihms/types.py |
| `convert_type` | Change column type — Force text, number, date, yes/no or category | 5: text, number, date, boolean, category | algortihms/types.py |

## Columns

| Step | What it does | Options | Where |
|---|---|---|---|
| `drop_columns` | Drop chosen columns — Remove the columns you name | 1 | algortihms/structure.py |
| `keep_columns` | Keep only columns — Drop all the others | 1 | algortihms/structure.py |
| `drop_pattern` | Drop by name pattern — e.g. every 'Unnamed' column | 1 | algortihms/structure.py |
| `reorder_columns` | Reorder columns — The ones you name come first | 1 | algortihms/structure.py |
| `rename_columns` | Rename columns — old:new, other:better | 1 | algortihms/structure.py |
| `split_column` | Split a column — 'New York, NY' into two | 1 | algortihms/structure.py |
| `merge_columns` | Merge columns — Join several into one | 1 | algortihms/structure.py |
| `drop_columns_all` | Drop empty columns — Columns with no values at all | 1 | algortihms/missing.py |
| `drop_constant_columns` | Drop constant columns — Columns with a single value | 1 | algortihms/missing.py |
| `drop_duplicate_columns` | Drop duplicate columns — Columns that repeat another exactly | 1 | algortihms/missing.py |
| `drop_id_columns` | Drop ID columns — Every value different | 1 | algortihms/missing.py |

## Rows and rules

| Step | What it does | Options | Where |
|---|---|---|---|
| `drop_rows_all` | Drop empty rows — Rows with no values at all | 1 | engine/execute_algorithms.py |
| `remove_duplicates` | Remove duplicates — Identical rows | 1 | engine/execute_algorithms.py |
| `remove_duplicates_by` | Duplicates by key — Same values in chosen columns | 1 | algortihms/rows.py |
| `fuzzy_duplicates` | Near-duplicate rows — Spelling-variant copies | 1 | algortihms/rows.py |
| `fuzzy_dedupe` | Find look-alike rows — Pick the measure, the blocking, the grouping and which row to keep | 28: levenshtein, damerau-levenshtein, optimal-string-alignment, jaro, jaro-winkler, hamming, indel, longest-common-subsequence, common-prefix, common-suffix, ratio, partial-ratio, token-sort-ratio, token-set-ratio, token-ratio, weighted-ratio, quick-ratio, jaccard-tokens, jaccard-3grams, dice-bigrams, cosine-3grams, overlap-tokens, monge-elkan, same-soundex, same-metaphone, same-nysiis, longest-common-substring, smith-waterman | algortihms/linkage.py |
| `probabilistic_dedupe` | Statistical matching (Fellegi-Sunter) — Learns how much each column's agreement says | 9: first, last, most-complete, longest-text, newest, oldest, merge-fill-blanks, merge-most-common, flag-only | algortihms/linkage.py |
| `near_duplicate_numbers` | Near-duplicate numbers — Rows equal up to small differences | 1 | algortihms/linkage.py |
| `subset_rows` | Rows contained in other rows — A row that is a part of a fuller row | 1 | algortihms/linkage.py |
| `filter_rows` | Filter rows — Keep rows that match | 6: equals, not equals, contains, does not contain, greater than, less than | algortihms/rows.py |
| `filter_many` | Filter with several rules — AND / OR conditions | 1 | algortihms/rows.py |
| `cross_rule` | Rule across columns — e.g. end after start, parts add to total | 6: <=, <, =, >=, >, add up to | algortihms/rows.py |
| `sort_rows` | Sort rows — Order by columns | 1 | algortihms/rows.py |
| `top_n` | Keep the top rows — Largest or smallest, per group | 1 | algortihms/rows.py |
| `sample_rows` | Random sample — Keep a random subset | 1 | algortihms/rows.py |
| `stratified_sample` | Sample keeping classes — Same mix of classes, fewer rows | 1 | algortihms/rows.py |

## Table shape and other files

| Step | What it does | Options | Where |
|---|---|---|---|
| `unpivot` | Wide to long — Turn columns into rows | 1 | algortihms/structure.py |
| `pivot` | Long to wide — Turn row values into columns | 6: first, sum, mean, count, min, max | algortihms/structure.py |
| `summarise` | Group and summarise — One row per group | 9: sum, mean, median, count, min, max, nunique, first, last | algortihms/structure.py |
| `explode_column` | Split lists into rows — 'a; b' becomes two rows | 1 | algortihms/structure.py |
| `resample` | Resample time series — One row per hour, day, week or month | 6: sum, mean, median, min, max, count | algortihms/features.py |
| `lookup` | Look up from another file — Bring columns across by a key | 1 | algortihms/structure.py |
| `check_exists` | Check IDs exist — Is each key in another file? | 1 | algortihms/structure.py |
| `aggregate_rows` | Summarise by group — Sums, spreads, shares, joined text… one row per group or on every row | 44: sum, mean, median, min, max, count (not missing), count missing, count different, first, last, first not missing, last not missing, most common, share of the most common, entropy, standard deviation, variance, standard error, range, interquartile range, median absolute deviation, coefficient of variation, skewness, kurtosis, product, sum of squares, geometric mean, harmonic mean, 10th percentile, 25th percentile, 75th percentile, 90th percentile, trimmed mean (10%), mean of non-zero values, share above zero, any true (non-zero), all true (non-zero), join all as text, join different values as text, shortest text, longest text, earliest date, latest date, span of dates (days) | algortihms/layout.py |
| `add_numbers` | Number or rank rows — Row numbers, ranks, quartiles, ids, first and last in group… | 26: row number, row number from zero, row number from the bottom, row number in group, row number in group from the bottom, size of group, group number, first row of group, last row of group, times this value has appeared so far, times this value appears, rank (lowest first), rank (highest first), rank with ties shared (lowest), rank without gaps, rank in order of appearance, share of rows ranked below, quartile (1 to 4), decile (1 to 10), percentile (1 to 100), share of the way through the table, odd or even row, every n-th row, random id (number), unique id (UUID), hash of the row | algortihms/layout.py |
| `select_columns` | Keep or drop columns that… — Mostly empty, constant, a type, a name pattern, copies… | 26: unnamed, all values missing, no missing values, more than this percent missing, less than this percent missing, only one value, one value fills over this percent of rows, fewer different values than, more different values than, every value different, number columns, text columns, date columns, true or false columns, name matches a pattern, name does not match a pattern, name is longer than, mostly zeros (over this percent), mostly empty text (over this percent), has negative numbers, has decimals, text longer than (average characters), values contain a pattern, is a copy of an earlier column, range is under this value, name has special characters | algortihms/layout.py |
| `rename_style` | Rename columns — Naming conventions, prefixes, suffixes, shortening… | 26: snake_case, camelCase, PascalCase, kebab-case, UPPER_SNAKE_CASE, lower case words, Title Case Words, UPPER CASE, lower case, spaces to underscores, remove special characters, remove accents, ASCII letters only, remove digits, remove leading digits, trim spaces, add prefix, add suffix, remove prefix, remove suffix, replace text, shorten to this many characters, number repeated names, name by position (col_1, col_2…), put the column kind in the name, add the table position | algortihms/layout.py |
| `split_text` | Split text into columns — Separators, patterns, positions, emails, web addresses, JSON, paths… | 26: by a separator, at the first separator, at the last separator, by a pattern with groups, at fixed positions, first characters, last characters, first word, last word, each word, letters and digits, before and after a character, email parts, web address parts, name=value pairs, JSON keys, list items, text in brackets, chunks of a fixed length, words of a camelCase name, date parts, time parts, IP address parts, file path parts, phone number parts, decimal and whole parts | algortihms/layout.py |
| `combine_tables` | Join or compare with another file — Left, inner, outer joins, anti-join, stack, intersect, nearest match… | 15: add columns (keep every row), add columns (keep only rows found in both), add columns (also keep rows only in the other file), add columns (keep rows from either file), keep rows found in the other file, keep rows not found in the other file, add the other file's rows below, add the other file's rows below, without repeats, keep whole rows that are in both files, remove whole rows that are in the other file, place the files side by side, add columns from the nearest earlier number, add columns from the nearest number, count matches in the other file, add every pairing of rows | algortihms/layout.py |
| `reshape_table` | Reshape the table — Totals, transpose, stack, wide to long, count and share tables… | 13: add a totals row, add a totals column, add a share-of-total column per number column, transpose, transpose, using the first column as the new header, stack columns into one column, wide to long by name prefix, count table (rows by columns), share table (rows by columns), sum table (rows by columns), cumulative total per column, difference from the row above per column, percent change from the row above | algortihms/layout.py |

## Places and labels

| Step | What it does | Options | Where |
|---|---|---|---|
| `check_coordinates` | Check coordinates — Out of range, 0/0, swapped, too coarse, outside a box, far from the rest… | 10: outside the valid range, exactly 0 and 0, latitude and longitude look swapped, has fewer than this many decimals, outside a box, not a number, same point as the row above, far from the middle of the others, sign looks flipped, repeated exactly many times | algortihms/geo.py |
| `geo_features` | Add place columns — Geohash, plus code, UTM, distances, bearings, nearest rows, clusters… | 31: geohash, plus code, maidenhead locator, UTM zone, UTM easting (metres), UTM northing (metres), web mercator x (metres), web mercator y (metres), point on a unit sphere (x, y, z), grid cell of this size (km), rounded coordinates, hemisphere, antipode, distance to a point (km), distance to a point (miles), distance by the law of cosines (km), distance on a flat map (km), distance by city blocks (km), distance to the second pair of columns (km), bearing to a point (degrees), compass direction to a point, bearing to the second pair of columns, distance to the row above (km), path length so far (km), speed from the row above (km/h), distance to the middle of all points (km), distance to the nearest other row (km), row number of the nearest other row, rows within this distance (km), cluster of nearby points (DBSCAN), inside the box (south, north, west, east) | algortihms/geo.py |
| `label_quality` | Find wrong labels — Rows whose target value probably is a mistake; flag, remove or relabel | 15: conflicting duplicates, label spelling variants, labels used only once, confident learning (cross-validated), low confidence in the given label, small margin against another label, unsure model (high entropy), neighbours disagree, several models disagree with the label, wrong by cross-validation, odd one out inside its label, gradient boosting disagrees, large cross-validated error, target far from similar rows, target is an outlier within similar rows | algortihms/labels.py |

## Outliers

| Step | What it does | Options | Where |
|---|---|---|---|
| `out_of_range` | Blank impossible values — Numbers outside a range become missing (e.g. negative age) | 1 | algortihms/outliers.py |
| `remove_iqr` | Remove outliers (IQR) — Rows far outside the middle half | 1 | algortihms/outliers.py |
| `cap_iqr` | Cap outliers (IQR) — Pull extreme values to the limit | 1 | algortihms/outliers.py |
| `remove_zscore` | Remove outliers (z-score) — Rows far from the mean | 1 | algortihms/outliers.py |
| `remove_mad` | Remove outliers (median) — Modified z-score | 1 | algortihms/outliers.py |
| `winsorize` | Winsorize — Clip to percentiles | 1 | algortihms/outliers.py |
| `trim_percentile` | Trim by percentile — Remove the far tails | 1 | algortihms/outliers.py |
| `grubbs` | Grubbs test — Statistical test for extreme values | 1 | algortihms/outliers.py |
| `group_outliers` | Outliers within groups — Judge each group on its own | 1 | algortihms/outliers.py |
| `hampel` | Hampel filter — Time series: smooth away spikes | 1 | algortihms/outliers.py |
| `flag_outliers` | Flag outliers — Mark them instead of removing | 1 | algortihms/outliers.py |
| `isolation_forest` | Isolation forest — Model-based detection across all numbers | 1 | algortihms/outliers.py |
| `local_outlier` | Local outlier factor — Rows unlike their neighbours | 1 | algortihms/outliers.py |
| `mahalanobis` | Elliptic envelope — Mahalanobis distance from the centre | 1 | algortihms/outliers.py |
| `dbscan` | DBSCAN — Rows away from every dense cluster | 1 | algortihms/outliers.py |
| `one_class_svm` | One-class SVM — A boundary around normal rows | 1 | algortihms/outliers.py |
| `column_outliers` | Column outliers — Judge each column on its own with the method you pick | 20: tukey-far, adjusted-boxplot, modified-zscore, double-mad, qn-estimator, sn-estimator, sigma-clipping, median-ratio, log-zscore, yeo-johnson-iqr, trimmed-zscore, winsorized-zscore, mean-abs-deviation, chauvenet, peirce, generalized-esd, skew-adjusted-sigma, percentile-gap, largest-gap, hdr-density | algortihms/detect.py |
| `row_outliers` | Row outliers — Rows unusual across all numbers, scored by the model you pick | 26: knn-distance, knn-mean, knn-median, knn-cosine, ldof, loop, odin, abod, bagged-lof, hbos, ecod, loda, pca-error, pca-t2, pca-minor, kernel-pca, gaussian-mixture, kmeans-distance, cblof, kernel-density, autoencoder, leverage, max-robust-z, manhattan-median, sgd-svm, extended-isolation | algortihms/detect.py |
| `regression_outliers` | Outliers against a target — Rows a straight-line fit cannot explain | 6: studentised-residual, cooks-distance, dffits, huber-residual, ransac-residual, theil-sen-residual | algortihms/detect.py |

## Missing values

| Step | What it does | Options | Where |
|---|---|---|---|
| `drop_threshold` | Drop by threshold — Keep only rows or columns that are filled enough | 1 | engine/execute_algorithms.py |
| `drop_columns_any` | Drop incomplete columns — Any missing value drops the column | 1 | algortihms/missing.py |
| `drop_rows_any` | Drop incomplete rows — Any missing value drops the row | 1 | engine/execute_algorithms.py |
| `drop_rows_missing_in` | Require values — Drop rows missing these columns | 1 | algortihms/missing.py |
| `missing_flags` | Flag missing values — Add columns marking the gaps | 1 | algortihms/missing.py |
| `impute_mean` | Impute mean — Fill numbers with the average | 1 | algortihms/missing.py |
| `impute_median` | Impute median — Fill numbers with the middle value | 1 | algortihms/missing.py |
| `impute_mode` | Impute most common — Fill with the most frequent value | 1 | algortihms/missing.py |
| `group_impute` | Impute by group — e.g. salary median per department | 1 | algortihms/missing.py |
| `knn_impute` | Impute from neighbours (KNN) — Numbers, from similar rows | 1 | algortihms/missing.py |
| `knn_category` | KNN for categories — Text gaps, from similar rows | 1 | algortihms/missing.py |
| `iterative_impute` | Iterative impute (MICE) — Estimate from all other numbers | 1 | algortihms/missing.py |
| `regression_impute` | Regression impute — Predict from the other columns | 1 | algortihms/missing.py |
| `forest_impute` | Random forest impute — MissForest; numbers and text | 1 | algortihms/missing.py |
| `hot_deck` | Hot-deck impute — Copy from the most similar row | 1 | algortihms/missing.py |
| `random_impute` | Random sample impute — Keeps the column's spread | 1 | algortihms/missing.py |
| `end_of_distribution` | End of distribution — A value far outside the usual | 1 | algortihms/missing.py |
| `fill_extreme` | Fill with min or max — The column's smallest or largest | 1 | algortihms/missing.py |
| `interpolate` | Interpolate — Estimate from neighbouring rows | 5: linear, time, spline, polynomial, nearest | algortihms/missing.py |
| `forward_fill` | Forward fill — Copy the value above | 1 | algortihms/missing.py |
| `backward_fill` | Backward fill — Copy the value below | 1 | algortihms/missing.py |
| `group_fill` | Fill within groups — Never across customers or sensors | 1 | algortihms/missing.py |
| `rolling_fill` | Rolling average fill — From the values just before | 1 | algortihms/missing.py |
| `seasonal_fill` | Seasonal fill — Same point one period earlier | 1 | algortihms/missing.py |
| `missing_category` | Missing as a category — Blank text becomes 'Missing' | 1 | algortihms/missing.py |
| `fill_constant` | Fill with a value — Use a value you choose | 1 | algortihms/missing.py |
| `impute_statistic` | Impute other averages — Trimmed, geometric, harmonic, Huber, Hodges-Lehmann… | 9: trimmed-mean, geometric-mean, harmonic-mean, midrange, hodges-lehmann, huber-mean, interquartile-mean, quantile, least-frequent | algortihms/impute.py |
| `impute_model` | Impute with a model — MICE variants, EM, SVD, PMM, autoencoder, mixtures… | 20: knn-weighted, mice-ridge, mice-lasso, mice-elastic-net, mice-decision-tree, mice-extra-trees, mice-gradient-boosting, mice-knn, mice-bagging, stochastic-regression, pmm, em-gaussian, svd, soft-impute, pca-em, nmf, kmeans-cluster, gaussian-mixture, autoencoder, nearest-row | algortihms/impute.py |
| `impute_category` | Predict missing categories — Text gaps from the other columns | 7: logistic-regression, naive-bayes, decision-tree, gradient-boosting, extra-trees, svm, discriminant-analysis | algortihms/impute.py |

## New columns

| Step | What it does | Options | Where |
|---|---|---|---|
| `formula` | Formula column — e.g. price x quantity | 1 | algortihms/features.py |
| `ratio` | Ratio column — One column divided by another | 1 | algortihms/features.py |
| `date_parts` | Split dates — Year, month, day, weekday columns | 1 | algortihms/types.py |
| `date_flags` | Quarter, weekend, holiday — Flags from date columns | 1 | algortihms/features.py |
| `cyclical_dates` | Cyclical dates — Month and weekday as sine and cosine | 1 | algortihms/features.py |
| `text_length` | Text length — Characters and word counts | 1 | algortihms/features.py |
| `lag` | Lag columns — The value from earlier rows | 1 | algortihms/features.py |
| `rolling` | Rolling columns — Moving average, sum, min or max | 6: mean, sum, min, max, median, std | algortihms/features.py |
| `interactions` | Interaction columns — Multiply pairs of numbers | 1 | algortihms/features.py |
| `polynomial` | Polynomial columns — Squares, cubes and higher | 1 | algortihms/features.py |
| `bin_numbers` | Bin numbers — Add ranges as a new column | 1 | algortihms/encode.py |
| `custom_bins` | Bins with your edges — e.g. 18, 40, 65 | 1 | algortihms/encode.py |
| `tfidf` | TF-IDF — Turn text into word weights | 1 | algortihms/encode.py |
| `bin_columns` | Bin by a method — Freedman-Diaconis, Jenks, MDLP, ChiMerge, tree, monotonic… | 20: freedman-diaconis, sturges, scott, rice, doane, square-root, equal-frequency, jenks-natural-breaks, geometric-intervals, log-scale, standard-deviations, iqr-based, gaussian-mixture, lloyd-max, head-tail-breaks, decision-tree, chi-merge, mdlp-entropy, one-rule, monotonic-woe | algortihms/engineer.py |
| `row_stats` | Across a row — Sum, spread, counts of blanks or zeros, which column is largest… | 28: sum, mean, median, minimum, maximum, std, variance, range, geometric-mean, count-filled, count-missing, count-zero, count-positive, count-negative, name-of-largest, name-of-smallest, l1-norm, l2-norm, entropy, skew, kurtosis, median-absolute-deviation, iqr, first-filled, last-filled, all-equal, all-missing, any-missing | algortihms/engineer.py |
| `group_stats` | Compare with the group — Group average, rank in group, share of group total… | 23: mean, median, std, minimum, maximum, sum, count, distinct-count, most-common, first, last, range, difference-from-mean, difference-from-median, z-score-in-group, rank-in-group, percent-rank-in-group, share-of-group-total, ratio-to-group-mean, is-group-maximum, is-group-minimum, running-share, row-number-in-group | algortihms/engineer.py |
| `cluster_features` | Clusters and scores — K-means label or distances, mixture probabilities, outlier scores | 11: kmeans-label, kmeans-distances, mini-batch-kmeans-label, gaussian-mixture-label, gaussian-mixture-probabilities, birch-label, bisecting-kmeans-label, isolation-score, local-outlier-score, distance-to-nearest-neighbour, mean-distance-to-centre | algortihms/engineer.py |
| `basis_features` | Curve features — Splines, radial basis, random Fourier, hinges, steps | 6: spline, radial-basis-clusters, random-fourier, polynomial-count-sketch, piecewise-linear-hinges, step-functions | algortihms/engineer.py |
| `date_features` | Read a date — Week, season, fiscal quarter, part of day, days from a date… | 39: year, quarter, month, month-name, day, day-of-week, weekday-name, day-of-year, week-of-year, iso-year, week-of-month, is-weekend, is-month-start, is-month-end, is-quarter-start, is-quarter-end, is-year-start, is-year-end, is-leap-year, days-in-month, days-to-month-end, season, hour, minute, second, part-of-day, is-business-hours, fiscal-quarter, fiscal-year, unix-seconds, days-since-1970, julian-day, nth-weekday-of-month, days-since-today, days-from-reference, weeks-from-reference, months-from-reference, decimal-year, century | algortihms/derived.py |
| `text_features` | Measure text — Length, letters, entropy, has URL, count of a pattern… | 38: length, word-count, sentence-count, letter-count, digit-count, uppercase-count, lowercase-count, space-count, punctuation-count, special-character-count, non-ascii-count, unique-character-count, average-word-length, longest-word-length, longest-repeated-run, vowel-ratio, uppercase-ratio, digit-ratio, shannon-entropy, starts-with-digit, all-capitals, title-case, has-url, has-email, has-number, has-emoji, count-of-pattern, contains, starts-with, ends-with, first-word, last-word, first-character, last-character, number-of-lines, has-repeated-words, compression-ratio, token-hash-bucket | algortihms/derived.py |

## Time series

| Step | What it does | Options | Where |
|---|---|---|---|
| `fix_timestamps` | Fix the time column — Sort, remove repeats, fill missing times, flag gaps… | 9: sort, drop-repeated-times-keep-first, drop-repeated-times-keep-last, average-repeated-times, fill-missing-times, flag-gaps, round-times, next-business-day, days-since-start | algortihms/series.py |
| `fill_series` | Fill gaps in a series — PCHIP, Akima, splines, Kalman, seasonal… | 17: pchip, akima, cubic-spline, quadratic, slinear, barycentric, krogh, from-derivatives, polynomial, kalman-level, kalman-trend, seasonal-decomposition, moving-average, weighted-moving-average, exponential-average, trend-regression, nearest-both-sides-mean | algortihms/series.py |
| `smooth_series` | Smooth a series — Savitzky-Golay, LOWESS, Gaussian, Butterworth, Whittaker… | 18: moving-average, weighted-moving-average, exponential, holt-double-exponential, savitzky-golay, gaussian, median-filter, butterworth-low-pass, lowess, whittaker, hodrick-prescott, henderson, binomial, triangular, kolmogorov-zurbenko, kalman-smoother, running-minimum, running-maximum | algortihms/series.py |
| `series_outliers` | Spikes in a series — Rolling z-score, CUSUM, seasonal ESD, stuck sensors… | 12: rolling-z-score, rolling-mad, ewma-chart, cusum, stl-residual, seasonal-esd, moving-range, spike-in-differences, flat-line, level-shift, spectral-residual, isolation-on-windows | algortihms/series.py |
| `series_features` | Columns from a series — Differences, expanding and rolling statistics, decomposition, Fourier terms | 27: difference, seasonal-difference, log-return, percent-change, lead, cumulative-sum, cumulative-product, cumulative-max, cumulative-min, expanding-mean, expanding-std, expanding-min, expanding-max, ewm-mean, ewm-std, rolling-skew, rolling-kurtosis, rolling-quantile, rolling-rank, rolling-z-score, rolling-slope, rolling-range, rolling-missing-count, since-last-change, decompose, fourier-terms, time-since-start | algortihms/series.py |

## Scale and transform

| Step | What it does | Options | Where |
|---|---|---|---|
| `round_numbers` | Round numbers — Fix the decimal places | 1 | algortihms/types.py |
| `log_transform` | Log transform — log(1 + x), skips negative columns | 1 | algortihms/transform.py |
| `sqrt_transform` | Square root — Skips negative columns | 1 | algortihms/transform.py |
| `reciprocal` | Reciprocal — 1 / x, skips columns with zero | 1 | algortihms/transform.py |
| `boxcox_transform` | Box-Cox — For positive skewed numbers | 1 | algortihms/transform.py |
| `power_transform` | Power transform — Yeo-Johnson, for skewed data | 1 | algortihms/transform.py |
| `quantile_transform` | Quantile transform — Map to a normal shape | 1 | algortihms/transform.py |
| `min_max` | Scale 0 to 1 — Min-max scaling | 1 | algortihms/transform.py |
| `standardize` | Standardize — Mean 0, deviation 1 | 1 | algortihms/transform.py |
| `robust_scale` | Robust scale — Median and IQR; ignores outliers | 1 | algortihms/transform.py |
| `max_abs` | Max-abs scale — Divide by the largest size | 1 | algortihms/transform.py |
| `normalize_rows` | Normalise rows — Each row to length 1 | 1 | algortihms/transform.py |
| `scale_columns` | Scale columns — Median-MAD, decimal, unit length, to a range… | 16: mean-normalisation, median-mad, median-only, mean-only, iqr-only, std-only, percentile-range, winsorised-minmax, trimmed-standardise, qn-scale, sn-scale, decimal-scaling, unit-sum, unit-length, coefficient-of-variation, to-range | algortihms/scaling.py |
| `transform_columns` | Transform columns — Signed log, asinh, logit, probit, Anscombe, cube root… | 23: log-shifted, log2, log10, log-base, signed-log, cube-root, square, cube, power, exp, asinh, sigmoid, tanh, logit, probit, arcsine-sqrt, anscombe, freeman-tukey, negative-reciprocal, fisher-z, reflect-then-log, box-cox-fixed, yeo-johnson-fixed | algortihms/scaling.py |
| `normal_scores` | Reshape to a distribution — Rank-gauss, uniform, Johnson SU, logistic… | 8: rank-gauss, uniform, ecdf, rank, johnson-su, logistic, laplace, z-then-clip | algortihms/scaling.py |
| `group_scale` | Scale within groups — e.g. salary compared with its own department | 8: standardise, min-max, median-mad, centre-on-mean, centre-on-median, rank, share-of-total, divide-by-max | algortihms/scaling.py |
| `scale_rows` | Scale across each row — Share of the row's total, row z-score… | 9: length-l2, length-l1, largest-value, standardise, min-max, share-of-total, rank, centre-on-mean, centre-on-median | algortihms/scaling.py |

## Encode categories

| Step | What it does | Options | Where |
|---|---|---|---|
| `group_rare` | Group rare categories — Uncommon values become Other | 1 | algortihms/encode.py |
| `ordinal_encode` | Ordinal encode — low, medium, high become 0, 1, 2 | 1 | algortihms/encode.py |
| `target_encode` | Target encode — Average outcome per category | 1 | algortihms/encode.py |
| `woe_encode` | Weight of evidence — For a two-value target | 1 | algortihms/encode.py |
| `frequency_encode` | Frequency encode — Category becomes how common it is | 1 | algortihms/encode.py |
| `count_encode` | Count encode — Category becomes how many rows | 1 | algortihms/encode.py |
| `hash_encode` | Hash encode — Categories into fixed buckets | 1 | algortihms/encode.py |
| `binary_encode` | Binary encode — Category number written in bits | 1 | algortihms/encode.py |
| `label_encode` | Label encode — Categories become integers | 1 | algortihms/encode.py |
| `one_hot` | One-hot encode — One 0/1 column per category | 1 | algortihms/encode.py |
| `encode_columns` | Encode with a method — Leave-one-out, James-Stein, CatBoost, Helmert, base-N, multi-hot… | 21: ordinal-by-frequency, ordinal-by-appearance, helmert, sum-deviation, backward-difference, polynomial, base-n, gray-code, thermometer, multi-hot, similarity, leave-one-out, james-stein, catboost, target-median, target-std, target-min, target-max, target-quantile, probability-ratio, ordinal-by-target | algortihms/encoders.py |

## Choose columns

| Step | What it does | Options | Where |
|---|---|---|---|
| `drop_correlated_columns` | Drop correlated columns — Near-identical numeric columns | 1 | algortihms/missing.py |
| `low_variance` | Drop low variance — Numbers that barely change | 1 | algortihms/missing.py |
| `vif_filter` | VIF filter — Drop columns predicted by the others | 1 | algortihms/missing.py |
| `mutual_information` | Best by mutual information — Keep what tells most about the target | 1 | algortihms/features.py |
| `chi_square` | Best by chi-square — Keep what depends most on the class | 1 | algortihms/features.py |
| `target_leaks` | Catch target leaks — Columns that give the answer away | 1 | algortihms/training.py |
| `pca` | PCA — Compress numbers into components | 1 | algortihms/transform.py |
| `truncated_svd` | Truncated SVD — Compression without centring | 1 | algortihms/transform.py |
| `ica` | ICA — Independent components | 1 | algortihms/transform.py |
| `select_features` | Select features — Filters, sparse models, forests, RFE, Boruta, mRMR… | 37: mean-absolute-difference, dispersion-ratio, laplacian-score, anova-f, pearson, spearman, kendall, distance-correlation, mutual-information, fisher-score, kruskal-wallis, mann-whitney, welch-t, roc-auc, ks-statistic, r-squared, information-gain, gain-ratio, symmetrical-uncertainty, information-value, relief, mrmr, lasso, elastic-net, ridge-weights, linear-svm-l1, random-forest, extra-trees, gradient-boosting, decision-tree, permutation, stability-selection, boruta, rfe-linear, rfe-forest, forward-selection, backward-elimination | algortihms/featsel.py |
| `reduce_dimensions` | Reduce dimensions — Kernel PCA, factor analysis, Isomap, LDA, NCA, autoencoder… | 22: incremental-pca, kernel-pca-rbf, kernel-pca-poly, kernel-pca-cosine, kernel-pca-sigmoid, sparse-pca, mini-batch-sparse-pca, factor-analysis, dictionary-learning, gaussian-random-projection, sparse-random-projection, isomap, locally-linear-embedding, modified-lle, nystroem-rbf, random-fourier-features, feature-agglomeration, nmf, autoencoder, lda, nca, pls | algortihms/featsel.py |

## Ready for training

| Step | What it does | Options | Where |
|---|---|---|---|
| `split_data` | Train / validation / test — Random split, adds a split column | 5: random, stratified-bins, systematic, ordered, cluster | algortihms/training.py |
| `time_split` | Split by time — Oldest train, newest test | 1 | algortihms/training.py |
| `group_split` | Split by group — A customer is never in two splits | 1 | algortihms/training.py |
| `kfold` | K-fold column — For cross-validation | 8: random, stratified-bins, group, stratified-group, time-blocks, contiguous, round-robin, leave-one-out | algortihms/training.py |
| `balance_classes` | Balance classes — Training rows only | 27: undersample, oversample, smote, smote-nc, adasyn, tomek, enn, borderline-smote, borderline-smote-2, svm-smote, kmeans-smote, smoten, safe-level-smote, rose, gaussian-noise, smote-enn, smote-tomek, renn, all-knn, nearmiss-1, nearmiss-2, nearmiss-3, cnn, one-sided, neighbourhood-cleaning, instance-hardness, cluster-centroids | algortihms/training.py |

## Finishing

| Step | What it does | Options | Where |
|---|---|---|---|
| `format_dates` | Format dates — Write dates one way | 1 | algortihms/types.py |
| `downcast` | Use less memory — Smaller number types and categories | 1 | algortihms/types.py |

# Text datasets

**60 steps, 279 selectable methods.**


## Fix broken text

| Step | What it does | Options | Where |
|---|---|---|---|
| `fix_encoding` | Fix garbled characters — 'cafÃ©' becomes 'café' | 1 | algortihms/nlp.py |
| `fix_unicode` | Fix odd characters — Normalise unicode and remove invisible characters | 1 | algortihms/nlp.py |
| `strip_html` | Remove HTML — Strip tags and scripts, decode entities | 1 | algortihms/nlp.py |
| `remove_markdown` | Remove Markdown — Headings, links, emphasis and code marks | 1 | algortihms/nlp.py |
| `unwrap_lines` | Join wrapped lines — Undo page-width line breaks and hyphenation | 1 | algortihms/nlp.py |
| `standard_punctuation` | Plain quotes and dashes — Curly quotes, long dashes and … become plain ones | 1 | algortihms/nlp.py |
| `tidy_spaces` | Trim spaces — Remove repeated spaces and blank lines | 1 | algortihms/nlp.py |
| `normalise_text` | Normalise text (23 ways) — Emojis and slang to words, ISO dates, quoted replies, citations, look-alike letters… | 23: emojis to words, emoticons to words, expand chat slang and short forms, numbers to words, spell out symbols, dates to ISO (month first), dates to ISO (day first), remove quoted replies, remove email signatures, remove citations, remove text in brackets, remove timestamps, remove code blocks, replace look-alike letters, decode leetspeak, shorten repeated punctuation, remove repeated words, remove lines of only symbols, remove page numbers and running headers, lower case except acronyms, sentence case, transliterate to ASCII, remove lines repeated across many documents | algortihms/textclean.py |

## Privacy

| Step | What it does | Options | Where |
|---|---|---|---|
| `mask_emails` | Mask emails — Becomes <EMAIL> | 1 | algortihms/privacy.py |
| `mask_urls` | Mask links — Web addresses become <URL> | 1 | algortihms/privacy.py |
| `mask_cards` | Mask card numbers — Payment cards, checked by their check digit | 1 | algortihms/privacy.py |
| `mask_ids` | Mask ID numbers — US SSN, Aadhaar, PAN, IBAN | 5: all, us ssn, aadhaar, pan, iban | algortihms/privacy.py |
| `mask_ips` | Mask IP addresses — IPv4 and IPv6 | 1 | algortihms/privacy.py |
| `mask_phones` | Mask phone numbers — By country numbering rules | 1 | algortihms/privacy.py |
| `mask_mentions` | Mask @mentions — User names become <USER> | 1 | algortihms/privacy.py |
| `mask_more` | Mask more details (10 kinds) — Dates, addresses, postcodes, secret keys, passwords, wallets, names after Mr/Dr… | 10: dates, street addresses, postcodes, secret keys and tokens, passwords written out, crypto wallet addresses, MAC addresses, coordinates, names after a title, vehicle registration (UK and India) | algortihms/textclean.py |

## Symbols and noise

| Step | What it does | Options | Where |
|---|---|---|---|
| `split_hashtags` | Hashtags — '#DataScience' becomes 'Data Science' | 1 | algortihms/nlp.py |
| `remove_emojis` | Remove emojis — Emojis and flags | 1 | algortihms/nlp.py |
| `remove_numbers` | Remove numbers — Whole numbers, not ones inside words | 1 | algortihms/nlp.py |
| `squeeze_repeats` | Shorten repeats — 'sooooo!!!!' becomes 'soo!' | 1 | algortihms/nlp.py |

## Normalise

| Step | What it does | Options | Where |
|---|---|---|---|
| `expand_contractions` | Expand contractions — "don't" becomes 'do not' | 1 | algortihms/nlp.py |
| `change_case` | Change letter case — Lower, upper or title case | 3: lower, upper, title | algortihms/nlp.py |
| `remove_accents` | Remove accents — 'café' becomes 'cafe' (Latin letters only) | 1 | algortihms/nlp.py |
| `spell_correct` | Correct spelling — One wrong letter, English words; check the result | 1 | algortihms/nlp.py |
| `regex_replace` | Pattern replace — Regular expression find and replace | 1 | engine/text_steps.py |
| `remove_punctuation` | Remove punctuation — Keep only letters, digits and spaces | 1 | algortihms/nlp.py |

## Filter and deduplicate

| Step | What it does | Options | Where |
|---|---|---|---|
| `quality_filter` | Quality filter (23 checks) — Web-text rules: too short, repeated lines, symbols, code, gibberish, boilerplate… | 23: too few words, too many words, odd average word length, too many symbols per word, too many lines starting with bullets, too many lines ending in ellipsis, too few words with letters, too few stop words, repeated lines, repeated paragraphs, one phrase repeated (top 2-grams), one phrase repeated (top 4-grams), too much upper case, too many digits, too many non-ASCII characters, too many links, placeholder text (lorem ipsum), looks like code, web page leftovers (cookies, javascript), repeats too compressible, very hard to read (Flesch below), gibberish (few vowels), rude words | algortihms/textclean.py |
| `remove_empty` | Remove empty — Documents with no words | 1 | algortihms/nlp.py |
| `filter_length` | Filter by length — Too short or too long | 1 | algortihms/nlp.py |
| `filter_pattern` | Filter by pattern — Remove or keep matching documents | 1 | algortihms/nlp.py |
| `keep_languages` | Keep languages — Removes text clearly in another language; short text is kept | 1 | algortihms/nlp.py |
| `remove_unlabelled` | Remove unlabelled — Documents with no class | 1 | algortihms/nlp.py |
| `rename_labels` | Rename or merge labels — An empty new name removes the class | 1 | algortihms/nlp.py |
| `exact_duplicates` | Remove duplicates — The same text again | 1 | algortihms/nlp.py |
| `near_duplicates` | Remove near-duplicates — Almost the same text | 1 | algortihms/nlp.py |
| `near_duplicates_by` | Near-duplicates, other measures (7) — TF-IDF cosine, simhash, token sets, shared lines… | 7: word TF-IDF cosine, character TF-IDF cosine, simhash, token set ratio, line overlap, same first words, same digits and letters only | algortihms/textmodel.py |
| `label_quality` | Find wrong labels (7 ways) — Documents whose class is probably a mistake | 7: confident learning (cross-validated), low confidence in the given label, wrong by cross-validation, neighbours disagree, Naive Bayes and logistic regression both disagree, label spelling variants, labels used only once | algortihms/textmodel.py |
| `conflicting_labels` | Conflicting labels — Same text in different classes | 1 | algortihms/nlp.py |
| `drop_rare_labels` | Drop rare classes — Classes with too few documents | 1 | algortihms/nlp.py |

## Words and NLP

| Step | What it does | Options | Where |
|---|---|---|---|
| `split_sentences` | Split into sentences — One row per sentence | 1 | algortihms/nlp.py |
| `chunk_text` | Chunk long text — Overlapping pieces of N words | 1 | algortihms/nlp.py |
| `remove_stopwords` | Remove stop words — English: the, and, of … | 1 | algortihms/nlp.py |
| `lemmatise` | Lemmatise — 'mice were running' becomes 'mouse be run' (English) | 1 | algortihms/nlp.py |
| `stem_words` | Stem words — 'running' becomes 'run' (English) | 1 | algortihms/nlp.py |
| `remove_rare_words` | Remove rare words — Seen fewer than N times in training | 1 | algortihms/nlp.py |
| `tokenise` | Tokenise — Add a column of tokens | 1 | algortihms/nlp.py |
| `split_documents` | Cut documents into pieces (7 ways) — Paragraphs, lines, sentence groups, characters, headings, a pattern | 7: paragraphs, lines, groups of sentences, overlapping groups of sentences, fixed number of characters, markdown headings, a pattern | algortihms/textclean.py |
| `tokenise_with` | Tokenise another way (9) — Tweets, Treebank, n-grams, syllables, BPE subwords… | 9: whitespace, words and punctuation (WordPunct), tweets (keeps emojis, hashtags, mentions), Penn Treebank, syllables, word pairs (bigrams), word triples (trigrams), character 3-grams, subwords learned from training (BPE) | algortihms/textclean.py |
| `stem_in_language` | Stem in a language (20 stemmers) — Porter, Lancaster, Snowball in 15 languages, Arabic, German | 20: porter, lancaster, snowball english, snowball arabic, snowball danish, snowball dutch, snowball finnish, snowball french, snowball german, snowball hungarian, snowball italian, snowball norwegian, snowball portuguese, snowball romanian, snowball russian, snowball spanish, snowball swedish, isri (arabic roots), cistem (german), plural -s only | algortihms/textclean.py |
| `remove_stopwords_in` | Remove stop words in a language (29) — NLTK lists, downloaded the first time | 29: arabic, azerbaijani, basque, bengali, catalan, chinese, danish, dutch, english, finnish, french, german, greek, hebrew, hinglish, hungarian, indonesian, italian, kazakh, nepali, norwegian, portuguese, romanian, russian, slovene, spanish, swedish, tajik, turkish | algortihms/textclean.py |
| `text_measures` | Measure the text (50 ways) — Lengths, ratios, readability scores… | 50: length, word-count, sentence-count, letter-count, digit-count, uppercase-count, lowercase-count, space-count, punctuation-count, special-character-count, non-ascii-count, unique-character-count, average-word-length, longest-word-length, longest-repeated-run, vowel-ratio, uppercase-ratio, digit-ratio, shannon-entropy, starts-with-digit, all-capitals, title-case, has-url, has-email, has-number, has-emoji, count-of-pattern, contains, starts-with, ends-with, first-word, last-word, first-character, last-character, number-of-lines, has-repeated-words, compression-ratio, token-hash-bucket, syllable-count, polysyllable-count, average-sentence-length, type-token-ratio, flesch-reading-ease, flesch-kincaid-grade, gunning-fog, smog-index, coleman-liau-index, automated-readability-index, lix, rix | engine/text_steps.py |
| `extract_items` | Pull out into a column (14 kinds) — Emails, links, hashtags, money, dates, phone numbers, quotes… | 14: emails, web addresses, hashtags, mentions, numbers, money amounts, percentages, dates, times, phone numbers, emojis, capitalised phrases, quoted text, acronyms | algortihms/textclean.py |
| `keywords` | Keywords (6 ways) — TF-IDF, RAKE, YAKE-style, TextRank, noun phrases | 6: TF-IDF top words, most frequent words, RAKE phrases, YAKE-style words, TextRank words, noun phrases | algortihms/textmodel.py |

## Ready for training

| Step | What it does | Options | Where |
|---|---|---|---|
| `split_data` | Train / validation / test — Same class mix; copies stay together | 1 | algortihms/nlp.py |
| `kfold` | K-fold column — For cross-validation | 1 | algortihms/nlp.py |
| `balance_classes` | Balance classes — Training rows only | 1 | algortihms/nlp.py |
| `augment` | Augment — Changed copies of training text | 4: swap words, delete words, typing mistakes, synonyms | algortihms/nlp.py |
| `tfidf` | TF-IDF — Word weights as columns, learned from training | 1 | engine/text_steps.py |
| `augment_more` | Augment, more ways (9) — Insertions, sentence shuffles, AEDA, keyboard and OCR slips, EDA… | 9: insert synonyms, shuffle sentences, insert punctuation (AEDA), keyboard slips, scanning (OCR) mistakes, drop letters, flip letter case, contract or expand (don't / do not), easy data augmentation mix (EDA) | algortihms/textclean.py |
| `vectorise_text` | Text to numbers (10 ways) — Counts, BM25, hashing, character n-grams, LSA, NMF, LDA topics… learned from training | 10: word counts, word present or not, word TF-IDF with pairs, character TF-IDF, hashed words, BM25 weights, topics by LSA (TF-IDF + SVD), topics by NMF, topics by LDA, Naive Bayes log-count ratios | algortihms/textmodel.py |

# Image datasets

**54 steps, 131 selectable methods.**


## Fix

| Step | What it does | Options | Where |
|---|---|---|---|
| `fix_rotation` | Fix rotation — Apply the camera's orientation tag | 1 | engine/image_steps.py |
| `to_rgb` | Convert to RGB — Three colour channels for every image | 1 | engine/image_steps.py |
| `crop_borders` | Crop plain borders — Cut off empty margins | 1 | engine/image_steps.py |
| `deskew` | Straighten pages — For scans and documents | 1 | engine/image_steps.py |

## Classes

| Step | What it does | Options | Where |
|---|---|---|---|
| `rename_classes` | Rename or merge classes — old => new, one per line | 1 | engine/image_steps.py |
| `remove_unlabelled` | Remove unlabelled — Images with no class | 1 | engine/image_steps.py |
| `drop_small_classes` | Drop small classes — Too few images to learn from | 1 | engine/image_steps.py |

## Remove bad images

| Step | What it does | Options | Where |
|---|---|---|---|
| `conflicting_labels` | Remove label conflicts — One picture in two classes | 1 | engine/image_steps.py |
| `cross_split_duplicates` | Remove train/test overlap — Copies on both sides of the split | 1 | engine/image_steps.py |
| `exact_duplicates` | Remove duplicates — Identical pixels | 1 | engine/image_steps.py |
| `near_duplicates` | Remove look-alikes — Resized or re-saved copies | 1 | engine/image_steps.py |
| `remove_small` | Remove tiny images — Shorter side below a limit | 1 | engine/image_steps.py |
| `remove_stretched` | Remove odd shapes — Very long or very thin | 1 | engine/image_steps.py |
| `unusual_colour` | Remove odd colour — Grey among colour, or the reverse | 1 | engine/image_steps.py |
| `remove_blurry` | Remove blurry — Low edge detail | 1 | engine/image_steps.py |
| `remove_dark` | Remove too dark — Average brightness 0-255 | 1 | engine/image_steps.py |
| `remove_bright` | Remove washed out — Average brightness 0-255 | 1 | engine/image_steps.py |
| `remove_flat` | Remove blank — Almost one colour | 1 | engine/image_steps.py |
| `remove_by_measure` | Remove by a quality measure (14) — Noise, JPEG blocks, blown-out or crushed, dull, black bars, file size… | 14: noise level, JPEG blockiness, share of blown-out pixels, share of crushed shadows, colourfulness, information (entropy, bits), saturation, share of the most common colour, megapixels (too small), megapixels (too large), file size (KB), black bars (share of edge rows and columns), detail by frequency (share of high frequencies), edge density | engine/image_more.py |
| `near_duplicates_by` | Remove look-alikes, other fingerprints (6) — Average, DCT, wavelet, block, colour layout hashes; colour histograms | 6: average hash, perceptual hash (DCT), wavelet hash (Haar), block mean hash, colour layout hash, colour histogram | engine/image_more.py |

## Model checks (PyTorch)

| Step | What it does | Options | Where |
|---|---|---|---|
| `model_lookalikes` | Remove near-identical scenes — Downloads a 45 MB model the first time | 1 | engine/image_models.py |
| `mislabelled` | Remove likely mislabelled — Neighbours belong to another class | 1 | engine/image_models.py |
| `odd_ones_out` | Remove odd ones out — Unlike the rest of the class | 1 | engine/image_models.py |

## Enhance

| Step | What it does | Options | Where |
|---|---|---|---|
| `denoise` | Reduce noise — Median filter | 1 | engine/image_steps.py |
| `white_balance` | White balance — Remove a colour cast | 1 | engine/image_steps.py |
| `gamma` | Gamma — Lift or deepen shadows | 1 | engine/image_steps.py |
| `auto_contrast` | Auto contrast — Stretch the tonal range | 1 | engine/image_steps.py |
| `equalize` | Equalize — Spread brightness evenly | 1 | engine/image_steps.py |
| `clahe` | Local contrast (CLAHE) — Detail in dark and bright areas | 1 | engine/image_steps.py |
| `sharpen` | Sharpen — Crisper edges | 1 | engine/image_steps.py |
| `enhance_more` | More filters (23) — Non-local means, bilateral, retinex, dehaze, colour balance, document black and white… | 23: non-local means denoise, bilateral filter, gaussian blur, median filter (5 pixels), unsharp mask, edge-preserving smoothing, detail enhance, white patch balance, shades-of-grey balance, single-scale retinex, multi-scale retinex, dehaze (dark channel), automatic gamma, log brightness curve, stretch each channel, reduce to a few colours, invert, swap red and blue (BGR fix), grey by averaging channels, Otsu black and white (documents), adaptive black and white (documents), remove specks (morphological opening), fill small gaps (morphological closing) | engine/image_more.py |

## Shape for training

| Step | What it does | Options | Where |
|---|---|---|---|
| `grayscale` | Grayscale — One channel | 1 | engine/image_steps.py |
| `resize` | Resize — One size for every image; needed for array files | 3: pad, crop, stretch | engine/image_steps.py |
| `reshape_images` | Crop, pad, scale or turn all (12) — Square or 4:3 crops, padding, side lengths, exact angles | 12: mirror every picture, flip every picture upside down, rotate every picture by the angle, crop the centre (percent kept), crop to a square, crop to 4:3, crop to 16:9, pad to a square, shorter side to this many pixels, longer side to this many pixels, shrink only if larger than this many pixels, scale by this percent | engine/image_more.py |

## Dataset

| Step | What it does | Options | Where |
|---|---|---|---|
| `split` | Train / validation / test — Replaces any existing folder split | 1 | engine/image_steps.py |
| `balance` | Balance classes — Same number of training images in each class | 1 | engine/image_steps.py |

## Augment (training only)

| Step | What it does | Options | Where |
|---|---|---|---|
| `augment_flip` | Add mirrored copies — Skip for text or one-sided objects | 1 | engine/image_steps.py |
| `augment_vflip` | Add upside-down copies — For top-down pictures | 1 | engine/image_steps.py |
| `augment_turn` | Add quarter turns — 90, 180 or 270 degrees | 1 | engine/image_steps.py |
| `augment_rotate` | Add rotated copies — Turn slightly | 1 | engine/image_steps.py |
| `augment_crop` | Add random crops — A part of the picture | 1 | engine/image_steps.py |
| `augment_zoom` | Add zoomed copies — Closer on the middle | 1 | engine/image_steps.py |
| `augment_brightness` | Add brighter copies — Change the lighting | 1 | engine/image_steps.py |
| `augment_contrast` | Add contrast copies — Stronger or weaker | 1 | engine/image_steps.py |
| `augment_color` | Add colour-shifted copies — Saturation and hue | 1 | engine/image_steps.py |
| `augment_noise` | Add noisy copies — Camera grain | 1 | engine/image_steps.py |
| `augment_blur` | Add blurred copies — Soft focus | 1 | engine/image_steps.py |
| `augment_cutout` | Add cut-out copies — A square blacked out | 1 | engine/image_steps.py |
| `augment_grayscale` | Add grey copies — Without colour | 1 | engine/image_steps.py |
| `augment_more` | Add copies, more ways (23) — Shear, elastic, motion blur, JPEG, fog, mixup, cutmix… | 23: shear sideways, shear up and down, shift, scale in or out, random affine (turn, shift, scale), elastic warp, grid distortion, motion blur, JPEG artefacts, lower resolution, salt and pepper noise, speckle noise, posterise, solarise, equalise copies, sharpen copies, gamma copies, channel shuffle, colour channel shift, fog, several cut-outs (hide and seek), mix with another of the same class (mixup), paste a patch from another of the same class (cutmix) | engine/image_more.py |

## Export

| Step | What it does | Options | Where |
|---|---|---|---|
| `normalise_arrays` | Normalised arrays — Decimal pixel values; needs Resize | 3: training mean and std, 0 to 1, ImageNet | engine/image_steps.py |
| `channels_first` | Channels first — Arrays as (N, C, H, W), for PyTorch | 1 | engine/image_steps.py |
| `hdf5_file` | HDF5 file — dataset.h5 instead of .npz | 1 | engine/image_steps.py |
| `split_files` | Arrays in parts — For datasets larger than memory | 1 | engine/image_steps.py |

# Audio datasets

**45 steps, 124 selectable methods.**


## Classes

| Step | What it does | Options | Where |
|---|---|---|---|
| `rename_classes` | Rename or merge classes — old => new, one per line | 1 | engine/audio_steps.py |
| `remove_unlabelled` | Remove unlabelled — Clips with no class | 1 | engine/audio_steps.py |
| `drop_small_classes` | Drop small classes — Too few clips to learn from | 1 | engine/audio_steps.py |

## Remove bad clips

| Step | What it does | Options | Where |
|---|---|---|---|
| `conflicting_labels` | Remove label conflicts — One recording in two classes | 1 | engine/audio_steps.py |
| `cross_split_duplicates` | Remove train/test overlap — Copies on both sides of the split | 1 | engine/audio_steps.py |
| `exact_duplicates` | Remove duplicates — Identical audio, even in different file formats | 1 | engine/audio_steps.py |
| `near_duplicates` | Remove look-alikes — The same sound re-encoded or re-saved | 1 | engine/audio_steps.py |
| `too_short` | Remove too short — Shorter than a limit | 1 | engine/audio_steps.py |
| `too_long` | Remove too long — Longer than a limit; use Cut into pieces to keep long recordings | 1 | engine/audio_steps.py |
| `remove_silent` | Remove silent — Nothing audible | 1 | engine/audio_steps.py |
| `mostly_silence` | Remove mostly silence — Little sound among the quiet | 1 | engine/audio_steps.py |
| `clipped` | Remove distorted — Samples stuck at full scale | 1 | engine/audio_steps.py |
| `remove_by_measure` | Remove by quality measure — 17 measures: noise, hum, clicks, bandwidth, dropouts, stereo faults and more | 17: too quiet (average level below, dB), flat dynamics (crest factor below, dB), low signal to noise (below, dB), DC offset (above), noise-like (spectral flatness above), low bandwidth (content stops below, kHz), hiss (zero-crossing rate above), dropouts (silent gaps above, %), clicks and pops (per second above), mains hum (energy at 50/60 Hz above, %), stereo imbalance (above, dB), out-of-phase stereo (correlation below), little voiced sound (below, %), low bit depth (bits below), stuck samples (repeated values above, %), long silence inside (above, seconds), low sample rate (below, Hz) | engine/audio_more.py |

## Fix and clean

| Step | What it does | Options | Where |
|---|---|---|---|
| `to_mono` | Convert to mono — One channel for every clip | 1 | engine/audio_steps.py |
| `resample` | Resample — One sample rate for every clip | 1 | engine/audio_steps.py |
| `highpass` | Remove rumble — High-pass filter | 1 | engine/audio_steps.py |
| `remove_hum` | Remove mains hum — Notch filters at 50 or 60 Hz and harmonics | 1 | engine/audio_steps.py |
| `reduce_noise` | Reduce noise — Spectral gating; for steady hiss and hum | 1 | engine/audio_steps.py |
| `trim_silence` | Trim silence — Cut the quiet start and end | 1 | engine/audio_steps.py |
| `normalise_loudness` | Match loudness — Same perceived loudness (LUFS) for every clip | 1 | engine/audio_steps.py |
| `normalise_peak` | Match peak level — Loudest sample at the same level | 1 | engine/audio_steps.py |
| `filter_more` | Filter — 13 filters: low/band-pass, telephone band, emphasis, boosts, de-ess, A-weighting | 13: low-pass (cut above), band-pass (keep an octave each side), band-stop (remove a band around), telephone band (300-3400 Hz), speech band (80-8000 Hz), remove DC offset, pre-emphasis (lift the highs), de-emphasis (undo pre-emphasis), bass boost below (+6 dB), treble boost above (+6 dB), de-ess (tame harsh highs above), A-weighting (as people hear it), Wiener filter (smooth steady noise) | engine/audio_more.py |
| `repair_audio` | Repair — 14 repairs: clicks, clipped peaks, dropouts, noise, dynamics, harmonic/percussive | 14: remove clicks and pops, repair clipped peaks, bridge short dropouts, spectral subtraction (steady noise), spectral Wiener filter (steady noise), noise gate (silence between sounds), compress dynamics (even out loud and quiet), expand dynamics (push down quiet parts), soft limiter (round off peaks), keep the tonal part (harmonic), keep the hits (percussive), automatic level (ride the gain), fade in and out, remove the centre (stereo vocals) | engine/audio_more.py |

## Shape for training

| Step | What it does | Options | Where |
|---|---|---|---|
| `cut_clips` | Cut into pieces — Long recordings become several clips; each recording stays in one split | 1 | engine/audio_steps.py |
| `fix_length` | Fixed length — Pad or crop every clip; needed for array files | 1 | engine/audio_steps.py |
| `shape_more` | Split or shape — 6 ways: split on silences, keep the loudest part, loop or pad to a length | 6: split on silences, keep the loudest part, centre on the loudest moment, loop short clips to length, pad both sides to length, pad by reflecting to length | engine/audio_more.py |

## Dataset

| Step | What it does | Options | Where |
|---|---|---|---|
| `split` | Train / validation / test — Replaces any existing folder split; recordings stay together | 1 | engine/audio_steps.py |
| `balance` | Balance classes — Same number of training clips in each class | 1 | engine/audio_steps.py |

## Augment (training only)

| Step | What it does | Options | Where |
|---|---|---|---|
| `augment_noise` | Add noisy copies — Background hiss | 1 | engine/audio_steps.py |
| `augment_shift` | Add time-shifted copies — Sound starts earlier or later | 1 | engine/audio_steps.py |
| `augment_speed` | Add speed-changed copies — Faster or slower, pitch moves too | 1 | engine/audio_steps.py |
| `augment_stretch` | Add time-stretched copies — Faster or slower, pitch kept | 1 | engine/audio_steps.py |
| `augment_pitch` | Add pitch-shifted copies — Higher or lower, length kept | 1 | engine/audio_steps.py |
| `augment_gain` | Add louder and quieter copies — Change the volume | 1 | engine/audio_steps.py |
| `augment_reverb` | Add echoey copies — A little room sound | 1 | engine/audio_steps.py |
| `augment_more` | Add more changed copies — 24 changes: coloured noise, filters, codecs, masking, echo, chorus, mixing clips | 24: pink noise, brown noise (rumble), muffled (low-pass), thin (high-pass), telephone band, random equaliser, distortion (soft clipping), bit crushing, lower sample rate, mu-law codec artefacts, time masking (silent spans), frequency masking (missing band), short dropouts, reversed, inverted polarity, tremolo (wobbling volume), echo, chorus, volume rides, random crop and pad, random fades, slowed then sped (pitch wobble), mix with a clip of the same class, background from another class | engine/audio_more.py |

## Export

| Step | What it does | Options | Where |
|---|---|---|---|
| `waveform_arrays` | Waveform arrays — The samples as an array; clips are padded to the longest | 1 | engine/audio_steps.py |
| `mel_spectrograms` | Mel spectrograms — Log-mel arrays for audio models | 1 | engine/audio_steps.py |
| `mfcc_features` | MFCCs — Compact features for classic models | 1 | engine/audio_steps.py |
| `scale_features` | Scale features — Zero mean, unit spread, measured on training clips only | 1 | engine/audio_steps.py |
| `flac_files` | FLAC files — Smaller lossless files instead of WAV | 1 | engine/audio_steps.py |
| `hdf5_file` | HDF5 file — dataset.h5 instead of .npz | 1 | engine/audio_steps.py |
| `split_files` | Arrays in parts — For datasets larger than memory | 1 | engine/audio_steps.py |
| `extra_features` | Other features — 11 more arrays: spectrograms, chroma, contrast, PCEN, tempogram, bands | 11: linear spectrogram (dB), log-frequency spectrogram (constant-Q style), chroma (12 pitch classes), spectral contrast, MFCCs with deltas, PCEN mel, spectral shape (centroid, bandwidth, roll-off, flatness, ZCR, RMS), onset strength, tempogram, Bark bands (critical bands), ERB bands (gammatone-style) | engine/audio_more.py |
| `feature_table` | Feature table — features.csv: spectral shape, contrast, chroma, MFCC averages and tempo for each clip, for classic models | 1 | engine/audio_more.py |
