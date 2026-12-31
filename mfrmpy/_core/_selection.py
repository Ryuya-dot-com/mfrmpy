"""Short diagnostics for column names and fitted labels."""
from decimal import Decimal
from itertools import islice
import re
import warnings

import numpy as np
import pandas as pd


_PARAMETER_FIELDS = {"theta", "population", "steps"}
WEIGHT_NOTE = ("The unselected Weight column is ignored. Each retained rating has unit weight, "
               "including rows marked zero. Filter unwanted ratings before fitting.")
WEIGHT_NOTE_JA = "選択していない Weight 列は使用しません。0の行も含め、有効な評定をすべて重み1で扱います。除外する行は推定前に取り除いてください。"


def ignored_weight(data, person, facets, score):
    if "Weight" not in data or "Weight" in (person, score, *facets):
        return False
    weights = pd.to_numeric(data["Weight"], errors="coerce")
    return not weights.eq(1).fillna(False).all()


def warn_ignored_weight(data, person, facets, score):
    if ignored_weight(data, person, facets, score):
        warnings.warn(WEIGHT_NOTE, UserWarning, stacklevel=3)


def temporal_score(dtype):
    if dtype.kind in "Mm" or isinstance(dtype, pd.PeriodDtype):
        return True
    if isinstance(dtype, pd.ArrowDtype):
        import pyarrow as pa
        return pa.types.is_temporal(dtype.pyarrow_dtype)
    return False


def fingerprint_dataframe(data, *, length=64):
    """Fingerprint a DataFrame while handling PyArrow time32/time64 columns safely."""
    from .engine import dataframe_fingerprint

    if not isinstance(data, pd.DataFrame):
        return dataframe_fingerprint(data, length=length)
    time_cols = []
    pa = None
    for idx, dtype in enumerate(data.dtypes):
        if isinstance(dtype, pd.ArrowDtype):
            if pa is None:
                import pyarrow as pa
            if pa.types.is_time32(dtype.pyarrow_dtype) or pa.types.is_time64(dtype.pyarrow_dtype):
                time_cols.append(idx)
    if not time_cols:
        return dataframe_fingerprint(data, length=length)
    copy = data.copy(deep=False)
    for idx in time_cols:
        series = copy.iloc[:, idx]
        dtype = series.dtype.pyarrow_dtype
        int_type = pa.int32() if pa.types.is_time32(dtype) else pa.int64()
        ints = series.array._pa_array.cast(int_type)
        encoded = pd.Series(pd.array(ints, dtype=pd.ArrowDtype(int_type)), index=series.index)
        copy.iloc[:, idx] = f"{dtype}:" + encoded.astype("string").fillna("<NA>")
    return dataframe_fingerprint(copy, length=length)


def outside_rubric(retained_scores, bounds):
    """Compare before casting to a signed integer or allocating category arrays."""
    low, high = bounds
    scores = pd.to_numeric(retained_scores, errors="coerce").round()
    return not scores.between(low, high).all()


def _nonfinite_id(value):
    if isinstance(value, Decimal):
        return not value.is_finite()
    return isinstance(value, (float, complex, np.floating, np.complexfloating)) and not np.isfinite(value)


def numeric_id_issue(values, other_labels):
    """An excluded blank may have promoted an entire integer ID column to floats."""
    if not len(other_labels) or pd.api.types.infer_dtype(values, skipna=True) in {"string", "bytes"}:
        return ""
    other = set(other_labels)
    for value in values.unique() if pd.api.types.is_numeric_dtype(values) else values:
        if not isinstance(value, (int, float, np.integer, np.floating, Decimal)) or isinstance(value, bool):
            continue
        if _nonfinite_id(value) or value != int(value):
            continue
        label = str(value)
        integer = int(value)
        variants = {str(integer), f"{integer}.0"}
        if integer.bit_length() < 1024 and int(float(integer)) == integer:
            variants.add(str(float(integer)))
        if integer == 0:
            variants.add("-0.0")
        alternatives = (variants - {label}) & other
        if alternatives:
            return (f"Ambiguous numeric IDs {label!r} and {min(alternatives)!r} in {values.name!r} across tables. "
                    "Verify the original assignments and use consistent IDs in both tables.")
    return ""


def validate_rating_values(data, ids, score=None, *, source="input", included=None):
    """Check selected values before ID formatting or numeric score conversion."""
    def reject(col, bad, message, *, retained_only=True):
        if retained_only and included is not None:
            bad = bad & included
        positions = np.flatnonzero(bad)
        if positions.size:
            rows = (positions[:5] + 1).tolist()
            more = f" (first 5 of {positions.size})" if positions.size > len(rows) else ""
            raise ValueError(f"{message} Check column {col!r}, {source} row(s) {rows}{more}.")

    for col in ids:
        values = data[col]
        if values.dtype.kind in "fc":
            # Nullable pandas and Arrow floats can contain both nulls and valid NaNs.
            bad = (~np.isfinite(values) & values.notna()).to_numpy(dtype=bool, na_value=False)
        elif values.dtype.kind == "O":
            labels = values.cat.categories if isinstance(values.dtype, pd.CategoricalDtype) else values
            if pd.api.types.infer_dtype(labels, skipna=True) in {"string", "bytes", "integer", "boolean"}:
                continue
            bad = np.fromiter(map(_nonfinite_id, values), dtype=bool, count=len(values))
            bad &= values.notna().to_numpy()
        else:
            continue
        reject(col, bad, "Numeric IDs must be finite. Verify the original IDs before comparing ratings.")

    if score is not None:
        values = data[score]
        if values.dtype.kind == "c":
            bad = values.notna().to_numpy()
        elif values.dtype.kind == "O":
            bad = np.fromiter((isinstance(v, (complex, np.complexfloating)) for v in values),
                              dtype=bool, count=len(values))
        else:
            bad = None
        if bad is not None:
            reject(score, bad, "Scores must be real integer category codes. Complex scores are unsupported.")
        if not pd.api.types.is_numeric_dtype(values) and not temporal_score(values.dtype):
            # Older fits silently dropped unparseable scores. Check excluded rows too.
            bad = (values.notna() & pd.to_numeric(values, errors="coerce").isna()).to_numpy(dtype=bool, copy=True)
            if bad.any():
                bad[bad] = values.iloc[bad].map(lambda v: bool(str(v).strip())).to_numpy(dtype=bool)
                reject(score, bad, "Non-numeric score. Use numeric category codes or explicitly mark missing scores.",
                       retained_only=False)


# Generated by build_response_data_audit after copying the selected input columns.
_AUDIT_FIELDS = {
    "InputRow", "OriginalIndex", "ScoreNumeric", "PersonMissing", "ScoreMissingOrNonNumeric",
    "ScoreFractional", "ScoreNonFinite", "FacetMissing", "IncludedInLikelihood",
    "LikelihoodAction", "MissingColumns", "ExclusionReason",
}


def rating_frame(data, score, ids):
    """Use row positions for fitting. The project retains the original index and dtypes."""
    conflicts = [col for col in (*ids, score) if col in _AUDIT_FIELDS]
    if conflicts:
        raise ValueError(f"Rename the selected columns {names(conflicts)}. These names are reserved for the row audit.")
    validate_rating_values(data, ids, score)
    dtype = data[score].dtype
    if temporal_score(dtype):
        raise ValueError("Scores must be integer category codes. Convert dates or durations explicitly.")
    boolean = pd.api.types.is_bool_dtype(dtype)
    multi = isinstance(data.index, pd.MultiIndex)
    if not boolean and not multi and data.index.name is None:
        return data
    frame = data.copy(deep=False)
    if multi:
        frame.index = pd.Index([str(label) for label in data.index])
    elif data.index.name is not None:
        frame.index = data.index.rename(None)
    if boolean:
        frame[score] = data[score].astype("Int64").array
    return frame


# Observation diagnostics, score-file fields, and facet aggregation keys.
_REPORT_FIELDS = {
    "PersonMeasure", "Observed", "Expected", "Var", "FourthCentralMoment", "Residual",
    "StdResidual", "StdSq", "FitBoundaryProxy", "PrObserved", "ItemEntropy", "ItemVarLogP",
    "ItemLogPScoreCov", "ScoreInformation", "ObservedScoreDerivative", "MostLikely", "MaxProb",
    "Level", "MinScore", "MaxScore", "TotalCountAll", "TotalScore", "TotalCount",
    "WeightdScore", "WeightdCount", "ObservedAverage",
}


def report_field_conflicts(facets, bounds):
    def probability_field(name):
        if not isinstance(name, str) or not re.fullmatch(r"P_(?:0|-?[1-9][0-9]*)", name):
            return False
        if bounds is None:
            return True
        lo, hi = bounds
        return len(name) <= 2 + max(len(str(lo)), len(str(hi))) and lo <= int(name[2:]) <= hi

    return [f for f in facets if f in _REPORT_FIELDS or probability_field(f)]


def names(values):
    """Quote names, including trailing spaces, without printing a whole roster."""
    shown = list(islice(values, 6))
    labels = ", ".join(repr(x) for x in shown)
    return labels + (", …" if len(values) > len(shown) else "")


def column_issue(columns, person, facets, score, bounds=None):
    """Return the same selection error for check_design() and fit()."""
    if not columns.is_unique:
        repeated = names(columns[columns.duplicated()].unique())
        return f"Duplicate column names ({repeated}).", f"列名が重複しています（{repeated}）。"
    if isinstance(facets, str) and len(facets) > 1:
        return (f"Use facets=[{facets!r}] for a single column.",
                f"1列を指定する場合は facets=[{facets!r}] と書きます。")
    if not facets or person is None or score is None:
        return ("Specify person, score and at least one facet.",
                "対象者列、得点列、少なくとも1つの相を指定してください。")
    selected = [person, *facets, score]
    missing = [c for c in selected if c not in columns]
    if missing:
        noun = "column" if len(missing) == 1 else "columns"
        return (f"Unknown {noun} {names(missing)}. Available columns are {names(columns)}.",
                f"列 {names(missing)} が見つかりません。データの列名は {names(columns)} です。")
    if len(set(selected)) != len(selected):
        return ("Use separate columns for person, each facet and score.",
                "対象者、各相、得点にはそれぞれ別の列を指定してください。")
    if conflicts := [f for f in facets if f in _PARAMETER_FIELDS]:
        return (f"Rename the selected facets {names(conflicts)}. These names identify model parameters.",
                f"選択した相 {names(conflicts)} はモデルのパラメータ名と重複しています。列名を変更してください。")
    if conflicts := report_field_conflicts(facets, bounds):
        return (f"Rename the selected facet columns {names(conflicts)}. These names are reserved for reports.",
                f"選択した相の列 {names(conflicts)} は出力に使う名前です。列名を変更してください。")
    return None
