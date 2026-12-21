"""Short diagnostics for column names and fitted labels."""
from itertools import islice
import re
import warnings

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
    return dtype.kind in "Mm" or isinstance(dtype, pd.PeriodDtype)


def outside_rubric(retained_scores, bounds):
    """Compare before casting to a signed integer or allocating category arrays."""
    low, high = bounds
    scores = pd.to_numeric(retained_scores, errors="coerce").round()
    return not scores.between(low, high).all()


def rating_frame(data, score):
    """Use row positions for fitting. The project retains the original index and dtypes."""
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
