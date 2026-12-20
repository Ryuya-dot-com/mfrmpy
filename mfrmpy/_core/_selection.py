"""Short diagnostics for column names and fitted labels."""
from itertools import islice


def names(values):
    """Quote names, including trailing spaces, without printing a whole roster."""
    shown = list(islice(values, 6))
    labels = ", ".join(repr(x) for x in shown)
    return labels + (", …" if len(values) > len(shown) else "")


def column_issue(columns, person, facets, score):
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
    return None
