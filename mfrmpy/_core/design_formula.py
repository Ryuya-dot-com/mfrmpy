"""Formula-style facet design specification for the public MFRM workflow.

A design string such as ``"Rater + Task + Rater:Group"`` (an optional
leading ``"~"`` is accepted) is a thin specification layer over the facet
selection and the in-model facet interaction arguments; it adds no
estimation machinery of its own. The grammar mirrors mfrmr's
``fit_mfrm(formula = ...)``: one-sided, ``+`` between terms, and two-way
``:`` interactions only. The translation in ``desktop_analysis`` resolves
main effects to ``facet_cols``, interactions to ``facet_interactions``
(fitted inside the JMLE model), and a facet that appears only inside an
interaction to ``dummy_facets`` (its main effect fixed at zero), exactly
like mfrmr's formula. Because in-model interactions are JMLE-only in this
phase, a design naming an interaction under MML is rejected with a
pointer to the separate fixed-SD MML joint interaction fit
(``joint_settings``) instead of silently rerouting the term.
"""
from __future__ import annotations

_FORBIDDEN_NAME_CHARS = set("+*:~(),")


def _check_name(name: str, term: str) -> None:
    if not name:
        raise ValueError(f"design term {term!r} contains a blank facet name")
    if name in {"0", "1", "-1"}:
        raise ValueError(f"design term {term!r} is an intercept term; facet designs have no intercept")
    if "." in name:
        raise ValueError(f"design term {term!r} contains '.'; name each facet explicitly")
    bad = sorted(set(name) & _FORBIDDEN_NAME_CHARS)
    if bad:
        raise ValueError(f"design term {term!r} contains unsupported character {bad[0]!r}; only facet names, '+' and ':' are supported")


def parse_design(design) -> dict:
    """Parse a design string into facets, interactions and dummy facets.

    Returns a JSON-safe record with the original ``source`` string, the
    main-effect ``facets`` in written order, ``interactions`` as facet
    pairs, ``dummy_facets`` (facets appearing only inside an interaction),
    and ``facet_cols`` with every named facet in first-appearance order.
    """
    if not isinstance(design, str) or not design.strip():
        raise ValueError("design must be a nonblank string such as 'Rater + Task + Rater:Group'")
    text = design.strip()
    if "~" in text:
        lhs, _, rhs = text.partition("~")
        if lhs.strip() or "~" in rhs or not rhs.strip():
            raise ValueError("design must be a one-sided formula such as '~ Rater + Task'; a response side is not supported")
        text = rhs.strip()

    facets: list[str] = []
    interactions: list[list[str]] = []
    facet_cols: list[str] = []
    seen_mains: set[str] = set()
    seen_pairs: set[frozenset] = set()

    def note(name: str) -> None:
        if name not in facet_cols:
            facet_cols.append(name)

    for raw_term in text.split("+"):
        term = raw_term.strip()
        if not term:
            raise ValueError(f"design contains an empty term: {design!r}")
        if term == ".":
            raise ValueError("design term '.' is not supported; name each facet explicitly")
        if "*" in term:
            raise ValueError(f"design term {term!r} uses '*'; write the main effects and the ':' interaction explicitly")
        if "(" in term or ")" in term:
            raise ValueError(f"design term {term!r} looks like a function call; only facet names, '+' and ':' are supported")
        if ":" in term:
            parts = [part.strip() for part in term.split(":")]
            if len(parts) != 2:
                raise ValueError(f"design term {term!r} is not a two-way interaction; only two-way ':' interactions are supported")
            facet_a, facet_b = parts
            _check_name(facet_a, term)
            _check_name(facet_b, term)
            if facet_a == facet_b:
                raise ValueError(f"design term {term!r} is a self-interaction; an interaction needs two distinct facets")
            pair = frozenset((facet_a, facet_b))
            if pair in seen_pairs:
                raise ValueError(f"design term {term!r} duplicates an earlier interaction")
            seen_pairs.add(pair)
            interactions.append([facet_a, facet_b])
            note(facet_a)
            note(facet_b)
        else:
            _check_name(term, term)
            if term in seen_mains:
                raise ValueError(f"design term {term!r} duplicates an earlier main effect")
            seen_mains.add(term)
            facets.append(term)
            note(term)

    dummy_facets = [name for name in facet_cols if name not in seen_mains]
    return dict(source=design, facets=facets, interactions=interactions,
                dummy_facets=dummy_facets, facet_cols=facet_cols)
