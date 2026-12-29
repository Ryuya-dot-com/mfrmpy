"""How does a shared script link panels if delivery can change the content?"""
from pathlib import Path

import pandas as pd
from peer_design import peer_specification
from _report import show

roster = pd.read_csv(Path(__file__).with_name("peer_ratings.csv")).drop(columns="Score")
c3 = roster.query("Speaker == 'C3' and Item == 'Content' and Rater == 'A1'")
for varying in (False, True):
    design, settings = peer_specification(vary_content=varying)
    result = design.compare_assignments(
        roster, {"repeat_A1": c3, "invite_A2": c3.assign(Rater="A2")},
        differences=[("A2", "A1"), ("B2", "A1"), ("A3", "A1")], **settings,
    )
    show("Alternative assumption: content can vary by performance" if varying else
         "Alternative assumption: content is identical for performances of a script",
         result["summary"][["scenario", "first_rater", "second_rater", "status", "newly_estimable"]])
    if varying:
        show(result["evidence"].xs(("invite_A2", "A2", "A1"), level=[0, 1, 2]).reset_index())
show("Both scenarios concern the same planned roster. Read each pair separately. Audit the observed scores after collection. No severity estimate or precision yet.")
