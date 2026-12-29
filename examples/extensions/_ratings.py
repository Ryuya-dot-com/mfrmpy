import pandas as pd
# Two readings on one script in scripts.py, two separate performances in spread.py.
rows = []
for p in range(12):
    for t in range(3):
        for a in range(2):
            r = (p + t + a) % 4
            grade = int(p >= 4) + int(p >= 8)
            if (p*7 + t*3 + r) % 5 == 0:
                grade += 1 if r < 2 else -1
            rows.append((f"P{p}", f"P{p}-{t}", f"T{t}", f"R{r}", min(2, max(0, grade))))
data = pd.DataFrame(rows, columns=["Student", "Script", "Task", "Rater", "Score"])
design = dict(person="Student", design="Rater + Task", score="Score", rating_min=0,
              rating_max=2, random=["Rater", "Task"], selection="planned")
hierarchy = {"performance": "Script", "rater": "Rater", "spread": "common"}


def fit_example(rows, settings, **options):
    import mfrmpy as mf
    from _report import save, show

    check = mf.check_design(rows, **settings)
    show(check["summary"])
    if not check["ok"]:
        return None
    # One preplanned retry for a sampling hold. Retain both attempts.
    for stage, control in [("initial", {"seed": 120}),
                           ("retry", {"seed": 120, "tune": 2000, "target_accept": .95})]:
        fit = mf.fit(rows, **settings, method="Bayes", control=control, **options)
        result = save(fit, stage)
        diagnostics = result.tables("sampling")[0][1]
        show(diagnostics)
        if diagnostics.iloc[0].Status == "sampled":
            show(result.tables("variance")[0][1])
            return result
    show("Stop. Both sampling attempts were withheld.")
