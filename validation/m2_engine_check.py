"""Compare aligned R3 minus R1 intervals. No new calibrations unless --refit is supplied."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import norm

import mfrmpy
from validation.m2_external_conquest import CONTRAST, LABELS, MODEL
from validation.m2_sparse_intervals import DESIGNS, REPLICATES, SETTINGS, TRUTH, fit_result, simulated_ratings

HERE = Path(__file__).parent
EVIDENCE = HERE / "evidence"
FIELDS = ["estimate", "lower", "upper"]
Z = norm.ppf(.975)

# In ConQuest 5.72.3 plain CSV exports have two decimal places. Rescale only
# the exported matrices after estimation. Retain unscaled copies with labels.
COMMAND = MODEL.replace("quit;", """print checked_xsi ! decimals=6,labels=yes;
print checked_estimatecovariances ! decimals=6,labels=yes;
print checked_xsi ! filetype=csv,decimals=9,labels=yes >> x.csv;
print checked_estimatecovariances ! filetype=csv,decimals=9,labels=yes >> v.csv;
compute coef = checked_xsi*1000000;
compute covmat = checked_estimatecovariances*1000000;
print coef ! filetype=csv >> coef.csv;
print covmat ! filetype=csv >> covmat.csv;
quit;""")


def conquest_result(folder, log):
    required = ("ConQuest version: 5.72.3 ", "No. of records in file=240\n", "No. of cases retained=60\n",
                "less than convergence criterion", "End of Program")
    if not all(tag in log for tag in required):
        raise ValueError("Unexpected ConQuest version, retained ratings or convergence status")
    history = pd.read_csv(folder / "history.txt", sep="\t", header=None).iloc[-1]
    if tuple(history.iloc[3:5]) != (0., 1.):
        raise ValueError("Expected a fixed standard normal population")
    x = pd.read_csv(folder / "x.csv", index_col=0)
    v = pd.read_csv(folder / "v.csv", index_col=0)
    if (x.index.str.strip().tolist() != LABELS or v.columns.str.strip().tolist() != LABELS
            or v.index.tolist() != [f"row_{i}" for i in range(1, 8)]):
        raise ValueError("Unexpected coefficient order")
    coef = pd.read_csv(folder / "coef.csv").to_numpy() / 1e6
    cov = pd.read_csv(folder / "covmat.csv").to_numpy() / 1e6
    if (coef.shape != (7, 1) or cov.shape != (7, 7) or not np.isfinite(coef).all()
            or not np.isfinite(cov).all() or not np.allclose(cov, cov.T, rtol=0, atol=1e-8)
            or np.linalg.eigvalsh(cov).min() <= 0):
        raise ValueError("Invalid estimates or covariance")
    # Cross-check the scale and order against the independent six-decimal console rendering.
    for tag, matrix, labels in (("checked_xsi", coef, LABELS),
                                 ("checked_estimatecovariances", cov, list("1234567"))):
        lines = log.split("<" + tag + "\n")[-1].splitlines()[1:8]
        if [row.split(":")[0].strip() for row in lines] != labels:
            raise ValueError("Missing or reordered console rows")
        printed = [[float(z) for z in row.split(":")[1].split()] for row in lines]
        np.testing.assert_allclose(matrix, printed, atol=5.1e-7, rtol=0)
    center = CONTRAST @ coef[:, 0]
    se = np.sqrt(CONTRAST @ cov @ CONTRAST)
    return dict(estimate=center, se=se, lower=center-Z*se, upper=center+Z*se,
                step_warning="Items have different number of steps" in log)


def validate(frame, engines, reps):
    expected = pd.MultiIndex.from_product([engines, DESIGNS, range(1, reps+1)],
                                          names=["engine", "design", "replicate"])
    frame = frame.set_index(expected.names)
    if not frame.index.is_unique or len(frame) != len(expected) or not expected.isin(frame.index).all():
        raise ValueError("Missing or unexpected engine, design or replicate")
    if "reason" in frame and frame.reason.dropna().ne("").any():
        raise ValueError("A failed calibration cannot count as agreement")
    if not np.isfinite(frame[FIELDS + ["se"]]).all().all() or not frame.se.gt(0).all():
        raise ValueError("Missing, infinite or invalid interval")
    for field, sign in (("lower", -1), ("upper", 1)):
        np.testing.assert_allclose(frame[field], frame.estimate + sign*Z*frame.se, rtol=0, atol=1e-10)
    ref = frame.loc[engines[0]].sort_index()

    def covered(values):
        return values.lower.le(TRUTH) & values.upper.ge(TRUTH)

    report = []
    for engine in engines[1:]:
        other = frame.loc[engine].sort_index()
        errors = (other[FIELDS + ["se"]] - ref[FIELDS + ["se"]]).abs().max()
        report.append(dict(engine=engine, pairs=len(ref), estimate=errors.estimate, se=errors.se,
                           endpoint=max(errors.lower, errors.upper),
                           coverage_disagreements=int((covered(ref) != covered(other)).sum())))
    return pd.DataFrame(report)


def archived():
    python = pd.read_csv(EVIDENCE / "m2_sparse_intervals.csv.gz").query("setting == 'tight'").copy()
    python["engine"] = "mfrmpy"
    python["se"] = (python.upper - python.lower) / (2*Z)
    external = pd.read_csv(EVIDENCE / "m2_external_intervals.csv.gz")
    np.testing.assert_allclose(external.estimate, -2*external["rater R1"] - external["rater R2"],
                               atol=1e-10, rtol=0)
    frame = pd.concat([python, external], ignore_index=True)
    result = validate(frame, ["mfrmpy", "TAM", "ConQuest"], REPLICATES)
    covered = frame.lower.le(TRUTH) & frame.upper.ge(TRUTH)
    return result, covered.groupby([frame.design, frame.engine]).sum().unstack()


def refit(binary, output):
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        samples = []
        results = []
        for design, data in simulated_ratings(1, DESIGNS):
            fit = fit_result(data, SETTINGS["tight"])
            if fit.get("reason"):
                raise ValueError(f"{design} withheld: {fit['reason']}")
            results.append(dict(engine=f"mfrmpy {mfrmpy.__version__}", design=design, replicate=1,
                                se=(fit["upper"]-fit["lower"])/(2*Z), **{k: fit[k] for k in FIELDS}))
            rows = data.assign(Person=data.Person.map("P{:03d}".format)).sort_values(["Person", "Item", "Rater"])
            samples.append(rows.assign(design=design, replicate=1))
            folder = root / design
            folder.mkdir()
            rows.to_csv(folder/"ratings.csv", index=False)
            (folder/"mean.txt").write_text("1 1 0.0\n")
            (folder/"covariance.txt").write_text("1 1 1.0\n")
            proc = subprocess.run([str(binary.resolve())], cwd=folder, input=COMMAND, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
            results.append(dict(engine="ConQuest 5.72.3", design=design, replicate=1,
                                **conquest_result(folder, proc.stdout)))
        pd.concat(samples).to_csv(root/"ratings.csv", index=False)
        subprocess.run(["Rscript", "--vanilla", HERE/"m2_external_tam.R", root/"ratings.csv",
                        root/"tam.csv", "1"], check=True)
        tam = pd.read_csv(root/"tam.csv").assign(engine="TAM 4.3.25")
        data = pd.concat([pd.DataFrame(results), tam], ignore_index=True)
        results = validate(data, [results[0]["engine"], "TAM 4.3.25", "ConQuest 5.72.3"], 1)
        print("Maximum absolute differences from mfrmpy (logits)")
        print(results.to_string(index=False, float_format=lambda z: f"{z:.9f}"))
        data[["engine", "design", "replicate", *FIELDS, "se", "step_warning"]].to_csv(output, index=False, mode="x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", type=Path, metavar="CONQUEST", help="Run replicate 1 with ConQuest 5.72.3 and TAM 4.3.25")
    parser.add_argument("--output", type=Path, help="New CSV for the four paired refits")
    args = parser.parse_args()
    if bool(args.refit) != bool(args.output):
        parser.error("Use --refit and --output together")
    if args.refit:
        if args.output.exists():
            parser.error("Choose a new output file")
        refit(args.refit, args.output)
    else:
        differences, counts = archived()
        print("Maximum absolute differences from archived tight fits (logits)")
        print(differences.to_string(index=False, float_format=lambda z: f"{z:.9f}"))
        print("Intervals covering 1.2 logits out of 500")
        print(counts.to_string())

