"""Reader-specific steps, concealment, allocation and direct numerical checks."""
from itertools import combinations, product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._step_ties import _cycle
from mfrmpy._reader_experiment import _moments, _shuffle


def test_enumerate_six_cell_tables_and_allocation_weights():
    # For each individual total choose one of two cells and retain both margins.
    choices = [[(0,2),(1,1)], [(0,3),(2,1)], [(1,3),(2,2)]]
    for m in [1,2,3]:
        counts = {}
        for marks in product(*(choices*m)):
            x,y = zip(*marks)
            key = (tuple(sorted(x)),tuple(sorted(y)))
            grid = np.zeros((4,4),int)
            np.add.at(grid,(x,y),1)
            counts.setdefault(key,[]).append(grid)
        for outcomes in counts.values():
            size,observed,expected = _cycle(outcomes[0])
            assert size == len({z.tobytes() for z in outcomes})
            assert observed == np.trace(outcomes[0])
            assert expected == pytest.approx(np.mean([np.trace(z) for z in outcomes]))


def test_step_windows_are_reader_and_task_specific():
    d = pd.DataFrame(dict(ID=range(6), Reader=list("AAABBB"), Task=1,
                          X=[0,1,2,0,1,2],Y=[3,1,2,2,3,1]))
    def run(frame,low=0,high=3):
        return mf.check_reader_step_ties(frame,person="ID",task="Task",rater="Reader",
                                         criteria=("X","Y"),rating_min=low,rating_max=high)
    out = run(d)["windows"]
    np.testing.assert_allclose(out.Excess.dropna(),[1.,-1.])
    assert out.Excess.isna().sum()==2
    assert run(d.assign(Task=d.ID))["reason"]=="no_informative_windows"
    assert run(d.assign(Y=d.Y.clip(upper=2)),high=2)["reason"]=="need_four_categories"
    shifted = run(d.assign(X=d.X-1,Y=d.Y-1).sample(frac=1,random_state=3),-1,2)["windows"]
    pd.testing.assert_frame_equal(out.assign(Lowest=-1),shifted)
    for broken in (pd.concat([d,d]),d.assign(X=np.nan),d.assign(Reader=""),d.assign(X=4)):
        with pytest.raises(ValueError):
            run(broken)


def inputs(n=16):
    roster = pd.DataFrame(dict(ID=np.repeat(np.arange(n),2), Reader=np.tile(["R","S"],n)))
    plan = mf.plan_scoring_experiment(roster, person="ID", rater="Reader", seed=66)
    a,b = np.random.default_rng(166).normal(size=(2,len(plan)))
    x,y = (a>0).astype(int),(b>0).astype(int)
    locked = plan.drop(columns="Display").assign(X=x, RawX=a, LockedAt=1)
    sheet = mf.prepare_second_criterion(locked.sample(frac=1,random_state=10),person="ID",rater="Reader",
        planned_assignments=plan,first_grade="X",first_signal="RawX",rating_min=0,rating_max=1)
    assert list(sheet)==["ID","Reader","Rubric","Display","DisplayedGrade"]
    assert sheet.DisplayedGrade.isna().equals(plan.Display.eq("hidden"))
    show = plan.Display.eq("shown")
    np.testing.assert_array_equal(sheet.loc[show,"DisplayedGrade"],x[show])
    data = sheet.assign(X=x,RawX=a,Y=y,RawY=b,DisplayAt=2,FinishedAt=3)
    cal = pd.DataFrame(product(["R","S"],["original","revised"],[0,1]),columns=["Reader","Rubric","X"])
    cal = cal.assign(ID=-1-cal.index,Y=cal.X,RawX=cal.X-.5,RawY=cal.X-.5,Display="hidden")
    return dict(data=data,person="ID",rater="Reader",planned_assignments=plan,criteria=("X","Y"),
                signals=("RawX","RawY"),locked=locked,calibration=cal,
                rating_min=0,rating_max=1,seed=45,permutations=99,design="randomized")


def test_two_stage_design_and_invariance():
    opts = inputs(19)
    a = mf.compare_reader_experiment(**opts)
    assert sorted(a["arms"].Works)==[4,5,5,5]
    assert a["arms"].YIncompatible.eq(0).all()
    assert a["threshold_changes"].Revised.eq("unresolved").all()
    c = a["contrasts"]
    assert len(c)==20 and c.P.notna().sum()==16 and c.HolmP.notna().sum()==16
    assert c.SE.notna().all()
    for key in ("data","calibration","locked","planned_assignments"):
        d = opts[key].replace({"Reader":{"R":"zz","S":"aa"}})
        opts[key] = d if key=="planned_assignments" else d.sample(frac=1,random_state=1)
    pd.testing.assert_frame_equal(mf.compare_reader_experiment(**opts)["contrasts"], c)
    opts["design"]="unknown"
    out = mf.compare_reader_experiment(**opts)
    assert out["use"]=="descriptive"
    assert out["contrasts"][["SE","P","HolmP"]].isna().all().all()
    small = mf.compare_reader_experiment(**inputs(8))["contrasts"]
    assert small[small.Quantity=="half_covariance"].SE.isna().all()


def test_conversion_bounds_and_joint_conflict():
    a = inputs()
    d = a["data"]
    pair = d.index[(d.Reader=="R") & (d.Rubric=="original") & (d.Display=="shown")][:2]
    d.loc[pair,["RawY","Y"]] = [[.15,0],[-.2,1]]
    out = mf.compare_reader_experiment(**a)
    assert out["arms"].YIncompatible.sum()==0
    row = out["thresholds"].query("Reader=='R' and Rubric=='original' and Criterion=='Y'").iloc[0]
    assert not row.ShownCompatible and not row.CombinedCompatible and row.HiddenCompatible
    d.loc[pair,["RawY","Y"]] = [[.5,0],[-.5,1]]
    assert mf.compare_reader_experiment(**a)["arms"].YIncompatible.sum()==.25
    a = inputs()
    cal=a["calibration"]
    cal.loc[cal.Rubric=="revised","RawX"]+=1.
    change=mf.compare_reader_experiment(**a)["threshold_changes"]
    assert change.loc[change.Criterion=="X","Revised"].eq("higher").all()


@pytest.mark.parametrize("fault",["missing","leak","early","change","stale","overlap","repeat","rubric",
                                  "other","grade","nan","invalid_cal","switch","clock","same_column"])
def test_protocol_violations(fault):
    a = inputs()
    d,l,c = a["data"],a["locked"],a["calibration"]
    if fault=="missing":a["data"]=d.iloc[1:]
    if fault=="leak":l["Display"]=d.Display
    if fault=="early":l.loc[0,"LockedAt"]=2
    if fault=="change":d.loc[0,"RawX"]+=1.
    if fault=="stale":d.loc[d.Display=="shown","DisplayedGrade"]=1-d.X
    if fault=="overlap":c.loc[0,"ID"]=0
    if fault=="repeat":a["locked"]=pd.concat([l,l[:1]])
    if fault=="rubric":l.loc[0,"Rubric"]="wrong"
    if fault=="other":d.loc[d.Display=="hidden","DisplayedGrade"]=1
    if fault=="grade":d["Y"]=.1
    if fault=="nan":d["RawY"]=np.inf
    if fault=="invalid_cal":c["RawY"]=-c.RawY
    if fault=="switch":d["Display"]="shown"
    if fault=="clock":d["FinishedAt"]=1.
    if fault=="same_column":a["signals"]=("X","RawY")
    with pytest.raises(ValueError):
        mf.compare_reader_experiment(**a)


def test_reassignments_and_delete_one_standard_errors():
    z = np.random.default_rng(7).normal(size=(7,5))
    def point(t):
        return np.r_[np.cov(t[:,:2].T)[0,1]/2,t[:,2:].mean(0)]
    p,v = _moments(z)
    jack = np.stack([point(np.delete(z,i,axis=0)) for i in range(7)])
    np.testing.assert_allclose(v, jack.var(axis=0)*6)
    np.testing.assert_allclose(p,point(z))
    choices = list(combinations(range(7),3))
    class Exact:
        def permuted(self,a,axis):
            return np.array([list(u)+sorted(set(range(7))-set(u)) for u in choices])
    calculated = _shuffle(z,3,len(choices),Exact())
    expected = np.stack([point(z[list(u)])-point(np.delete(z,u,axis=0)) for u in choices])
    np.testing.assert_allclose(calculated,expected,atol=1.e-13)


def test_plan_size_and_private_index():
    a = inputs(8)
    plan = a["planned_assignments"]
    with pytest.raises(ValueError, match="eight"):
        mf.plan_scoring_experiment(plan.iloc[:-2], person="ID", rater="Reader", seed=66)
    sheet = mf.prepare_second_criterion(
        a["locked"], planned_assignments=plan.set_index(a["locked"].RawX), person="ID",
        rater="Reader", first_grade="X", first_signal="RawX", rating_min=0, rating_max=1)
    assert sheet.index.equals(pd.RangeIndex(len(plan))) and sheet.index.name is None


def test_fixed_reader_pair_weights():
    a, b = inputs(16), inputs(11)
    expected = sum(len(s["data"])*mf.compare_reader_experiment(**s)["contrasts"].Estimate
                   for s in (a,b))/54
    for key in ("data","planned_assignments","locked","calibration"):
        second = b[key].replace({"Reader":{"R":"U","S":"V"}})
        second["ID"] += 100
        a[key] = pd.concat([a[key],second])
    actual = mf.compare_reader_experiment(**a)
    np.testing.assert_allclose(actual["contrasts"].Estimate, expected, atol=1e-14)


@pytest.mark.parametrize("float_plan", [True, False])
def test_reject_ambiguous_calibration_people(float_plan):
    options = inputs()
    if float_plan:
        for key in ("data", "locked", "planned_assignments"):
            options[key]["ID"] = options[key].ID.astype(float)
    calibration = options["calibration"]
    calibration["ID"] = np.arange(len(calibration), dtype=int if float_plan else float)
    with pytest.raises(ValueError, match="Ambiguous numeric IDs"):
        mf.compare_reader_experiment(**options)
    calibration["ID"] = -1-calibration.ID
    assert mf.compare_reader_experiment(**options)["use"] == "screening_only"


def test_read_experiment_round_trip_and_concealment(tmp_path):
    options = inputs()
    for key in ("data", "locked", "planned_assignments", "calibration"):
        file = tmp_path / (key + ".csv")
        options[key].to_csv(file, index=False)
        options[key] = mf.read_ratings(file)
    frame = options["data"]
    hidden = frame.Display.eq("hidden")
    assert frame.loc[hidden, "DisplayedGrade"].eq("").all()
    actual = mf.compare_reader_experiment(**options)
    pd.testing.assert_frame_equal(actual["contrasts"], mf.compare_reader_experiment(**inputs())["contrasts"])
    for mask, value in [(hidden, "0"), (hidden, "NA"), (~hidden, "")]:
        changed = frame.copy()
        changed.loc[mask, "DisplayedGrade"] = value
        with pytest.raises(ValueError):
            mf.compare_reader_experiment(**dict(options, data=changed))
