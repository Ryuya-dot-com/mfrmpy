"""Regression cases for the public analysis path, including archived projects."""
from itertools import product

import numpy as np
import pandas as pd
import pytest

import mfrmpy as mf
from mfrmpy._core import contrast_intervals, engine, jmle_boundary, project


BINARY = dict(person="Work", score="Score", rating_min=0, rating_max=1)
EXAMPLE = dict(person="Person", score="Score", rating_min=0, rating_max=5)


def restore(fit, tmp_path, *, include_extra_data=False):
    path = tmp_path / "review.mfrm"
    fit.save(path, include_extra_data=include_extra_data)
    return mf.load_project(path)


class TestInteraction:
    @staticmethod
    def fit(separated, *, works=24, **options):
        # All works are interior. Only A:X can improve indefinitely.
        rows = [(str(i), r, t, int((separated and r == "A" and t == "X") or
                                  ((i % 2 == 0) != (t == "Y"))))
                for i in range(works) for r in "AB" for t in "XY"]
        data = pd.DataFrame(rows, columns=["Work", "Rater", "Task", "Score"])
        return mf.fit(data, **BINARY, design="Rater + Task + Rater:Task",
                      method="JMLE", outputs="measures", **options)

    def test_all_interior_two_work_patterns(self):
        # The saturated 2 x 2 design gives one location per cell. A unanimous
        # cell can improve on its own. Otherwise the works are complementary,
        # and the two directions of wins force every allowed change to tie.
        result = self.fit(False, works=2)["result"]
        prep, cfg = result["prep"], result["config"]
        data = prep["data"].sort_values(["Person", "Rater", "Task"])
        interior = [row for row in product((0, 1), repeat=4) if 0 < sum(row) < 4]
        for x, y in product(interior, repeat=2):
            unanimous = any(a == b for a, b in zip(x, y))
            reason = jmle_boundary.separation_reason(dict(prep, data=data.assign(Score=x+y)), cfg)
            assert reason == (jmle_boundary.SEPARATION if unanimous else ""), (x, y)

    @pytest.mark.parametrize("tol", [1e-6, 1e-11])
    def test_separation(self, tol, tmp_path):
        fit = self.fit(True, reltol=tol)
        assert fit["result"]["identifiability"]["status"] == "eta_identified"
        assert not fit["result"]["facet_boundary"].RequiresReview.any()
        assert fit["qualification_at_save"]["run_state"] == "jmle_separation"
        # rc3 stored an empty result even though it skipped interaction checks.
        fit["result"]["config"]["jmle_separation_reason"] = ""
        fit["analysis_id"] = engine.build_result_analysis_identity(fit["result"]).analysis_id
        fit["content_fingerprint"] = project.content_fingerprint(fit)
        saved = restore(fit, tmp_path)
        measures = saved.tables("measures")[0][1]
        assert measures.CIUse.eq("withheld").all()
        assert measures.Estimate.eq("").all()
        _, cells, note = saved.tables("interactions")[0]
        assert cells.Estimate.isna().all()
        assert "Score separation" in note
        assert saved.tables("steps")[0][1].CIUse.eq("withheld").all()
        assert saved.tables("fair_average")[0][1][["FairM", "FairZ"]].isna().all().all()
        profile = saved.category_design(levels=dict(Rater="A", Task="X"), theta=0)
        assert profile["withheld_reason"] == "stat.jmle.no_finite_structural_mle"
        assert project.content_fingerprint(saved) == fit["content_fingerprint"]

    @pytest.mark.parametrize("separated", [False, True])
    def test_multiple_interactions_pcm(self, separated):
        # Only a cell in the second (non-square) interaction is extreme.
        rows = [(str(i), r, t, g, 2 if separated and (t, g) == ("X", "E") else (i+j+k+l) % 3)
                for i in range(24) for j, r in enumerate("AB") for k, t in enumerate("XY")
                for l, g in enumerate("EFG")]
        data = pd.DataFrame(rows, columns=["Work", "Rater", "Task", "Group", "Score"])
        fit = mf.fit(data, person="Work", score="Score", rating_min=0, rating_max=2,
                     design="Rater + Task + Group + Rater:Task + Task:Group", method="JMLE",
                     model="PCM", step_facet="Task", outputs="measures")
        assert fit["result"]["identifiability"]["status"] == "eta_identified"
        assert fit.tables("interactions")[0][1].Estimate.isna().eq(separated).all()
        assert fit.tables("measures")[0][1].CIUse.eq("withheld" if separated else "screening_only").all()

    def test_finite(self):
        fit = self.fit(False)
        assert fit.tables("interactions")[0][1].Estimate.notna().all()
        assert fit.tables("measures")[0][1].CIUse.eq("screening_only").all()


class TestAssignment:
    @pytest.mark.parametrize("column", ["Work", "Rater"])
    def test_numeric_ids_across_plan_and_actual(self, column):
        data = pd.DataFrame(dict(Work=[1, 1, 2, 2], Rater=[3, 4, 3, 4], Score=[0, 1, 1, 0]))
        plan = data.copy()
        plan[column] = plan[column].astype(float)
        options = dict(**BINARY, facets=["Rater"], rater="Rater", difference=("3", "4"))
        with pytest.raises(ValueError, match="Ambiguous numeric IDs"):
            mf.check_rater_contrast(data, planned_assignments=plan, **options)
        plan[column] = plan[column].astype("Int64")
        check = mf.check_rater_contrast(data, planned_assignments=plan, **options)
        assert check["plan"]["observed_planned_cells"] == 4
        plan["Work"] = ["001", "001", "002", "002"]
        assert mf.check_rater_contrast(data, planned_assignments=plan, **options)["plan"]["observed_planned_cells"] == 0

    @pytest.mark.parametrize("categories", [2, 4, 101])
    def test_fractional_loadings_and_free_work_locations(self, categories):
        q = pd.DataFrame({"ability": [.09, 1.]}, index=pd.Index(["i", "j"], name="Item"))
        index = pd.MultiIndex.from_product([q.index, range(categories)], names=["Item", "Score"])
        design = mf.RatingDesign(q_matrix=q, a_matrix=pd.DataFrame(
            {"step": np.tile(np.arange(categories), 2)}, index=index))
        data = pd.DataFrame(dict(Work=["w", "v", "w"], Item=["i", "j", "j"], Score=[0, 1, None]))
        args = dict(person="Work", weights={"step": 1})
        # Each work absorbs its own step shift. Only the planned third row
        # measures the same work at two different loadings.
        for sample in (data, data.iloc[::-1]):
            assert design.check_contrast(sample, **args)["estimable"]
            assert not design.check_contrast(sample, score="Score", **args)["estimable"]

    @pytest.mark.parametrize("loading", [.1, 1.])
    def test_one_shared_rating_is_required(self, loading):
        q = pd.DataFrame({"ability": [loading]}, index=pd.Index(["i"], name="Item"))
        index = pd.MultiIndex.from_product([q.index, range(4)], names=["Item", "Score"])
        design = mf.RatingDesign(q_matrix=q, a_matrix=pd.DataFrame({"step": range(4)}, index=index))
        rows = pd.DataFrame(dict(Work=["w", "v"], Rater=["A", "B"], Item="i", Score=[1, 2]))
        extra = rows.iloc[[0]].assign(Rater="B")
        pair = ("A", "B")
        args = dict(person="Work", rater="Rater", units={"ability": "Work"})
        plan = design.compare_assignments(rows, {"repeat": rows, "link": extra}, differences=[pair], **args)
        assert plan["summary"].estimable.tolist() == [False, False, True]
        assert plan["summary"].n_evidence_rows.tolist() == [0, 0, 2]
        assert plan["summary"].newly_estimable.tolist() == [False, False, True]
        for available, expected in ((False, "assumption_dependent"), (True, "observed")):
            data = pd.concat([rows, extra if available else extra.assign(Score=None)])
            model = design.rater_model(data, score="Score", **args)
            assert model.contrast(pair).report()["location_support"] == expected

    def test_shared_works_can_still_confound_the_group_difference(self):
        rows = pd.DataFrame([("u", "A", "X", "i"), ("u", "A", "Y", "j"),
                             ("v", "B", "X", "i"), ("v", "B", "Y", "i")],
                            columns=["Work", "School", "Rater", "Task"])
        # The unplanned Y rating in B links that pair. In A, task and
        # rater still change together until Y scores task i on work u.
        planned = pd.concat([rows.iloc[:3], rows.iloc[[1]].assign(Task="i"),
                             rows.iloc[[0]].assign(Work="w")])
        args = dict(**BINARY, facets=["Rater", "School", "Task"], rater="Rater", difference=("X", "Y"),
                    group="School", group_difference=("A", "B"))
        data = rows.assign(Score=[0, 1, 1, 0])
        result = mf.check_rater_contrast(data, **args, planned_assignments=planned)
        assert [g["kind"] for g in result["overlap"]] == ["direct", "direct"]
        assert result["status"] == "unsupported"
        plan = result["plan"]
        assert not plan["planned_observation_estimable"] and plan["completed_observation_estimable"]
        assert plan["unplanned"] == [rows.iloc[-1].to_dict()]
        assert [m["restores_contrast"] for m in plan["missing"]] == [True, False]
        for missing in plan["missing"]:
            completed = pd.concat([data, pd.DataFrame([dict(missing["assignment"], Score=1)])])
            check = mf.check_rater_contrast(completed, **args)
            assert check["observation_estimable"] is missing["restores_contrast"]

    def test_many_steps_cannot_link_two_groups(self):
        # No work is shared. Every adjacent category has the same Q loading.
        q = pd.DataFrame({"ability": [.1]}, index=pd.Index(["i"], name="Item"))
        index = pd.MultiIndex.from_product([q.index, range(1001)], names=["Item", "Score"])
        design = mf.RatingDesign(q_matrix=q, a_matrix=pd.DataFrame({"step": range(1001)}, index=index))
        rows = pd.DataFrame(dict(Work=list("abcd"), School=list("AABB"), Item="i",
                                 Rater=list("XYXY"), Score=[1, 2, 1, 2]))
        pair = ("X", "Y")
        args = dict(person="Work", group="School", rater="Rater", units={"ability": "Work"})
        plan = design.compare_assignments(rows, {}, differences=[pair], group_difference=("B", "A"), **args)
        assert not plan["summary"].estimable.item()
        model = design.rater_model(rows, score="Score", **args)
        report = model.group_scale(reference="A").report("B", difference=pair).set_index("target")
        assert not report.at["population_mean_difference", "finite_unit_mean_estimable"]
        assert report.at["relative_severity_difference", "support"] == "assumption_dependent"

    @staticmethod
    def fit(hits, linked=False):
        # Change only the scores of singly rated works. The shared ratings stay fixed.
        rows = [(str(i), r, t, (i // 2 + int(r == "A")) % 2 if i < 40 else int(i < 40 + hits))
                for i in range(80)
                for r, t in ([("A", "X"), ("B", "Y")] if i < 40 else [("A", "Y")])]
        if linked:
            rows += [(str(i), "A", "Y", i % 2) for i in range(40)]
        data = pd.DataFrame(rows, columns=["Work", "Rater", "Task", "Score"])
        pair = dict(facet="Rater", difference=("A", "B"))
        named = dict(facet="Rater", contrasts={"gap": {"A": 1, "B": -1}})
        return mf.fit(data, **BINARY, facets=["Rater", "Task"], method="MML",
                      quad_points="adaptive", interval_requests=[pair, named])

    def test_small_assignments_against_dense_rank(self):
        # Independent dense design, including work, rater and task indicators.
        levels = dict(Person=list("pq"), Rater=list("AB"), Task=list("XY"))
        cfg = dict(method="MML", facet_names=["Rater", "Task"], facet_signs={"Rater": -1, "Task": -1})
        request = dict(facet="Rater", difference=["A", "B"])
        target = [0, 0, 1, -1, 0, 0]
        cells = list(product("AB", "XY"))
        counts = {"observed": 0, "population_dependent": 0}
        for masks in product(range(1, 16), repeat=2):
            rows = [(w, r, t) for w, mask in zip("pq", masks)
                    for j, (r, t) in enumerate(cells) if mask & (1 << j)]
            matrix = np.array([[int(v == label) for v, labels in zip(row, levels.values())
                                for label in labels] for row in rows])
            if not matrix.sum(axis=0).all():
                continue
            rank = np.linalg.matrix_rank
            if rank(matrix[:, 2:]) != rank(np.vstack([matrix[:, 2:], target[2:]])):
                continue  # Even a common location would not identify this comparison.
            observed = rank(matrix) == rank(np.vstack([matrix, target]))
            prep = dict(data=pd.DataFrame(rows, columns=list(levels)), levels=levels)
            table = pd.DataFrame([dict(Target="A − B", CIEligible=True)])
            contrast_intervals.assignment_support(dict(config=cfg, prep=prep), request, table)
            status = table.AssignmentSupport.item()
            assert status == ("observed" if observed else "population_dependent"), masks
            counts[status] += 1
        assert counts == {"observed": 161, "population_dependent": 18}

    def test_population_dependence(self, tmp_path):
        estimates = []
        for hits in (10, 30):
            fit = restore(self.fit(hits), tmp_path)
            assert "common population" in str(fit)
            assert "common population" in fit.summary().set_index("Field").Value.IntervalCaution
            tables = fit.tables("interval")
            assert len(tables) == 2
            for _, table, note in tables:
                assert table.iloc[-1].AssignmentSupport == "population_dependent"
                assert table.iloc[-1].CIEligible
                assert "common population" in note
            _, *files = fit.export(tmp_path / "tables", format="csv", kind="interval")
            assert len(files) == 2
            for path in files:
                assert pd.read_csv(path).AssignmentSupport.iloc[-1] == "population_dependent"
            estimates.append(tables[0][1].iloc[-1].Estimate)
        assert estimates[0] * estimates[1] < 0

    def test_linked(self):
        fit = self.fit(20, linked=True)
        assert "common population" not in str(fit)
        assert all(t.iloc[-1].AssignmentSupport == "observed" for _, t, _ in fit.tables("interval"))

    @pytest.mark.figures
    def test_plot(self):
        fig = self.fit(10).plot("interval", index=0)
        assert any("common population" in label.get_text() for label in fig.axes[0].get_yticklabels())


class TestGroupDifference:
    @pytest.mark.parametrize("column,value", [("Rater", np.nan), ("School", np.inf)])
    def test_nonfinite_source_id_in_new_and_saved_group_comparisons(self, column, value, tmp_path):
        data = pd.DataFrame([(w, w[0], r, (i+j) % 2)
                             for i, w in enumerate(["A1", "A2", "B1", "B2"])
                             for j, r in enumerate("XY")], columns=["Work", "School", "Rater", "Score"])
        cols = dict(rater="Rater", group="School", cell_facet="Cell")
        numeric = np.where(data[column] == data[column].iat[0], value, 2.)
        data[column] = pd.arrays.FloatingArray(numeric, np.zeros(len(data), bool))
        with pytest.raises(ValueError, match=f"finite.*{column}"):
            mf.prepare_rater_dff_data(data, **cols)
        literal = data.copy()
        literal[column] = [str(v) for v in numeric]
        prepared = mf.prepare_rater_dff_data(literal, **cols)
        fit = mf.fit(prepared, **BINARY, facets=["Cell"], method="MML", noncenter_facet="Cell")
        result = fit.with_rater_dff(**cols, difference=tuple(literal.Rater.unique()),
                                    group_difference=tuple(literal.School.unique()))
        assert restore(result, tmp_path).tables("rater_dff")
        result["input_data"][column] = data[column]
        result["content_fingerprint"] = project.content_fingerprint(result)
        with pytest.warns(UserWarning, match=f"finite.*{column}.*refit"):
            old = restore(result, tmp_path)
        with pytest.raises(project.ProjectError, match="refit"):
            old.export(tmp_path / "invalid", format="csv", kind="rater_dff")

    def test_index_names_cannot_hide_the_missing_link(self, tmp_path):
        plan = pd.DataFrame([(w, w[0], r) for w in ("A1", "A2", "B1", "B2") for r in "XY"],
                            columns=["Work", "School", "Rater"])
        data = plan.assign(Score=[0, 1, 1, 0, 0, None, None, 1])
        data.index = pd.MultiIndex.from_tuples([(0, 0, 0)] * len(data), names=["Group", "Work", "Rater"])
        pair = dict(rater="Rater", group="School", difference=("X", "Y"), group_difference=("B", "A"),
                    planned_assignments=plan)
        audit = mf.check_rater_contrast(data, **BINARY, facets=["School", "Rater"], **pair)
        assert audit["status"] == "common_location_only"
        assert [e["restores_contrast"] for e in audit["plan"]["missing"]] == [True, True]
        prepared = mf.prepare_rater_dff_data(data, rater="Rater", group="School", cell_facet="Cell")
        fit = mf.fit(prepared, **BINARY, facets=["Cell"], method="MML", noncenter_facet="Cell")
        result = restore(fit.with_rater_dff(**pair, cell_facet="Cell"), tmp_path, include_extra_data=True)
        assert result["input_data"].index.equals(data.index)
        assert result["rater_dff"]["audit"]["plan"] == audit["plan"]
        tables = {title: frame for title, frame, _ in result.tables("rater_dff")}
        row = tables["Prespecified group DFF contrast"].iloc[0]
        assert row.Status == "withheld" and row.AssignmentSupport == audit["status"]
        counts = tables["Group DFF category use"]
        assert counts.Ratings.sum() == 6
        assert counts.groupby("Group").PairSharedWorks.first().to_dict() == {"A": 2, "B": 0}
        assert tables["Group DFF assignment coverage"].RestoringCells.sum() == 2

        # A legacy status alone cannot replace the two within-group paths.
        audit = result["rater_dff"]["audit"]
        for supported in (False, True):
            audit.update(status="observed", observation_estimable=supported)
            result["rater_dff"].update(important_difference=-.5, interval_level=.9)
            if supported:
                audit.pop("plan")  # A restoration result also implies a failed design check.
            result["content_fingerprint"] = project.content_fingerprint(result)
            (table,) = restore(result, tmp_path, include_extra_data=True).tables("rater_dff")
            row = table[1].iloc[0]
            assert row.Status == "withheld" and row.AssignmentSupport == "unverified"
            assert row[["Estimate", "SE", "Lower", "Upper", "WaldP", "IncludesZero",
                        "IncludesImportantDifference"]].isna().all()
            assert row.RequestedIntervalLevel == .9 and row.ImportantDifference == -.5
            if not supported:
                with pytest.raises(ValueError, match="Resupply"):
                    result.with_rater_dff(**dict(pair, planned_assignments=None), cell_facet="Cell")

    def test_named_is_not_a_level_request(self, tmp_path):
        data = mf.load_example()
        data["School"] = data.Person.isin(data.Person.unique()[:15]).map({True: "A", False: "B"})
        columns = dict(rater="Rater", group="School", cell_facet="SchoolRater")
        data = mf.prepare_rater_dff_data(data, **columns)
        fit = mf.fit(data, **EXAMPLE, facets=["Task", "Criterion", "SchoolRater"],
                     method="MML", noncenter_facet="SchoolRater", quad_points="adaptive", reltol=1e-12)
        levels = dict(facet="SchoolRater")
        named = dict(**levels, contrasts={"gap": {
            '["R1", "A"]': 1, '["R2", "A"]': -1, '["R1", "B"]': -1, '["R2", "B"]': 1}})

        def compare(*requests):
            result = fit.diagnose(outputs=[], interval_requests=list(requests)).with_rater_dff(
                **columns, difference=("R1", "R2"), group_difference=("A", "B"), interval_level=.95)
            return restore(result, tmp_path).tables("rater_dff")[0][1].iloc[0]

        reference = compare(levels)
        assert reference.Status == "model_approximation"
        point = compare(named)
        assert point.Status == "point_only"
        assert point.Estimate == reference.Estimate and pd.isna(point.SE)
        assert "level" in point.Reason
        for requests in ((named, levels), (levels, named)):
            assert compare(*requests).equals(reference)


    def test_reverse_either_order_and_verify_shared_work_ids(self, tmp_path, monkeypatch):
        data = mf.load_example()
        data["School"] = np.where(data.Person.isin(data.Person.unique()[:15]), "A", "B")
        cols = dict(rater="Rater", group="School", cell_facet="Cell")
        data = mf.prepare_rater_dff_data(data, **cols)
        fit = mf.fit(data, **EXAMPLE, facets=["Task", "Criterion", "Cell"],
                     method="MML", noncenter_facet="Cell", quad_points="adaptive", reltol=1e-12,
                     interval_requests=[dict(facet="Cell", level=.90)])
        monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
        points = dict(zip(fit["result"]["config"]["facet_levels"]["Cell"],
                          fit["result"]["params"]["facets"]["Cell"], strict=True))
        expected = (points['["R1", "A"]'] - points['["R2", "A"]']
                    - points['["R1", "B"]'] + points['["R2", "B"]'])
        for r, g in product((1, -1), repeat=2):
            sign = r*g
            a = fit.with_rater_dff(**cols, difference=("R1", "R2")[::r], group_difference=("A", "B")[::g],
                                   important_difference=sign*.5, interval_level=.90, min_ratings=10000)
            row = restore(a, tmp_path).tables("rater_dff")[0][1].iloc[0]
            if (r, g) == (1, 1):
                ref = row
            assert row.Status == "model_approximation" and not row.SupportsFormalInference
            assert row.Estimate == pytest.approx(sign*expected)
            assert row.ImportantDifference == sign*.5
            assert row.IncludesImportantDifference == ref.IncludesImportantDifference
            np.testing.assert_allclose([row.Lower, row.Upper], sorted([sign*ref.Lower, sign*ref.Upper]))
            np.testing.assert_allclose([row.SE, row.WaldP, row.CI_Level], [ref.SE, ref.WaldP, .90])
        a["rater_dff"]["audit"]["overlap"][0]["path"][0]["persons"][0] = "unknown"
        a["content_fingerprint"] = project.content_fingerprint(a)
        (table,) = restore(a, tmp_path).tables("rater_dff")
        assert table[1].AssignmentSupport.item() == "unverified" and table[1].Estimate.isna().all()


class TestConditionalBias:
    pair = dict(facet_a="Rater", facet_b="Task")

    @staticmethod
    def fit(**kwargs):
        return mf.fit(mf.load_example(), **EXAMPLE, facets=["Rater", "Task", "Criterion"],
                      bias_requests=[TestConditionalBias.pair], **kwargs)

    @pytest.mark.figures
    def test_separated_bias_figures_retain_pair_and_reason(self, tmp_path):
        requests = [self.pair, dict(facet_a="Person", facet_b="Task")]
        analysis = restore(TestInteraction.fit(True, bias_requests=requests), tmp_path)
        title, _, note = analysis.tables("bias")[1]
        assert title == "Bias: Person × Task" and "Score separation" in note
        for kind, opts in [("bias", {}), ("bias", dict(view="heatmap")), ("bias_ranked", {})]:
            fig = analysis.plot(kind, index=1, **opts)
            assert fig._mfrm_caption["title"].startswith("Person × Task")
            assert "Score separation" in fig._mfrm_caption["notes"][0]
            assert "Score separation" in fig.axes[0].texts[0].get_text()
            assert not any(ax.images or ax.lines or ax.collections for ax in fig.axes)
            fig.clear()

    def test_latest_pair_only(self, tmp_path, monkeypatch):
        base = self.fit()
        original = base.tables("bias")[0][1]
        monkeypatch.setattr(engine, "mfrm_estimate", lambda *a, **k: pytest.fail("unexpected refit"))
        other = dict(facet_a="Task", facet_b="Criterion")
        bounded = dict(self.pair, max_abs=.01)
        a = base.diagnose(outputs=[], bias_requests=[other, bounded])
        assert [t for t, _, _ in a.tables("bias")] == ["Bias: Task × Criterion", "Bias: Rater × Task"]
        assert a.tables("bias")[1][1].Calculation.eq("Search limit reached").any()
        reverse = dict(facet_a="Task", facet_b="Rater")
        with pytest.raises(ValueError, match="once"):
            a.diagnose(outputs=[], bias_requests=[self.pair, reverse])
        b = restore(a.diagnose(outputs=[], bias_requests=[reverse]), tmp_path)
        assert [t for t, _, _ in b.tables("bias")] == ["Bias: Task × Criterion", "Bias: Task × Rater"]
        requests = [entry["settings"] for entry in b["bias_analyses"]]
        assert [(r["facet_a"], r["facet_b"]) for r in requests] == [("Task", "Criterion"), ("Task", "Rater")]
        pd.testing.assert_frame_equal(original, base.tables("bias")[0][1])
        assert len(a.tables("bias")) == 2

    @pytest.mark.figures
    def test_latest_pair_in_report_settings(self, tmp_path):
        from mfrmpy._core.desktop_outputs import request_settings

        updated = self.fit().diagnose(outputs=[], bias_requests=[
            dict(facet_a="Task", facet_b="Criterion"), dict(facet_a="Task", facet_b="Rater")])
        saved = restore(updated, tmp_path)
        requests = request_settings(saved)["bias_requests"]
        assert [(r["facet_a"], r["facet_b"]) for r in requests] == [("Task", "Criterion"), ("Task", "Rater")]

    @pytest.mark.figures
    @pytest.mark.parametrize("method", ["JMLE", "MML"])
    def test_withheld_estimate_across_outputs(self, method, tmp_path, monkeypatch):
        from mfrmpy._core import bias_analysis, numerical_qualification
        def unexpected(*args, **kwargs):
            pytest.fail("unexpected optimization or numerical review")

        if method == "JMLE":
            monkeypatch.setattr(bias_analysis, "_fit_conditional_bias_cell", unexpected)
            fit = self.fit(maxit=1, reltol=1e-12)
            reason, message = "stat.estimation.optimizer_termination_unverified", "optimizer termination"
        else:
            fit = self.fit(method="MML", quad_points="adaptive", reltol=1e-12)
            assert fit.tables("bias")[0][1].Use.eq("screening_only").all()
            del fit["result"]["numerical_review"]
            fit["content_fingerprint"] = project.content_fingerprint(fit)
            reason, message = numerical_qualification.REASON, "posterior-score review"
        monkeypatch.setattr(engine, "mfrm_estimate", unexpected)
        monkeypatch.setattr(numerical_qualification, "compute", unexpected)
        a = restore(fit, tmp_path)
        _, table, note = a.tables("bias")[0]
        assert table.Ratings.sum() == len(mf.load_example()) and table.ObsScore.ne("").all()
        assert table.Use.eq("withheld").all() and table.StatusReason.eq(reason).all()
        assert not table.SupportsFormalInference.any() and message in note
        fields = ["ExpScore", "ObsExpAvg", "BiasSize", "SE", "Z", "LR_ChiSq", "LR_Prob"]
        assert table[fields].eq("").all().all()
        _, csv = a.export(tmp_path / "csv", kind="bias", format="csv")
        assert pd.read_csv(csv, keep_default_na=False)[fields].eq("").all().all()
        for kind, options in [("bias", {}), ("bias", dict(view="heatmap")), ("bias_ranked", {})]:
            fig = a.plot(kind, presentation="explained", **options)
            assert all("Gaps:" not in label.get_text() for label in fig.texts)
            ax = fig.axes[0]
            assert not (ax.images or ax.collections or ax.lines)
            assert message in " ".join(" ".join(t.get_text().split()) for t in ax.texts)
        assert project.content_fingerprint(a) == fit["content_fingerprint"]

    @pytest.mark.figures
    def test_roundoff_has_no_displayed_direction(self, tmp_path):
        data = pd.DataFrame([dict(Person=f"{p:03d}", Rater=f"R{r}", Task=f"T{t}", Score=(p + 2*r + t) % 3)
                             for p, r, t in product(range(30), range(3), range(2))])
        fit = mf.fit(data, person="Person", score="Score", facets=["Rater", "Task"], method="MML",
                     rating_min=0, rating_max=2, quad_points=61, reltol=1e-12, bias_requests=[self.pair])
        a = restore(fit, tmp_path)
        values = a["bias_analyses"][0]["result"]["table"]["Bias Size"].to_numpy()
        assert np.max(np.abs(values)) < .0005
        fig = a.plot("bias")
        assert len(fig.axes) == 2
        for ax in fig.axes:
            lo, hi = ax.get_xlim()
            assert lo <= -.005 and hi >= .005
            assert [t.get_text() for t in ax.texts] == ["0.000"]*3
        ranked = a.plot("bias_ranked").axes[0]
        assert ranked.get_legend_handles_labels()[1] == ["Rounds to 0.000"]
        np.testing.assert_array_equal(ranked.collections[0].get_offsets()[:, 0], np.sort(values))
        heatmap = a.plot("bias", view="heatmap").axes[0]
        assert [t.get_text() for t in heatmap.texts] == ["0.00"]*6
        assert project.content_fingerprint(a) == fit["content_fingerprint"]

    def test_distinct_levels_with_same_display_text(self):
        from mfrmpy._core import bias_analysis as bias
        obs = pd.DataFrame({"Person": ["P1", "P2"], "A": ["B:C", "other"], "A:B": ["else", "C"]})
        subsets = bias.calc_subsets(obs, list(obs))
        assert subsets["summary"].Observations.tolist() == [1, 1]
        assert subsets["nodes"].Node.nunique() == 6
        obs["Person"] = "P1"
        assert bias.calc_subsets(obs, list(obs))["summary"].Observations.tolist() == [2]

    def test_legacy_reference_and_sparse_failed_cells(self):
        from mfrmpy._core import bias_analysis as bias
        table = pd.DataFrame({"FacetA": "Rater", "FacetB": "Task", "FacetA_Level": list("ABCD"),
                              "FacetB_Level": "X", "ObsN": [1, 10, 10, 10], "Bias Size": [np.nan, 0, .1, .2],
                              "Cell Status": ["solver_failed", "interior", "interior", "interior"],
                              "Reference Status": "unit_weight_conditional_lr_candidate",
                              "LR ChiSq": 2., "LR Prob.": [np.nan, .04, .01, .01], "S.E.": .3})
        legacy = bias.bias_screening_table({"Rater × Task": dict(table=table)})
        assert legacy[["Z", "LR_ChiSq", "LR_Prob"]].eq("").all().all()
        table["Primary P Method"] = "unit_weight_conditional_lr_v1"
        screen = bias.build_dff_bias_screening_table(table, min_n=5).set_index("FacetA_Level", drop=False)
        assert screen.loc["A", "Direction"] == "Unavailable"
        assert screen.loc["B", "Direction"] == "No signed departure"
        assert screen.FamilySize.eq(4).all()
        np.testing.assert_allclose(screen.loc[list("ABCD"), "p_holm"], [np.nan, .08, .04, .04])
        np.testing.assert_allclose(screen.loc[list("ABCD"), "p_bh"], [np.nan, .04*4/3, .02, .02])
        counts = bias.summarize_dff_bias_screening(screen.loc[["A"]]).set_index("Metric").Value
        assert counts["Sparse cells"] == 1 and counts["Strongest flagged cell"] == "none"


class TestColumnNames:
    @pytest.mark.parametrize("name", ["Expected", "Level", "StdResidual", "P_0", "TotalCount"])
    def test_reserved_facet(self, name):
        data = mf.load_example().rename(columns={"Rater": name})
        columns = dict(**EXAMPLE, facets=[name, "Task", "Criterion"])
        check = mf.check_design(data, **columns)
        assert not check["ok"] and name in check["summary"] and name in check["summary_ja"]
        with pytest.raises(ValueError, match=name):
            mf.fit(data, **columns)

    def test_legacy_conflict(self, monkeypatch, tmp_path):
        from mfrmpy._core import _selection

        data = mf.load_example().rename(columns={"Rater": "Expected"})
        with monkeypatch.context() as patch:
            patch.setattr(_selection, "_REPORT_FIELDS", set())
            fit = mf.fit(data, **EXAMPLE, facets=["Expected", "Task", "Criterion"])
            fit.save(tmp_path / "legacy.mfrm")
        with pytest.warns(UserWarning, match="Expected"):
            saved = mf.load_project(tmp_path / "legacy.mfrm")
        assert "Refit required" in str(saved)
        with pytest.raises(project.ProjectError, match="Rename and refit"):
            saved.tables("fair_average")

    def test_unselected_and_score_columns(self):
        data = mf.load_example().rename(columns={"Score": "Expected"}).assign(Level="unused")
        fit = mf.fit(data, **dict(EXAMPLE, score="Expected"), facets=["Rater", "Task", "Criterion"],
                     outputs="measures")
        table = fit.tables("fair_average")[0][1]
        means = table.loc[table.Facet.eq("Rater")].set_index("Level").ObservedAverage
        np.testing.assert_allclose(means.astype(float), data.groupby("Rater").Expected.mean().loc[means.index],
                                   atol=.0005)


class TestPrecision:
    def test_fixed_sd_named_does_not_release_person_precision(self, tmp_path):
        # This grid stabilizes the structural target before all posterior SDs.
        fit = mf.fit(mf.load_example(), **EXAMPLE, facets=["Rater", "Task", "Criterion"],
                     outputs="measures", method="MML", noncenter_facet="Person", mml_engine="Direct", quad_points=113,
                     reltol=1e-11, interval_requests=[
                         dict(facet="Rater", contrasts={"gap": {"R1": 1, "R2": -1}})])
        saved = restore(fit, tmp_path)
        checks = saved["result"]["numerical_review"]["checks"]
        assert [c["check"] for c in checks if not c["passed"]] == ["posterior_sd_change"]
        _, table, note = saved.tables("interval")[0]
        assert table.CIEligible.item() and not table.CoverageQualified.item()
        assert saved.summary().set_index("Field").Value.RequestedIntervals == "1 exploratory"
        assert "posterior" in note
        measures = saved.tables("measures")[0][1]
        persons = measures.loc[measures.Facet.eq("Person")]
        assert len(persons) and persons.ModelSE.eq("").all() and persons.CIUse.eq("withheld").all()


class TestInput:
    columns = dict(**BINARY, facets=["Rater"])
    pair = dict(rater="Rater", difference=("A", "B"))

    @staticmethod
    def panel():
        return pd.DataFrame({"Work": list("aabbccddeeff"), "Rater": list("AB"*6),
                             "Score": [0, 1, 1, 0]*3})

    @staticmethod
    def bridge():
        return pd.DataFrame(dict(Work=[1., 1., 2., 2., 3., 3., 4., 4., np.nan, np.nan],
                                 Rater=list("ABABCDCDBC"), Score=[0, 2, 2, 0, 0, 2, 2, 0, 1, 1]))

    @pytest.mark.parametrize("kind", ["Float32", "Float64", "arrow", "inf", "mixed", "category"])
    def test_nonfinite_ids_do_not_link_unrelated_ratings(self, kind, monkeypatch):
        import pyarrow as pa

        data = self.bridge()
        values = data.Work.to_numpy()
        if kind in ("Float32", "Float64"):
            data["Work"] = pd.arrays.FloatingArray(values.astype(kind.lower()), np.zeros(len(data), bool))
        elif kind == "arrow":
            data["Work"] = pd.arrays.ArrowExtensionArray(pa.array(values, from_pandas=False))
        else:
            data["Work"] = data.Work.fillna(-np.inf)
            if kind == "mixed":
                data["Work"] = data.Work.astype(object)
                data.loc[0, "Work"] = "Other"
            if kind == "category":
                data["Work"] = data.Work.astype("category")
        data.index = [102] * len(data)
        columns = dict(self.columns, rating_max=2)
        pair = dict(rater="Rater", difference=("C", "B"))
        monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected fit"))
        check = mf.check_design(data, **columns)
        assert not check["ok"] and check["status"] == "invalid_input"
        assert "Work" in check["summary"] and "[9, 10]" in check["summary"]
        for method in ("JMLE", "MML"):
            with pytest.raises(ValueError, match=r"Work.*\[9, 10\]"):
                mf.fit(data, **columns, method=method)
        with pytest.raises(ValueError, match=r"Work.*\[9, 10\]"):
            mf.check_rater_contrast(data, **columns, **pair)
        with pytest.raises(ValueError, match=r"Work.*planned assignment.*\[9, 10\]"):
            mf.check_rater_contrast(data.iloc[:8], **columns, **pair, planned_assignments=data)

    def test_missing_and_text_ids_have_distinct_meanings(self):
        data = self.bridge()
        columns = dict(self.columns, rating_max=2)
        pair = dict(rater="Rater", difference=("C", "B"))
        for series in (data.Work, data.Work.astype("Float64"), data.Work.astype("double[pyarrow]")):
            absent = data.assign(Work=series)
            assert mf.check_design(absent, **columns)["included_rows"] == 8
            check = mf.check_rater_contrast(absent, **columns, **pair)
            assert not check["observation_estimable"] and check["overlap"][0]["kind"] == "none"
        data["Work"] = data.Work.astype("string").fillna("nan")
        data["Extra"] = np.inf
        check = mf.check_rater_contrast(data, **columns, **pair)
        assert check["included_rows"] == 10 and check["overlap"][0]["kind"] == "direct"
        assert mf.fit(data, **columns)["input_data"].Work.iloc[-1] == "nan"

    @pytest.mark.parametrize("dtype", ["object", "string", "category", "string[pyarrow]"])
    def test_unreadable_scores_never_silently_remove_ratings(self, dtype, monkeypatch):
        data = self.panel().astype({"Score": object})
        data.loc[[1, 3, 5, 7], "Score"] = ["１", "", "NA", None]
        data["Score"] = data.Score.astype(dtype)
        data.index = [9] * len(data)
        check = mf.check_design(data, **self.columns)
        assert not check["ok"] and check["status"] == "invalid_input"
        assert "Score" in check["summary"] and "[2, 6]" in check["summary"]
        monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected fit"))
        for method in ("JMLE", "MML"):
            with pytest.raises(ValueError, match=r"Non-numeric score.*Score.*\[2, 6\]"):
                mf.fit(data, method=method, **self.columns)
        with pytest.raises(ValueError, match="Non-numeric score"):
            mf.check_rater_contrast(data, **self.columns, **self.pair)

    def test_csv_literal_missing_codes_require_an_explicit_choice(self, tmp_path):
        path = tmp_path / "ratings.csv"
        data = self.panel().astype({"Score": object})
        data.loc[[1, 3, 5, 7, 9, 11], "Score"] = "NA"
        data.to_csv(path, index=False)
        raw = pd.read_csv(path, keep_default_na=False)
        with pytest.raises(ValueError, match=r"Score.*first 5 of 6"):
            mf.fit(raw, **self.columns)
        marked = pd.read_csv(path, keep_default_na=False, na_values={"Score": ["NA"]})
        assert mf.check_design(marked, **self.columns)["excluded_rows"] == 6

    def test_blanks_and_explicit_missing_still_excluded(self, tmp_path):
        data = self.panel().astype({"Score": object})
        data.loc[[1, 3, 5, 7], "Score"] = ["1.0", "  ", pd.NA, None]
        assert mf.check_design(data, **self.columns)["excluded_rows"] == 3
        saved = restore(mf.fit(data, **self.columns), tmp_path)
        assert saved.summary().set_index("Field").Value.RetainedRatings == "9"

    def test_legacy_unreadable_score_requires_refit(self, tmp_path, monkeypatch):
        from mfrmpy._core import _selection

        data = self.panel().astype({"Score": object})
        data.loc[1, "Score"] = "１"
        path = tmp_path / "old.mfrm"
        with monkeypatch.context() as patch:
            patch.setattr(_selection, "validate_rating_values", lambda *a, **kw: None)
            patch.setattr(project, "validate_rating_values", lambda *a, **kw: None)
            mf.fit(data, **self.columns).save(path)
        original = path.read_bytes()
        with pytest.warns(UserWarning, match=r"Score.*\[2\].*refit"):
            saved = mf.load_project(path)
        assert "Refit required" in str(saved)
        with pytest.raises(project.ProjectError, match="refit"):
            saved.tables("design")
        assert path.read_bytes() == original

    def test_legacy_false_link_requires_refit(self, tmp_path, monkeypatch):
        from mfrmpy._core import _selection

        data = self.bridge()
        data["Work"] = pd.arrays.FloatingArray(data.Work.to_numpy(), np.zeros(len(data), bool))
        path = tmp_path / "legacy.mfrm"
        with monkeypatch.context() as patch:
            patch.setattr(_selection, "validate_rating_values", lambda *a, **kw: None)
            patch.setattr(project, "validate_rating_values", lambda *a, **kw: None)
            fitted = mf.fit(data, **dict(self.columns, rating_max=2), reltol=1e-11,
                            interval_requests=[dict(facet="Rater", difference=("C", "B"))])
            fitted.save(path)
        before = path.read_bytes()
        monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected refit"))
        with pytest.warns(UserWarning, match=r"Work.*\[9, 10\].*refit"):
            saved = mf.load_project(path)
        assert "Refit required" in str(saved) and "logits" not in str(saved)
        for get in (lambda: saved.tables("intervals"), lambda: saved.diagnose(outputs="measures")):
            with pytest.raises(project.ProjectError, match="refit"):
                get()
        assert path.read_bytes() == before

    @pytest.mark.parametrize("dtype", [complex, object])
    def test_complex_scores_rejected_before_casting(self, dtype):
        data = self.panel()
        data["Score"] = data.Score.astype(dtype)
        data.loc[1, "Score"] = 1j
        check = mf.check_design(data, **self.columns)
        assert check["status"] == "invalid_input" and "Complex" in check["summary"]
        with pytest.raises(ValueError, match="Complex"):
            mf.check_rater_contrast(data, **self.columns, **self.pair)
        with pytest.raises(ValueError, match="Complex"):
            mf.fit(data, **self.columns)

    @pytest.mark.parametrize("name", ["InputRow", "OriginalIndex"])
    def test_selected_columns_cannot_overwrite_audit_positions(self, name):
        data = self.panel()
        data[name] = np.repeat(np.arange(101, 107), 2)
        assert mf.check_design(data, **self.columns)["ok"]
        columns = dict(self.columns, person=name)
        assert name in mf.check_design(data, **columns)["summary"]
        with pytest.raises(ValueError, match=f"Rename.*{name}"):
            mf.fit(data, **columns)
        with pytest.raises(ValueError, match=f"Rename.*{name}"):
            mf.check_rater_contrast(data, **columns, **self.pair)

    @pytest.mark.parametrize("name", ["theta", "steps", "population"])
    def test_parameter_names(self, name, monkeypatch):
        data = self.panel().rename(columns={"Rater": name})
        columns = dict(**BINARY, facets=[name])
        check = mf.check_design(data, **columns)
        assert not check["ok"] and name in check["summary"] and name in check["summary_ja"]
        monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected fit"))
        for method in ("JMLE", "MML"):
            with pytest.raises(ValueError, match=name):
                mf.fit(data, **columns, method=method)

    @pytest.mark.parametrize("index_kind", ["Person", "Rater", "multi"])
    def test_index_and_exclusions(self, tmp_path, index_kind):
        data = self.panel()
        data.loc[1, "Work"] = "  "
        data.loc[4, "Rater"] = None
        data["Score"] = data.Score.astype("Int64")
        data.loc[7, "Score"] = pd.NA
        reference = mf.fit(data, **self.columns, outputs="standard")
        if index_kind == "multi":
            data.index = pd.MultiIndex.from_arrays([list("112233445566"), list("XXYY"*3)],
                                                  names=["Work", "Rater"])
        else:
            data.index = pd.Index(list("112233445566"), name=index_kind)
        original = data.copy()
        for check in (mf.check_design(data, **self.columns),
                      mf.check_rater_contrast(data, **self.columns, **self.pair)):
            assert (check["included_rows"], check["excluded_rows"]) == (9, 3)
        fit = restore(mf.fit(data, **self.columns, outputs="standard"), tmp_path, include_extra_data=True)
        pd.testing.assert_frame_equal(data, original)
        pd.testing.assert_frame_equal(fit["input_data"], original)
        audit = fit["result"]["prep"]["row_audit"]
        assert audit.OriginalIndex.tolist() == list(map(str, original.index))
        assert audit.loc[~audit.IncludedInLikelihood, "InputRow"].tolist() == [2, 5, 8]
        pd.testing.assert_frame_equal(fit.tables("measures")[0][1], reference.tables("measures")[0][1])

    @pytest.mark.parametrize("value", [0, 2., np.nan])
    def test_unused_weight_column(self, value, tmp_path):
        data = self.panel().assign(Weight=value)
        check = mf.check_design(data, **self.columns)
        assert check["ok"] and "Weight" in check["summary"] and "Weight" in check["summary_ja"]
        with pytest.warns(UserWarning, match="Weight"):
            contrast = mf.check_rater_contrast(data, **self.columns, **self.pair)
        assert contrast["included_rows"] == len(data)
        with pytest.warns(UserWarning, match="Weight"):
            fit = mf.fit(data, **self.columns)
        with pytest.warns(UserWarning, match="Weight"):
            saved = restore(fit, tmp_path, include_extra_data=True)
        assert saved["result"]["prep"]["data"].Weight.eq(1).all()
        assert len(saved["result"]["prep"]["data"]) == len(data)

    def test_selected_weight_is_a_score(self):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            data = self.panel().rename(columns={"Score": "Weight"})
            columns = dict(self.columns, score="Weight")
            assert mf.check_design(data, **columns)["ok"]
            assert mf.fit(data, **columns)["result"]["prep"]["data"].Score.tolist() == data.Weight.tolist()
            mf.fit(self.panel().assign(Weight=1.), **self.columns)

    @pytest.mark.parametrize("temporal", [pd.to_datetime, pd.to_timedelta])
    def test_time_values_are_not_ratings(self, temporal):
        data = self.panel()
        data["Score"] = temporal(data.Score, unit="ns")
        check = mf.check_design(data, **self.columns)
        assert not check["ok"] and check["status"] == "invalid_input"
        with pytest.raises(ValueError, match="category codes"):
            mf.fit(data, **self.columns)
        with pytest.raises(ValueError, match="category codes"):
            mf.check_rater_contrast(data, **self.columns, **self.pair)

    def test_boolean_scores(self, tmp_path):
        data = self.panel()
        data["Score"] = data.Score.astype("boolean")
        data.loc[0, "Score"] = pd.NA
        assert mf.check_design(data, **self.columns)["included_rows"] == 11
        assert mf.check_rater_contrast(data, **self.columns, **self.pair)["included_rows"] == 11
        fit = restore(mf.fit(data, **self.columns), tmp_path)
        assert fit["result"]["prep"]["data"].Score.tolist() == data.Score.dropna().astype(int).tolist()
        pd.testing.assert_frame_equal(fit["input_data"], data)

    def test_constraints_and_excluded_anchors(self, tmp_path):
        data = self.panel()
        data.loc[len(data)] = ["omitted", "A", np.nan]
        fixed = [dict(Facet="Work", Level="a", Anchor=-.75)]
        grouped = [dict(Facet="Rater", Level=r, Group="pair", GroupValue=.25) for r in "AB"]
        settings = dict(self.columns, anchors=fixed, group_anchors=grouped)
        assert mf.check_design(data, **settings)["nullity"] == 0
        fit = restore(mf.fit(data, **settings), tmp_path)
        params = fit["result"]["params"]
        assert params["theta"][0] == -.75
        assert np.mean(params["facets"]["Rater"]) == pytest.approx(.25)
        settings["anchors"] = [dict(fixed[0], Level="omitted")]
        assert mf.check_design(data, **settings)["status"] == "anchor_error"
        with pytest.raises(ValueError, match="omitted"):
            mf.fit(data, **settings)

    def test_range_before_integer_conversion(self, monkeypatch):
        data = self.panel()
        data["Score"] = data.Score.astype("uint64")
        data.loc[0, "Score"] = np.iinfo(np.uint64).max
        columns = dict(self.columns, rating_min=-1)
        check = mf.check_design(data, **columns)
        assert check["status"] == "score_out_of_range" and not check["ok"]
        monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected fit"))
        with pytest.raises(ValueError, match="rating range"):
            mf.fit(data, **columns)
        with pytest.raises(ValueError, match="rating range"):
            mf.check_rater_contrast(data, **columns, **self.pair)

    def test_rank_without_declared_scores(self, monkeypatch):
        data = self.panel()
        data["Score"] *= 1_000_000
        prepare = engine.prepare_mfrm_data

        def check_span(data, **kwargs):
            assert data.Score.max() - data.Score.min() == 1
            return prepare(data, **kwargs)

        monkeypatch.setattr(engine, "prepare_mfrm_data", check_span)
        check = mf.check_design(data, person="Work", facets=["Rater"], score="Score")
        assert check["ok"] and check["nullity"] == 0 and check["jmle_calibration"] is None

    def test_interaction_name_collision(self):
        data = mf.load_example().rename(columns={"Criterion": "Rater:Task"})
        with pytest.raises(ValueError, match="Interaction names overlap"):
            mf.fit(data, **EXAMPLE, facets=["Rater", "Task", "Rater:Task"],
                   facet_interactions=[("Rater", "Task")])

    def test_offline_review_matches_near_integer_endpoint(self):
        from mfrmpy._core.desktop_guidance import input_review

        data = self.panel().assign(Weight=0)
        data["Score"] = data.Score.astype(float) + 1e-10
        review = input_review(data, dict(person_col="Work", facet_cols=["Rater"], score_col="Score",
                                         rating_min=0, rating_max=1))
        assert review["included"] == 12
        assert any("Weight" in line for line in review["messages"])


class TestIntervalSummary:
    columns = dict(**EXAMPLE, facets=["Rater", "Task", "Criterion"])
    pair = dict(facet="Rater", difference=("R1", "R2"))

    def test_request_at_fit_time_and_later_diagnosis(self):
        data = mf.load_example()
        fitted = mf.fit(data, **self.columns, interval_requests=[self.pair])
        row = fitted.tables("intervals")[0][1].iloc[-1]
        assert row.Status == "provided" and row.Estimate == pytest.approx(-.633, abs=.001)
        assert not row.SupportsFormalInference
        plain = mf.fit(data, **self.columns)
        added = plain.diagnose(outputs=[], interval_requests=[self.pair])
        assert added["fit_settings"]["reltol"] == plain["fit_settings"]["reltol"] == 1e-6
        later = added.tables("intervals")[0][1].iloc[-1]
        assert later.Status == "provided"
        assert later.Estimate == pytest.approx(row.Estimate, abs=1e-4)
        # Explicit loose gradient stopping still exercises the independent hold.
        loose = mf.fit(data, **self.columns, reltol=.01).diagnose(outputs=[], interval_requests=[self.pair])
        assert "reltol=1e-11" in str(loose)
        assert loose.tables("intervals")[0][1].iloc[-1].Status == "stationarity_unverified"

    @pytest.mark.parametrize("options, expected", [
        ({}, "1 exploratory"),
        ({"reltol": 1e-6}, "1 exploratory"),
        ({"reltol": .01}, "1 withheld"),
        ({"reltol": 1e-11}, "1 exploratory"),
        ({"maxit": 1}, "1 withheld"),
        ({"method": "MML"}, "1 withheld"),
    ])
    def test_requested_pair_and_general_output(self, options, expected, tmp_path, monkeypatch):
        a = mf.fit(mf.load_example(), **self.columns, **options, interval_requests=[self.pair],
                   outputs="measures", umean=50, uscale=10)
        monkeypatch.setattr(engine, "mfrm_estimate", lambda **kw: pytest.fail("Unexpected refit"))
        saved = restore(a, tmp_path)
        pd.testing.assert_frame_equal(a.summary(), saved.summary())
        summary = saved.summary().set_index("Field").Value
        assert summary.index.is_unique
        assert summary.OptimizerTerminated == str("maxit" not in options)
        assert float(summary.RelativeTolerance) == options.get("reltol", 1e-11)
        assert summary.RequestedIntervals == expected
        assert summary.IntervalTarget == "Rater · R1 − R2"
        row = saved.tables("intervals")[0][1].iloc[-1]
        assert bool(row.CIEligible) == (expected == "1 exploratory")
        if row.CIEligible:
            assert "IntervalHoldReason" not in summary and row.Lower < row.Estimate < row.Upper
        else:
            assert summary.IntervalHoldReason and pd.isna(row.SE)
            assert summary.IntervalPointEstimate == ("withheld" if pd.isna(row.Estimate) else "retained")
            if options.get("reltol") == .01:
                assert row.Status == "stationarity_unverified" and "reltol=1e-11" in row.Reason
                assert "convergence" in summary.IntervalHoldReason and "reltol=1e-11" in summary.IntervalHoldReason
        # A joint stationarity hold affects facet intervals and leaves person errors conditional.
        measures = saved.tables("measures")[0][1]
        scaled = saved.tables("rescaled")[0][1]
        assert scaled.CIUse.tolist() == measures.CIUse.tolist()
        cols = ["ScaledSE", "ScaledRealSE", "ScaledLower", "ScaledUpper"]
        if options.get("reltol") == .01:
            persons = measures.Facet.eq("Person")
            assert scaled.loc[persons, cols].ne("").all().all()
            assert scaled.loc[~persons, cols].eq("").all().all()
            assert measures.loc[~persons, "CIUse"].eq("withheld").all()
            assert measures.loc[~persons, "ConditionalSE"].gt(0).all()
        else:
            assert scaled[cols].eq("").eq(summary.ScreeningBlockReason != "none").all().all()
        if summary.ScreeningBlockReason != "none":
            assert saved.tables("fair_average")[0][1][["FairM", "FairZ"]].isna().all().all()

    def test_no_request_and_fixed_contrast(self):
        anchors = [dict(Facet="Rater", Level=label, Anchor=x) for label, x in [("R1", .1), ("R2", -.1)]]
        a = mf.fit(mf.load_example(), **self.columns, anchors=anchors, reltol=1e-11)
        assert "RequestedIntervals" not in a.summary().Field.values
        named = dict(facet="Rater", contrasts={"fixed": {"R1": 1, "R2": -1},
                                                "free": {"R3": 1, "R4": -1}})
        b = a.diagnose(outputs=[], interval_requests=[named])
        summary = b.summary().set_index("Field").Value
        assert summary.RequestedIntervals == "1 exploratory, 1 fixed"
        assert "IntervalHoldReason" not in summary and "IntervalTarget" not in summary
        assert b["computed_outputs"] == []

    def test_levels_and_unavailable_pair(self):
        a = mf.fit(mf.load_example(), **self.columns, method="MML", outputs="standard",
                   interval_requests=[dict(facet="Rater"), dict(facet="Rater", difference=("R1", "missing"))])
        assert a.tables("intervals")[0][1].Use.eq("Withheld").all()
        summary = a.summary().set_index("Field").Value
        assert summary.RequestedIntervals == "5 withheld"
        assert 'tables("intervals")' in summary.IntervalHoldReason
        assert "IntervalTarget" not in summary

    def test_unavailable_level_request(self, monkeypatch):
        from mfrmpy._core import structural_intervals

        def unavailable(*args, **kwargs):
            raise ValueError("Review unavailable")

        monkeypatch.setattr(structural_intervals, "compute_structural_intervals", unavailable)
        a = mf.fit(mf.load_example(), **self.columns, method="MML", interval_requests=[dict(facet="Rater")])
        summary = a.summary().set_index("Field").Value
        assert summary.RequestedIntervals == "4 withheld"
        assert summary.IntervalHoldReason == "Review unavailable"
        assert "IntervalPointEstimate" not in summary


class TestLikelihood:
    @pytest.mark.parametrize("model", ["RSM", "PCM"])
    @pytest.mark.parametrize("method", ["JMLE", "MML"])
    def test_constrained_likelihood_and_derivatives(self, model, method, monkeypatch):
        # Three scores 1,2,3. Use only the source rows in the independent calculation.
        rows = [(str(i), r, t, 1+(i+j+k) % 3) for i in range(8)
                for j, r in enumerate("ABC") for k, t in enumerate("XY")]
        data = pd.DataFrame(rows, columns=["Work", "Rater", "Task", "Score"])
        data.loc[[2, 13, 23], "Score"] = np.nan
        fixed = [dict(Facet="Rater", Level="A", Anchor=.25)]
        grouped = [dict(Facet="Rater", Level=r, Group="pair", GroupValue=-.1) for r in "BC"]
        marginal = method == "MML"
        options = dict(quad_points=17, mml_engine="Direct", population_prior_sd=1.3) if marginal else {}
        result = mf.fit(data, person="Work", facets=["Rater", "Task"], score="Score",
                        rating_min=1, rating_max=3, positive_facets=["Task"],
                        anchors=fixed, group_anchors=grouped, method=method, model=model,
                        step_facet="Task" if model == "PCM" else None, **options)["result"]
        cfg = result["config"]
        idx = engine.build_indices(result["prep"], step_facet=cfg["step_facet"])
        sizes = engine.build_param_sizes(cfg)
        # Evaluate away from the optimum so a spuriously zero gradient fails.
        location_count = 1 if marginal else 8
        point = np.linspace(-.4, .6, location_count + 2 + (2 if model == "PCM" else 1))
        nodes, weights = np.polynomial.hermite.hermgauss(17)
        observed = list(data.dropna().itertuples(index=False, name=None))

        def reference(x):
            # Positive task coding. Fixed A and mean(B,C) replace rater centering.
            b, task = x[location_count:location_count+2]
            raters = {"A": .25, "B": b, "C": -.2-b}
            steps = x[location_count+2:]
            work = np.zeros((8, len(nodes) if marginal else 1))
            for i, r, t, y in observed:
                theta = x[0] + np.sqrt(2)*nodes*np.exp(x[-1]) if marginal else x[int(i)]
                eta = theta - raters[r] + (task if t == "X" else -task)
                first = steps[int(model == "PCM" and t == "Y")]
                # The second step cancels the first. Form adjacent odds directly.
                odds = [1., np.exp(eta-first), np.exp(2*eta)]
                work[int(i)] += np.log(odds[int(y)-1] / sum(odds))
            if marginal:
                return -np.log(np.exp(work) @ (weights/np.sqrt(np.pi))).sum()
            return -work.sum()

        x = np.append(point, np.log(1.3)) if marginal else point
        expected = reference(x)
        derivative = [(reference(x+h) - reference(x-h))/2e-5 for h in np.eye(len(x))*1e-5]
        if marginal:
            quad = engine.gauss_hermite_normal(17, sd=1.3)
            values = []
            for limit in (4_000_000, 1):  # tensor and streaming paths
                monkeypatch.setattr(engine, "_MML_MAX_TENSOR_ELEMENTS", limit)
                values.append(engine.mfrm_loglik_mml_value_grad(
                    point, idx, cfg, sizes, quad, include_log_sigma=True))
        else:
            values = [engine.mfrm_loglik_jmle_value_grad(point, idx, cfg, sizes)]
        for nll, gradient in values:
            np.testing.assert_allclose(nll, expected, rtol=0, atol=1e-11)
            np.testing.assert_allclose(gradient, derivative, rtol=0, atol=1e-7)
