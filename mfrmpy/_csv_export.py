"""Publish a generation of qualified tables and atomically replace its CSV manifest."""
from contextlib import contextmanager
import hashlib
import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd

from . import __version__
from ._core import basic_analysis, drift, exports, project
from ._core.table_selection import table_kind


@contextmanager
def _manifest_lock(directory):
    # OS locks are released if a writer exits, including on Windows.
    with (directory / ".mfrmpy-export.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _previous_export(manifest):
    if not manifest.exists():
        return []
    try:
        previous = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError:
        # Earlier empty exports wrote a single line ending and owned no tables.
        if manifest.read_bytes() in (b"\n", b"\r\n"):
            return []
        raise
    required = {"AnalysisID", "TableIndex", "File", "Title", "Rows", "RunQualificationState"}
    if not required.issubset(previous):
        raise ValueError(f"{manifest} already exists and is not an mfrmpy export manifest")
    managed = []
    for record in previous.to_dict("records"):
        relative = Path(record["File"])
        index = int(record["TableIndex"])
        slug = exports.safe_export_name(record["Title"], default=f"table_{index}", max_len=64)
        if relative.name != f"{index:02d}_{slug}.csv" or relative.is_absolute():
            continue
        if len(relative.parts) > 1 and (len(relative.parts) != 2 or not relative.parts[0].startswith("mfrmpy-tables-")):
            continue
        path = manifest.parent / relative
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            continue
        if "SHA256" in record:
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["SHA256"]:
                continue
        else:
            # 0.2.0 wrote flat tables without digests. Verify their provenance.
            try:
                table = pd.read_csv(path, dtype=str, usecols=["AnalysisID", "Table"], keep_default_na=False)
            except (ValueError, UnicodeError):
                continue
            if (len(table) != int(record["Rows"]) or not table.AnalysisID.eq(record["AnalysisID"]).all()
                    or not table.Table.eq(record["Title"]).all()):
                continue
        managed.append(path)
    return managed


def _table_has_interval(title, frame):
    """Report whether any row actually presents an interval in this table."""
    if title.startswith("G/D: "):
        return any(frame[col].eq("approximate_normal_delta").any()
                   for col in ("G_interval_status", "Phi_interval_status") if col in frame)
    if title.startswith("Specified intervals:"):
        return "Interval" in frame and frame["Use"].eq("Approximate").any()
    if "CIEligible" in frame:
        return bool(frame["CIEligible"].eq(True).any())
    bounds = ("ScaledLower", "ScaledUpper") if table_kind(title) == "rescaled" else ("Lower", "Upper")
    if all(col in frame for col in bounds):
        numeric = frame[list(bounds)].apply(pd.to_numeric, errors="coerce")
        return bool(numeric.notna().all(axis=1).any())
    return False


def write_csv(analysis, directory, qualified_tables):
    if not qualified_tables:
        return []
    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    analysis_id = str(analysis.get("analysis_id", ""))
    has_mfrm = "result" in analysis
    current_snap = basic_analysis.qualification_snapshot(analysis["result"]) if has_mfrm else {}
    saved_snap = analysis.get("qualification_at_save") if isinstance(analysis.get("qualification_at_save"), dict) else {}

    # mkdtemp returns an absolute path on Python 3.12+ even for a relative directory.
    generation_name = Path(tempfile.mkdtemp(prefix="mfrmpy-tables-", dir=out_dir)).name
    generation = out_dir / generation_name
    try:
        manifest_rows: list[dict[str, object]] = []
        written_paths: list[Path] = [out_dir / "00_manifest.csv"]
        for idx, (title, frame, note) in enumerate(qualified_tables, start=1):
            slug = exports.safe_export_name(title, default=f"table_{idx}", max_len=64)
            filename = f"{idx:02d}_{slug}.csv"
            target = generation / filename
            out_frame = frame.copy()
            provenance = {"AnalysisID": analysis_id, "ContentFingerprint": analysis["content_fingerprint"],
                          "Table": title, "Note": note}
            for name, value in provenance.items():
                if name not in out_frame:
                    out_frame[name] = value
            payload = out_frame.to_csv(index=False).encode("utf-8")
            project.write_bytes_atomic(target, payload)
            written_paths.append(target)
            has_interval = _table_has_interval(title, frame)
            if "bayes_analysis" in analysis:
                basis = "posterior_equal_tailed" if has_interval else ""
                state = "bayes_" + analysis["bayes_analysis"]["status"]
            elif title == drift.TITLE:
                basis, state = "conditional_posterior", "posterior_smoothing"
            else:
                basis = (analysis.get("gd_analysis", {}).get("result", {}).get(
                    "coefficient_intervals", {}).get("method", "not_requested") if title.startswith("G/D: ") else "")
                state = "" if has_mfrm else "gd_observed_scores"
            manifest_rows.append({
                "AnalysisID": analysis_id,
                "TableIndex": idx,
                "File": target.relative_to(out_dir).as_posix(),
                "SHA256": hashlib.sha256(payload).hexdigest(),
                "ContentFingerprint": analysis["content_fingerprint"],
                "PackageVersion": __version__,
                "RatingSelection": analysis.get("rating_selection") or "",
                "NoncenterFacet": (analysis["result"]["config"].get("noncenter_facet") or "Person") if has_mfrm else "",
                "Title": title,
                "Rows": int(len(frame)),
                "SupportsFormalInference": False,
                "CoverageQualified": False,
                "CIEligible": has_interval,
                "IntervalBasis": basis,
                "RunQualificationState": str(current_snap.get("run_state", state)),
                "FormalHoldReason": str(current_snap.get("calibration_hold_reason", "")),
                "ScreeningBlockReason": str(current_snap.get("screening_block_reason", "")),
                "SavedHoldReason": str(saved_snap.get("calibration_hold_reason", "")),
                "SavedHoldMessage": str(saved_snap.get("calibration_hold_message", "")),
                "Note": note,
            })

        manifest_df = pd.DataFrame(manifest_rows)
        with _manifest_lock(out_dir):
            previous = _previous_export(written_paths[0])
            project.write_bytes_atomic(written_paths[0], manifest_df.to_csv(index=False).encode("utf-8"))
    except Exception:
        for path in generation.iterdir():
            path.unlink()
        generation.rmdir()
        raise

    for path in previous:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            warnings.warn(f"Previous export table retained: {exc}", stacklevel=2)
    for directory in {p.parent for p in previous if p.parent != out_dir}:
        try:
            directory.rmdir()
        except OSError:
            pass  # Retain any user files added to that directory.
    return written_paths
