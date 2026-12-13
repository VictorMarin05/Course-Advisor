"""Three-step Erasmus Course Advisor with reviewable extraction and explicit AI modes."""
from __future__ import annotations

import math
import hashlib
import json
from datetime import datetime
from copy import deepcopy
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from advisor import (
    ATTENDANCE_GUIDANCE,
    GeminiAnalysisError,
    _assessment_profile,
    _description_is_assessment_or_workload,
    analyze_courses,
    best_recommendations,
    build_comparison_json,
    combine_course_sources,
    extract_uploaded_document,
    gemini_configured,
    prepare_courses,
    prepare_bulk_candidate_records,
    assessment_component_identity,
    reconcile_assessment_components,
    reconcile_reviewed_course,
)
from models import Preferences

load_dotenv()

# Bump this whenever deterministic parsing, extraction prompts, response models, or
# extraction/merge rules change. A document-level cache must not reuse profiles
# produced by an older academic-evidence pipeline.
EXTRACTION_PIPELINE_VERSION = "2026-12-13-academic-evidence-v3"

st.set_page_config(page_title="Erasmus Course Advisor", page_icon="🎓", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
  [data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none; }
  .stApp { background:#f6f8fb; color:#17283d; }
  .block-container { max-width:1160px; padding-top:1.4rem; padding-bottom:3rem; }
  h1,h2,h3 { letter-spacing:-.02em; color:#142b45; }
  [data-testid="stMetric"] { background:white; border:1px solid #e4eaf1; padding:14px; border-radius:12px; }
  [data-testid="stVerticalBlockBorderWrapper"] { border-color:#e2e8f0; border-radius:14px; background:rgba(255,255,255,.82); }
  .app-header { border-bottom:1px solid #e3e9f0; padding:.2rem 0 1rem; margin-bottom:1.1rem; }
  .brand { font-weight:750; color:#14324f; font-size:1.12rem; }
  .brand-mark { display:inline-block; background:#e5f2ee; color:#17695f; padding:.35rem .55rem; border-radius:9px; margin-right:.45rem; }
  .subtitle { color:#5e6d7f; font-size:1.04rem; margin-top:-.6rem; margin-bottom:1.5rem; }
  .stepper { display:flex; gap:.6rem; margin:.8rem 0 1.7rem; }
  .step { flex:1; padding:.65rem .8rem; border:1px solid #e0e7ef; border-radius:10px; color:#66768a; background:white; font-size:.9rem; }
  .step.active { border-color:#22756d; color:#145c55; background:#eaf5f2; font-weight:700; }
  .step.done { color:#287366; }
  .notice { color:#506278; font-size:.9rem; }
  div.stButton>button[kind="primary"] { background:#176c65; border-color:#176c65; }
  div.stButton>button[kind="primary"]:hover { background:#12564f; border-color:#12564f; }
</style>
""", unsafe_allow_html=True)


def _initial_state() -> None:
    defaults = {
        "step": 1,
        "prefs": {"priority": "Balance equivalence and Erasmus convenience", "assessment": "No preference", "attendance": "No preference", "workload": "Moderate workload", "language": "No preference", "semester": "No preference", "min_ects": 0.0, "preferred_ects": 0.0, "hard_min": False},
        "home_input": {"name": "", "ects_override": 0.0, "manual": "", "upload": None, "upload_rev": 0},
        "candidate_ids": [1], "next_candidate_id": 2,
        "candidate_inputs": {1: {"name": "", "ects_override": 0.0, "manual": "", "upload": None, "upload_rev": 0}},
        "review_home": None, "review_candidates": None, "review_candidate_ids": [], "review_mode": "", "review_warnings": [],
        "gemini_error": None, "gemini_failure_history": [], "results": None, "result_mode": "", "confirm_new": False,
        "gemini_operation": None, "completed_extraction_key": None,
        "completed_comparison_key": None,
        "last_extraction_attempt": None, "fresh_extraction_notice_pending": False,
        "preserved_manual_review": None,
        "bulk_upload_rev": 0, "bulk_imported_hashes": set(), "bulk_import_messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _record_gemini_failure(phase: str, exc: GeminiAnalysisError) -> None:
    """Keep recent safe diagnostics so a manual retry does not erase the first failure."""
    history = list(st.session_state.get("gemini_failure_history") or [])
    history.append({
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "phase": phase,
        "category": exc.category,
        "message": str(exc).split("\nDetails:", 1)[0],
        "diagnostic": exc.diagnostic or str(exc),
    })
    st.session_state.gemini_failure_history = history[-5:]


def _render_gemini_failure_history() -> None:
    """Expose retained diagnostics after retries, including when a later attempt succeeds."""
    history = st.session_state.get("gemini_failure_history") or []
    if not history:
        return
    with st.expander(f"Previous Gemini failed attempts — {len(history)} retained", expanded=False):
        st.caption("A successful retry does not erase the previous failure. These details help diagnose intermittent extraction or comparison errors.")
        for index, failure in enumerate(history, 1):
            st.markdown(f"**{index}. {failure.get('phase', 'Gemini')} · {failure.get('category', 'unknown')}** · {failure.get('time', '')}")
            st.write(failure.get("message", "Gemini request failed."))
            st.code(failure.get("diagnostic", "No diagnostic details were returned."), language="text")


def _invalidate_review(*, preserve_manual_review: bool = False) -> None:
    if not preserve_manual_review:
        st.session_state.preserved_manual_review = None
    st.session_state.review_home = None
    st.session_state.review_candidates = None
    st.session_state.review_candidate_ids = []
    st.session_state.review_mode = ""
    st.session_state.review_warnings = []
    st.session_state.results = None
    st.session_state.result_mode = ""
    st.session_state.completed_extraction_key = None
    st.session_state.completed_comparison_key = None
    # Keep the canonical review state keys initialized. They are read by the
    # rendering and comparison guards later in this script; deleting them here
    # makes Streamlit raise AttributeError before the failed-extraction state
    # can be displayed. Clear only review widget/source-text keys.
    canonical_review_keys = {
        "review_home",
        "review_candidates",
        "review_candidate_ids",
        "review_mode",
        "review_warnings",
    }
    for key in list(st.session_state.keys()):
        key_name = str(key)
        is_review_widget_state = key_name.startswith("review_") and key_name not in canonical_review_keys
        if is_review_widget_state or key_name.startswith("source_text_"):
            del st.session_state[key]


def _is_new_since_review(candidate_id: int) -> bool:
    snapshot = st.session_state.get("preserved_manual_review") or {}
    return bool(snapshot and candidate_id not in snapshot.get("candidates", {}))


_REVIEW_EDITABLE_FIELDS = (
    "name", "faculty", "degree_program", "degree_programme_selected", "ects", "description", "course_aim",
    "topics", "learning_outcomes", "programme_competencies", "assessment_objectives",
    "minimum_pass_requirements",
    "assessment_methods", "assessment_components", "assessment_manual_override", "teaching_language",
    "teaching_language_user_override", "teaching_language_origin", "semester", "prerequisites",
    "workload_description", "practical_assignments", "group_projects", "examination_requirements",
    "attendance_mandatory", "attendance_max_absences", "minimum_presence_percent",
    "mandatory_seminar_sessions", "mandatory_practical_sessions", "attendance_frequency",
    "seminar_attendance", "practical_attendance", "late_arrival_counts_as_absence",
    "medical_certificate_required", "attendance_requirement", "required_active_participations",
    "late_arrival_absence_rule", "absence_justification_requirements", "absence_justification_source_refs",
    "absence_justification_deadline_days", "attendance_scope", "attendance_source_refs",
)


def _preserve_reviewed_values(home: dict[str, Any], candidates: list[dict[str, Any]], candidate_ids: list[int]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    snapshot = st.session_state.get("preserved_manual_review")
    if not snapshot:
        return home, candidates
    parser_owned = {
        "description", "course_aim", "topics", "learning_outcomes", "programme_competencies",
        "assessment_objectives", "minimum_pass_requirements", "assessment_methods",
    }
    preserve_fields = tuple(key for key in _REVIEW_EDITABLE_FIELDS
                            if key not in parser_owned and key not in {"assessment_components", "assessment_manual_override"})

    input_signatures = snapshot.get("input_signatures") or {}

    def input_is_unchanged(signature_key: str, record: dict[str, Any] | None) -> bool:
        previous_signature = input_signatures.get(signature_key)
        if not previous_signature or not isinstance(record, dict):
            return False
        return previous_signature == _stable_key(_uploaded_record_key(record))

    def restore(target: dict[str, Any], previous: dict[str, Any], *, unchanged_input: bool = False) -> dict[str, Any]:
        return reconcile_reviewed_course(
            target, previous, preserve_fields=preserve_fields,
            preserve_unmodified_assessment=unchanged_input,
        )

    home = restore(home, snapshot["home"], unchanged_input=input_is_unchanged(
        "home", st.session_state.get("home_input")
    ))
    old_candidates = snapshot.get("candidates", {})
    # The IDs passed here must be the IDs paired with the filtered course list,
    # not the original UI list (which may still contain empty placeholders).
    for candidate_id, course in zip(candidate_ids, candidates):
        previous = old_candidates.get(candidate_id)
        if previous:
            record = st.session_state.get("candidate_inputs", {}).get(candidate_id)
            updated = restore(
                course, previous,
                unchanged_input=input_is_unchanged(f"candidate:{candidate_id}", record),
            )
            course.clear()
            course.update(updated)
    st.session_state.preserved_manual_review = None
    return home, candidates


def _capture_review_snapshot() -> None:
    if not st.session_state.review_home or st.session_state.review_candidates is None:
        return
    previous = st.session_state.preserved_manual_review or {"home": deepcopy(st.session_state.review_home), "candidates": {}}
    reviewed_candidates = st.session_state.review_candidates
    reviewed_ids = list(st.session_state.get("review_candidate_ids") or [])
    # Older/imported session states may contain a reviewed candidate list before
    # review_candidate_ids has been populated. Fall back only when the UI IDs map
    # one-to-one to the reviewed courses; otherwise avoid pairing the wrong course.
    if len(reviewed_ids) != len(reviewed_candidates):
        ui_candidate_ids = list(st.session_state.get("candidate_ids") or [])
        if len(ui_candidate_ids) == len(reviewed_candidates):
            reviewed_ids = ui_candidate_ids
    previous["candidates"].update({candidate_id: deepcopy(course) for candidate_id, course in zip(reviewed_ids, reviewed_candidates)})

    # Retain source-derived assessment rows only when the corresponding upload /
    # pasted text is byte-for-byte unchanged across the re-extraction triggered by
    # adding another candidate. A replacement document must not inherit stale rows.
    signatures = previous.setdefault("input_signatures", {})
    home_input = st.session_state.get("home_input")
    if isinstance(home_input, dict):
        signatures["home"] = _stable_key(_uploaded_record_key(home_input))
    candidate_inputs = st.session_state.get("candidate_inputs", {})
    for candidate_id in reviewed_ids:
        record = candidate_inputs.get(candidate_id)
        if isinstance(record, dict):
            signatures[f"candidate:{candidate_id}"] = _stable_key(_uploaded_record_key(record))
    st.session_state.preserved_manual_review = previous


def _stable_key(value: Any) -> str:
    packed = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(packed.encode("utf-8")).hexdigest()


def _uploaded_record_key(record: dict[str, Any]) -> dict[str, Any]:
    upload = record.get("upload") or {}
    return {"name": record.get("name"), "ects_override": record.get("ects_override"),
            "manual": record.get("manual"), "upload_name": upload.get("name"),
            "upload_sha256": hashlib.sha256(upload.get("data", b"")).hexdigest() if upload.get("data") else None}


def _extraction_key() -> str:
    return _stable_key({"pipeline_version": EXTRACTION_PIPELINE_VERSION,
                        "home": _uploaded_record_key(st.session_state.home_input),
                        "candidates": [(cid, _uploaded_record_key(st.session_state.candidate_inputs[cid]))
                                       for cid in st.session_state.candidate_ids]})


def _comparison_key() -> str:
    return _stable_key({"home": st.session_state.review_home, "candidates": st.session_state.review_candidates,
                        "preferences": st.session_state.prefs})


def _render_source_list(sources: list[Any]) -> None:
    for source in sources:
        if isinstance(source, dict):
            label, url, scope = source.get("label", "Source"), source.get("url"), source.get("scope")
            if url and str(url).startswith(("https://", "http://")):
                st.markdown(f"- [{label}]({url})" + (f" — {scope}" if scope else ""))
            else:
                st.write(f"- {label}" + (f" — {scope}" if scope else ""))
        elif isinstance(source, str) and source.strip():
            st.write(f"- {source}")


def _overlap_label(result: dict[str, Any]) -> str:
    low, high, estimate = result.get("overlapping_host_ects_min"), result.get("overlapping_host_ects_max"), result.get("overlapping_host_ects_estimate")
    method = result.get("overlap_estimate_method", "Cannot reliably estimate")
    if low is not None and high is not None:
        return f"{low:g}–{high:g} host ECTS · estimate"
    if estimate is not None:
        prefix = "exact source value" if method == "Exact source allocation" else "derived estimate" if method == "Calculated from documented hours" else "estimate"
        return f"{estimate:g} host ECTS · {prefix}"
    return "Cannot reliably estimate"


def _input_record(record_key: str) -> dict[str, Any]:
    if record_key == "home_input":
        return st.session_state.home_input
    if record_key.startswith("candidate_input_"):
        candidate_id = int(record_key.rsplit("_", 1)[1])
        return st.session_state.candidate_inputs[candidate_id]
    raise KeyError("Unknown course input record")


def _save_upload(record_key: str, widget_key: str) -> None:
    upload = st.session_state.get(widget_key)
    record = _input_record(record_key)
    record["upload"] = {"name": upload.name, "data": upload.getvalue()} if upload else None
    _invalidate_review()


def _save_candidate_upload(candidate_id: int, widget_key: str) -> None:
    upload = st.session_state.get(widget_key)
    record = st.session_state.candidate_inputs[candidate_id]
    record["upload"] = {"name": upload.name, "data": upload.getvalue()} if upload else None
    record.pop("preparsed_document", None)
    _invalidate_review(preserve_manual_review=_is_new_since_review(candidate_id))


def _clear_upload(record_key: str) -> None:
    record = _input_record(record_key)
    record["upload"] = None
    record["upload_rev"] = int(record.get("upload_rev", 0)) + 1
    _invalidate_review()


def _clear_candidate_upload(candidate_id: int) -> None:
    record = st.session_state.candidate_inputs[candidate_id]
    record["upload"] = None
    record.pop("preparsed_document", None)
    st.session_state.bulk_imported_hashes.discard(record.get("content_sha256"))
    record.pop("content_sha256", None)
    record["upload_rev"] = int(record.get("upload_rev", 0)) + 1
    _invalidate_review(preserve_manual_review=_is_new_since_review(candidate_id))


def _save_text(record_key: str, field: str, widget_key: str) -> None:
    _input_record(record_key)[field] = st.session_state.get(widget_key, "")
    candidate_id = int(record_key.rsplit("_", 1)[1]) if record_key.startswith("candidate_input_") else None
    _invalidate_review(preserve_manual_review=_is_new_since_review(candidate_id) if candidate_id is not None else False)


def _save_candidate_text(candidate_id: int, field: str, widget_key: str) -> None:
    st.session_state.candidate_inputs[candidate_id][field] = st.session_state.get(widget_key, "")
    _invalidate_review(preserve_manual_review=_is_new_since_review(candidate_id))


def _save_preference(field: str, widget_key: str) -> None:
    st.session_state.prefs[field] = st.session_state.get(widget_key)


def _text_input(label: str, key: str, value: str, callback, args: tuple[Any, ...], **kwargs: Any) -> str:
    if key not in st.session_state:
        st.session_state[key] = value
    return st.text_input(label, key=key, on_change=callback, args=args, **kwargs)


def _area(label: str, key: str, value: str, callback, args: tuple[Any, ...], **kwargs: Any) -> str:
    if key not in st.session_state:
        st.session_state[key] = value
    return st.text_area(label, key=key, on_change=callback, args=args, **kwargs)


def _collect_record(record: dict[str, Any], university: str, label: str) -> tuple[dict[str, Any], list[str]]:
    document = None
    warnings: list[str] = []
    uploaded = record.get("upload")
    if uploaded:
        try:
            document = record.get("preparsed_document") or extract_uploaded_document(uploaded["data"], uploaded["name"])
        except ValueError as exc:
            if not str(record.get("manual", "")).strip():
                raise ValueError(f"{label}: {exc}") from exc
            warnings.append(f"{label}: uploaded file could not be extracted; used the pasted notes instead. {exc}")
    course = combine_course_sources(document, str(record.get("manual") or ""), university)
    if record.get("name", "").strip():
        course["name"] = record["name"].strip()
        course["name_user_override"] = True
    elif uploaded and not course.get("name"):
        from pathlib import Path
        course["name"] = Path(uploaded["name"]).stem
    if record.get("ects_override"):
        course["ects"] = float(record["ects_override"])
        course["ects_user_override"] = True
    return course, warnings


def _candidate_has_source(record: dict[str, Any]) -> bool:
    upload = record.get("upload")
    return bool(upload or str(record.get("manual") or "").strip())


def _candidate_record_is_empty(record: dict[str, Any]) -> bool:
    has_name = bool(str(record.get("name") or "").strip())
    ects_override = record.get("ects_override")
    has_ects_override = ects_override not in (None, "", 0, 0.0, "0", "0.0")
    return not _candidate_has_source(record) and not has_name and not has_ects_override


def _collect_candidate_records(candidate_ids: list[int], candidate_inputs: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[int], list[str]]:
    """Return courses together with their stable UI IDs after empty slots are skipped."""
    courses: list[dict[str, Any]] = []
    included_ids: list[int] = []
    warnings: list[str] = []
    for index, candidate_id in enumerate(candidate_ids, 1):
        record = candidate_inputs[candidate_id]
        if _candidate_record_is_empty(record):
            continue
        if not _candidate_has_source(record):
            raise ValueError(
                f"Candidate {index} has a name or ECTS override but no course document or pasted text. Add a source or clear the candidate fields."
            )
        course, course_warnings = _collect_record(record, "MENDELU", f"MENDELU candidate {index}")
        courses.append(course)
        included_ids.append(candidate_id)
        warnings.extend(course_warnings)
    if not courses:
        raise ValueError("Add at least one MENDELU course document or pasted course text before extraction.")
    return courses, included_ids, warnings


def _list_value(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value)
    return "" if value is None else str(value)


def _safe_review_ects(course: dict[str, Any]) -> float:
    value = course.get("ects")
    if value in (None, ""):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if not math.isfinite(number) or not 0 <= number <= 60:
        course.setdefault("source_ects_raw", value)
        course["ects"] = None
        course["ects_warning"] = course.get("ects_warning") or f"The extracted ECTS value {value!r} is outside the allowed 0–60 range or is not numeric. It has not been used; enter a verified value below."
        return 0.0
    return number


def _confirm_reviewed_ects(course: dict[str, Any], widget_key: str) -> None:
    value = float(st.session_state[widget_key] or 0)
    course["ects"] = value if value > 0 else None
    course["ects_user_override"] = True
    course["ects_reviewed"] = True
    course.pop("ects_warning", None)


def _save_reviewed_course(course: dict[str, Any], prefix: str, label: str) -> None:
    source_signature = _stable_key({
        "source_specific_parser": course.get("source_specific_parser"),
        "source_refs": course.get("source_refs") or [],
        "source_documents": course.get("source_documents") or [],
        "source_text_hash": hashlib.sha256(str(course.get("source_text") or course.get("original_text") or "").encode("utf-8")).hexdigest(),
    })
    signature_key = f"review_{prefix}_source_signature"
    prior_signature = st.session_state.get(signature_key)
    source_changed = prior_signature is not None and prior_signature != source_signature
    if source_changed:
        manual_fields = set(course.get("manual_review_overrides") or [])
        widget_suffixes = (
            "name", "faculty", "ects", "program_selection", "program", "language", "semester",
            "description", "course_aim", "topics", "outcomes", "competencies", "prerequisites",
            "workload", "practical_assignments", "group_projects", "exam", "assessment_components",
            "mandatory", "max_absences_specified", "max_absences", "minimum_presence", "frequency",
            "seminar", "seminar_sessions", "practical", "practical_sessions", "late_arrival_counts",
            "certificate", "attendance_requirement", "active_participations", "late_arrival_rule",
            "justification", "deadline",
        )
        source_field_for_widget = {
            "description": "description", "course_aim": "course_aim", "topics": "topics",
            "outcomes": "learning_outcomes", "competencies": "programme_competencies",
            "assessment_components": "assessment_components",
        }
        for suffix in widget_suffixes:
            field = source_field_for_widget.get(suffix)
            if field and field in manual_fields and suffix != "assessment_components":
                continue
            st.session_state.pop(f"review_{prefix}_{suffix}", None)
    st.session_state[signature_key] = source_signature
    ects_value = _safe_review_ects(course)
    ects_key = f"review_{prefix}_ects"
    if course.get("ects_warning") and not course.get("ects_reviewed"):
        st.warning(course["ects_warning"])
    st.markdown(f"#### {label}")
    a, b, c = st.columns(3)
    with a:
        name = st.text_input("Course name", course.get("name") or "", key=f"review_{prefix}_name")
        faculty = st.text_input("Faculty", course.get("faculty") or "", key=f"review_{prefix}_faculty")
    with b:
        ects = st.number_input("ECTS (0 = not specified)", min_value=0.0, max_value=60.0, step=0.5, value=ects_value, key=ects_key, on_change=_confirm_reviewed_ects, args=(course, ects_key))
        source_programmes = course.get("degree_programmes") or []
        programme_options = [str(item.get("programme") or "").strip() for item in source_programmes if isinstance(item, dict) and str(item.get("programme") or "").strip()]
        if programme_options:
            st.caption("Programmes listed by the UdL source guide. Select the one applicable to your degree; the full source list is preserved.")
            selected_programme = course.get("degree_programme_selected") or "Not selected"
            options = ["Not selected"] + list(dict.fromkeys(programme_options))
            program = st.selectbox("Applicable degree programme", options,
                index=options.index(selected_programme) if selected_programme in options else 0,
                key=f"review_{prefix}_program_selection")
            if len(programme_options) > 1 and program == "Not selected":
                st.warning("Academic-level compatibility cannot be assessed until you select the degree programme that applies to you. The guide contains multiple programme levels, so the app will not guess.")
        else:
            program = st.text_input("Degree programme (manual entry)", course.get("degree_programme_selected") or course.get("degree_program") or "", key=f"review_{prefix}_program")
    with c:
        language = st.text_input("Teaching language", course.get("teaching_language") or "", key=f"review_{prefix}_language")
        distribution = course.get("teaching_language_distribution") or {}
        if distribution:
            known = ", ".join(f"{item.get('name') or item.get('code') or item.get('original')}" + (f" {item['percentage']:g}%" if item.get("percentage") is not None else "") for item in distribution.get("languages", [])) or "No verified language"
            unknown = distribution.get("unknown_percentage")
            st.caption("Teaching-language evidence: " + known + (f"; {unknown:g}% unknown" if not distribution.get("is_complete") and unknown is not None else "; distribution incomplete" if not distribution.get("is_complete") else "") + ".")
        st.caption("Language codes ANG, CAS and CAT have the same meaning in Catalan, Spanish and English guides. The guide language is not used as a teaching-language substitute.")
        if course.get("teaching_language_origin"):
            st.caption("Teaching-language source: " + course["teaching_language_origin"])
        semester = st.text_input("Semester", course.get("semester") or "", key=f"review_{prefix}_semester")
    if language.strip() != (course.get("teaching_language") or ""):
        course["teaching_language_user_override"] = True
        course["teaching_language_origin"] = "Manual review" if language.strip() else "Manual review (cleared source value)"
    staff = course.get("teaching_staff") or []
    if staff:
        with st.expander("Teacher-by-teacher language evidence"):
            staff_rows = [{"Teacher": person.get("teacher"), "Credits taught": person.get("credits_taught"),
                           "Original language entry": person.get("original_language", person.get("language")),
                           "Parsed codes": ", ".join(person.get("language_codes", [])),
                           "Source": person.get("source_evidence")} for person in staff]
            st.dataframe(staff_rows, hide_index=True, alt="UdL teacher rows with source language entries and parsing evidence")
    description = st.text_area("General course description (only when stated in the syllabus)", course.get("description") or "", height=75, key=f"review_{prefix}_description")
    if description.strip() and _description_is_assessment_or_workload(course, description):
        st.warning("This text matches an assessment or workload label, not a genuine course description. It will be ignored in academic compatibility unless replaced with an actual course description from the syllabus.")
    course_aim = st.text_area("Course aim / purpose (separate from formal learning outcomes)", course.get("course_aim") or "", height=100, key=f"review_{prefix}_course_aim")
    left, right = st.columns(2)
    with left:
        topics = st.text_area("Course topics / teaching programme (one item per line)", _list_value(course.get("topics")), height=130, key=f"review_{prefix}_topics")
        outcomes = st.text_area("Formal learning outcomes (one item per line)", _list_value(course.get("learning_outcomes")), height=100, key=f"review_{prefix}_outcomes")
        competencies = st.text_area("Programme competencies (not course-specific outcomes)", _list_value(course.get("programme_competencies")), height=90, key=f"review_{prefix}_competencies")
        assessment = st.text_area("Assessment source summary", _list_value(course.get("assessment_methods")), height=70, disabled=True, key=f"review_{prefix}_assessment")
    with right:
        prerequisites = st.text_area("Academic level and prerequisites", course.get("prerequisites") or course.get("academic_level") or "", height=90, key=f"review_{prefix}_prerequisites")
        workload = st.text_area("Workload and expected student hours", course.get("workload_description") or (str(course.get("expected_student_hours")) + " hours" if course.get("expected_student_hours") is not None else ""), height=75, key=f"review_{prefix}_workload")
        practical = st.text_area("Practical assignments (one item per line)", "\n".join(course.get("practical_assignments", [])), height=65, key=f"review_{prefix}_practical_assignments")
        group_projects = st.text_area("Group projects", course.get("group_projects") or "", height=65, key=f"review_{prefix}_group_projects")
        exam = st.text_area("Examination requirements", course.get("examination_requirements") or "", height=65, key=f"review_{prefix}_exam")
    assessment_objectives = course.get("assessment_objectives") or []
    if assessment_objectives:
        with st.expander("Objectives stated in individual assessment activities (not formal course learning outcomes)"):
            for objective_group in assessment_objectives:
                st.write(f"**{objective_group.get('activity_code') or ''} · {objective_group.get('activity_label') or 'Assessment activity'}**")
                for objective in objective_group.get("objectives") or []:
                    st.write("- " + str(objective))
                _render_source_list(objective_group.get("source_refs") or [])
    st.caption("Correct assessment scoring details in the structured component table. Percentages contribute to the final grade; points are retained separately and are not converted into percentages. Examination pass thresholds stay separate from final-grade weights.")
    assessment_profile = _assessment_profile(course)
    baseline_key = f"review_{prefix}_source_baseline"
    if source_changed or baseline_key not in st.session_state:
        st.session_state[baseline_key] = {
            "name": deepcopy(course.get("name")), "faculty": deepcopy(course.get("faculty")),
            "degree_programme_selected": deepcopy(course.get("degree_programme_selected")),
            "ects": deepcopy(course.get("ects")), "description": deepcopy(course.get("description")),
            "course_aim": deepcopy(course.get("course_aim")), "topics": deepcopy(course.get("topics") or []),
            "learning_outcomes": deepcopy(course.get("learning_outcomes") or []),
            "programme_competencies": deepcopy(course.get("programme_competencies") or []),
            "teaching_language": deepcopy(course.get("teaching_language")), "semester": deepcopy(course.get("semester")),
            "prerequisites": deepcopy(course.get("prerequisites")), "workload_description": deepcopy(course.get("workload_description")),
            "practical_assignments": deepcopy(course.get("practical_assignments") or []),
            "group_projects": deepcopy(course.get("group_projects")),
            "examination_requirements": deepcopy(course.get("examination_requirements")),
            "attendance_mandatory": deepcopy(course.get("attendance_mandatory")),
            "attendance_max_absences": deepcopy(course.get("attendance_max_absences")),
            "minimum_presence_percent": deepcopy(course.get("minimum_presence_percent")),
            "attendance_frequency": deepcopy(course.get("attendance_frequency")),
            "seminar_attendance": deepcopy(course.get("seminar_attendance")),
            "mandatory_seminar_sessions": deepcopy(course.get("mandatory_seminar_sessions")),
            "practical_attendance": deepcopy(course.get("practical_attendance")),
            "mandatory_practical_sessions": deepcopy(course.get("mandatory_practical_sessions")),
            "late_arrival_counts_as_absence": deepcopy(course.get("late_arrival_counts_as_absence")),
            "medical_certificate_required": deepcopy(course.get("medical_certificate_required")),
            "attendance_requirement": deepcopy(course.get("attendance_requirement")),
            "required_active_participations": deepcopy(course.get("required_active_participations")),
            "late_arrival_absence_rule": deepcopy(course.get("late_arrival_absence_rule")),
            "absence_justification_requirements": deepcopy(course.get("absence_justification_requirements")),
            "absence_justification_deadline_days": deepcopy(course.get("absence_justification_deadline_days")),
            "assessment_components": deepcopy(assessment_profile["components"]),
        }
    assessment_seed = [{
        "component_key": row.get("component_key") or assessment_component_identity(row),
        "activity_code": row.get("activity_code") or "",
        "description": row.get("description") or row.get("label") or "",
        "assessment_type": row.get("assessment_type") or "",
        "weight_percent": row.get("weight_percent"),
        "points_value": row.get("points_value"),
        "minimum_score": row.get("minimum_score") or "",
        "individual_or_group": row.get("individual_or_group") or "",
        "status": row.get("status") or "",
        "date": row.get("date") or "",
        "conditions": row.get("conditions") or "",
        "source_refs": "; ".join(row.get("source_refs") or []),
    } for row in assessment_profile["components"]]
    if not assessment_seed:
        assessment_seed = [{"component_key": "", "activity_code": "", "description": line, "assessment_type": "", "weight_percent": None, "points_value": None,
                            "minimum_score": "", "individual_or_group": "", "status": "", "date": "", "conditions": "", "source_refs": ""}
                           for line in _list_value(course.get("assessment_methods")).splitlines() if line.strip()]
    if not assessment_seed:
        assessment_seed = [{"component_key": "", "activity_code": "", "description": "", "assessment_type": "", "weight_percent": None, "points_value": None,
                            "minimum_score": "", "individual_or_group": "", "status": "", "date": "", "conditions": "", "source_refs": ""}]
    original_assessment_by_key = {row["component_key"]: row for row in assessment_seed if row.get("component_key")}
    original_source_keys = {row["component_key"] for row in assessment_seed
                            if row.get("component_key") and row.get("source_refs")}
    edited_assessment = st.data_editor(
        assessment_seed, key=f"review_{prefix}_assessment_components", num_rows="dynamic", hide_index=True,
        width="stretch", disabled=["source_refs", "component_key"],
        column_config={
            "component_key": None,
            "activity_code": st.column_config.TextColumn("Code"),
            "description": st.column_config.TextColumn("Assessment description", required=True, width="large"),
            "assessment_type": st.column_config.TextColumn("Type / format", width="medium"),
            "weight_percent": st.column_config.NumberColumn("Final-grade weight (%)", min_value=0, max_value=100, step=1, format="%.1f"),
            "points_value": st.column_config.NumberColumn("Separate points (not %)", min_value=0, max_value=1000, step=0.5, format="%.1f"),
            "minimum_score": st.column_config.TextColumn("Minimum pass threshold"),
            "individual_or_group": st.column_config.TextColumn("Individual / group"),
            "status": st.column_config.TextColumn("Mandatory / optional / conditional status", width="large"),
            "date": st.column_config.TextColumn("Date / period", width="large"),
            "conditions": st.column_config.TextColumn("Requirements"),
            "source_refs": st.column_config.TextColumn("Source", width="large"),
        },
    )
    assessment_records = edited_assessment.to_dict("records") if hasattr(edited_assessment, "to_dict") else list(edited_assessment or [])
    reviewed_components = []
    for row in assessment_records:
        description = str(row.get("description") or "").strip()
        activity_code = str(row.get("activity_code") or "").strip() or None
        assessment_type = str(row.get("assessment_type") or "").strip() or None
        if not (description or assessment_type or activity_code):
            continue
        key = str(row.get("component_key") or "").strip()
        original_row = original_assessment_by_key.get(key) if key else None
        editable_fields = ("description", "assessment_type", "weight_percent", "points_value", "minimum_score", "individual_or_group", "status", "date", "conditions")
        edited_claim = bool(original_row and any(str(row.get(field) or "") != str(original_row.get(field) or "") for field in editable_fields))
        was_reviewed = bool(original_row and original_row.get("reviewed_by_student"))
        is_new = original_row is None
        refs = [ref.strip() for ref in str((original_row or {}).get("source_refs") or row.get("source_refs") or "").split(";") if ref.strip()]
        if (edited_claim or is_new) and "Student-reviewed assessment details" not in refs:
            refs.append("Student-reviewed assessment details")
        try:
            weight = float(row["weight_percent"]) if row.get("weight_percent") not in (None, "") and math.isfinite(float(row["weight_percent"])) else None
        except (TypeError, ValueError):
            weight = None
        try:
            points_value = float(row["points_value"]) if row.get("points_value") not in (None, "") and math.isfinite(float(row["points_value"])) else None
        except (TypeError, ValueError):
            points_value = None
        reviewed_components.append({
            "component_key": key or assessment_component_identity({"activity_code": activity_code, "description": description, "assessment_type": assessment_type, "source_refs": refs}),
            "activity_code": activity_code, "label": description or assessment_type or activity_code,
            "description": description or None, "assessment_type": assessment_type, "weight_percent": weight,
            "points_value": points_value, "weighting_unit": "points" if points_value is not None and weight is None else "percent" if weight is not None else None,
            "minimum_score": str(row.get("minimum_score") or "").strip() or None,
            "individual_or_group": str(row.get("individual_or_group") or "").strip() or None,
            "status": str(row.get("status") or "").strip() or None,
            "date": str(row.get("date") or "").strip() or None,
            "conditions": str(row.get("conditions") or "").strip() or None,
            "source_refs": refs,
            "reviewed_by_student": bool(edited_claim or is_new or was_reviewed),
            "manual_review_provenance": "Student-reviewed assessment details" if edited_claim or is_new or was_reviewed else None,
        })
    previous_removed_keys = list(course.get("assessment_removed_source_keys") or [])
    current_component_keys = {str(row.get("component_key") or "") for row in reviewed_components}
    removed_now = original_source_keys - current_component_keys
    removed_source_keys = list(dict.fromkeys(previous_removed_keys + sorted(removed_now)))
    source_assessment_rows = course.get("assessment_components") or course.get("assessment_activities") or []
    reconciled_components = reconcile_assessment_components(source_assessment_rows, reviewed_components, removed_source_keys)
    pass_requirements = course.get("minimum_pass_requirements") or []
    if pass_requirements:
        with st.expander("Minimum pass requirements (separate from grade weights)"):
            for requirement in pass_requirements:
                threshold = requirement.get("minimum_percent")
                points = requirement.get("minimum_points")
                available = requirement.get("points_available")
                detail = f"{threshold:g}% minimum" if isinstance(threshold, (int, float)) else "Minimum threshold"
                if points is not None and available is not None:
                    detail += f" ({points:g}/{available:g} points)"
                st.write(f"**{requirement.get('label') or 'Assessment'}:** {detail}")
                if requirement.get("conditions"):
                    st.caption(requirement["conditions"])
                _render_source_list(requirement.get("source_refs") or [])
    with st.expander("Attendance and absence requirements"):
        st.caption("Keep exact course rules separate from the general MENDELU exchange-student guideline.")
        d1, d2, d3 = st.columns(3)
        with d1:
            mandatory_options = ["Not specified", "Yes", "No"]
            mandatory_value = course.get("attendance_mandatory", "Not specified")
            mandatory = st.selectbox("Mandatory attendance", mandatory_options, index=mandatory_options.index(mandatory_value) if mandatory_value in mandatory_options else 0, key=f"review_{prefix}_mandatory")
            max_absences_specified = st.checkbox("Maximum absences is specified", value=course.get("attendance_max_absences") is not None, key=f"review_{prefix}_max_absences_specified")
            max_absences = st.number_input("Maximum permitted absences", min_value=0, max_value=100, value=int(course.get("attendance_max_absences") or 0), disabled=not max_absences_specified, key=f"review_{prefix}_max_absences")
            minimum_presence = st.number_input("Minimum presence % (0 = not specified)", min_value=0, max_value=100, value=int(course.get("minimum_presence_percent") or 0), key=f"review_{prefix}_minimum_presence")
        with d2:
            attendance_frequency = st.text_input("Attendance frequency", course.get("attendance_frequency") or "", key=f"review_{prefix}_frequency")
            seminar = st.text_input("Seminar attendance", course.get("seminar_attendance") or "", key=f"review_{prefix}_seminar")
            seminar_sessions = st.number_input("Mandatory seminar sessions (0 = not specified)", min_value=0, max_value=1000, value=int(course.get("mandatory_seminar_sessions") or 0), key=f"review_{prefix}_seminar_sessions")
        with d3:
            practical = st.text_input("Practical / laboratory attendance", course.get("practical_attendance") or "", key=f"review_{prefix}_practical")
            practical_sessions = st.number_input("Mandatory practical sessions (0 = not specified)", min_value=0, max_value=1000, value=int(course.get("mandatory_practical_sessions") or 0), key=f"review_{prefix}_practical_sessions")
            late_arrival = st.selectbox("Does arriving late count as an absence?", ["Not specified", "Yes", "No"], index=["Not specified", "Yes", "No"].index("Yes" if course.get("late_arrival_counts_as_absence") is True else "No" if course.get("late_arrival_counts_as_absence") is False else "Not specified"), key=f"review_{prefix}_late_arrival_counts")
            cert_options = ["Not specified", "Yes", "No"]
            cert_value = course.get("medical_certificate_required", "Not specified")
            certificate = st.selectbox("Medical certificate required", cert_options, index=cert_options.index(cert_value) if cert_value in cert_options else 0, key=f"review_{prefix}_certificate")
        attendance_requirement = st.text_area("Specific course attendance condition", course.get("attendance_requirement") or "", key=f"review_{prefix}_attendance_requirement")
        participation_value = course.get("required_active_participations")
        active_participations = st.number_input("Required active lab participations (0 = not specified)", min_value=0, max_value=100, value=int(participation_value or 0), key=f"review_{prefix}_active_participations")
        late_arrival_rule = st.text_input("Late-arrival rule", course.get("late_arrival_absence_rule") or "", key=f"review_{prefix}_late_arrival_rule")
        justification = st.text_area("Absence justification requirements", course.get("absence_justification_requirements") or "", key=f"review_{prefix}_justification")
        deadline = st.number_input("Deadline to justify absence in days (0 = not specified)", min_value=0, max_value=365, value=int(course.get("absence_justification_deadline_days") or 0), key=f"review_{prefix}_deadline")
    # Store every visible correction continuously so navigation never discards edits.
    selected_programme = program.strip() if isinstance(program, str) and program.strip() and program != "Not selected" else None
    course.update({"name": name.strip() or None, "faculty": faculty.strip() or None,
        "degree_program": selected_programme, "degree_programme_selected": selected_programme,
        "ects": float(ects) if ects else None, "description": description.strip() or None,
        "course_aim": course_aim.strip() or None,
        "topics": [x.strip() for x in topics.splitlines() if x.strip()],
        "learning_outcomes": [x.strip() for x in outcomes.splitlines() if x.strip()],
        "programme_competencies": [x.strip() for x in competencies.splitlines() if x.strip()],
        "assessment_methods": [x.strip() for x in assessment.splitlines() if x.strip()],
        "assessment_components": reconciled_components, "assessment_manual_override": bool(removed_source_keys or any(row.get("reviewed_by_student") for row in reconciled_components)),
        "assessment_removed_source_keys": removed_source_keys,
        "teaching_language": language.strip() or None, "semester": semester.strip() or None, "prerequisites": prerequisites.strip() or None,
        "workload_description": workload.strip() or None, "practical_assignments": [x.strip() for x in practical.splitlines() if x.strip()], "group_projects": group_projects.strip() or None,
        "examination_requirements": exam.strip() or None, "attendance_mandatory": mandatory, "attendance_max_absences": int(max_absences) if max_absences_specified else None,
        "attendance_frequency": attendance_frequency.strip() or None, "seminar_attendance": seminar.strip() or None,
        "minimum_presence_percent": float(minimum_presence) if minimum_presence else None,
        "mandatory_seminar_sessions": int(seminar_sessions) if seminar_sessions else None,
        "mandatory_practical_sessions": int(practical_sessions) if practical_sessions else None,
        "late_arrival_counts_as_absence": True if late_arrival == "Yes" else False if late_arrival == "No" else None,
        "practical_attendance": practical.strip() or None, "medical_certificate_required": certificate,
        "attendance_requirement": attendance_requirement.strip() or None,
        "required_active_participations": int(active_participations) if active_participations else None,
        "late_arrival_absence_rule": late_arrival_rule.strip() or None,
        "absence_justification_requirements": justification.strip() or None, "absence_justification_deadline_days": int(deadline) if deadline else None,
        "attendance_scope": "course-specific" if mandatory != "Not specified" or max_absences_specified or minimum_presence or attendance_frequency or seminar or practical or attendance_requirement or active_participations or seminar_sessions or practical_sessions or late_arrival != "Not specified" else "general-guideline"})
    baseline = st.session_state.get(baseline_key, {})
    current_review_values = {
        "name": course.get("name"), "faculty": course.get("faculty"),
        "degree_programme_selected": course.get("degree_programme_selected"), "ects": course.get("ects"),
        "description": course.get("description"), "course_aim": course.get("course_aim"),
        "topics": course.get("topics") or [], "learning_outcomes": course.get("learning_outcomes") or [],
        "programme_competencies": course.get("programme_competencies") or [],
        "teaching_language": course.get("teaching_language"), "semester": course.get("semester"),
        "prerequisites": course.get("prerequisites"), "workload_description": course.get("workload_description"),
        "practical_assignments": course.get("practical_assignments") or [], "group_projects": course.get("group_projects"),
        "examination_requirements": course.get("examination_requirements"),
        "attendance_mandatory": course.get("attendance_mandatory"),
        "attendance_max_absences": course.get("attendance_max_absences"),
        "minimum_presence_percent": course.get("minimum_presence_percent"),
        "attendance_frequency": course.get("attendance_frequency"),
        "seminar_attendance": course.get("seminar_attendance"),
        "mandatory_seminar_sessions": course.get("mandatory_seminar_sessions"),
        "practical_attendance": course.get("practical_attendance"),
        "mandatory_practical_sessions": course.get("mandatory_practical_sessions"),
        "late_arrival_counts_as_absence": course.get("late_arrival_counts_as_absence"),
        "medical_certificate_required": course.get("medical_certificate_required"),
        "attendance_requirement": course.get("attendance_requirement"),
        "required_active_participations": course.get("required_active_participations"),
        "late_arrival_absence_rule": course.get("late_arrival_absence_rule"),
        "absence_justification_requirements": course.get("absence_justification_requirements"),
        "absence_justification_deadline_days": course.get("absence_justification_deadline_days"),
    }
    manual_overrides = set(course.get("manual_review_overrides") or [])
    for field, value in current_review_values.items():
        if field not in baseline:
            continue
        if value != baseline[field]:
            manual_overrides.add(field)
        elif field not in manual_overrides:
            manual_overrides.discard(field)
    if any(row.get("reviewed_by_student") for row in reconciled_components) or removed_source_keys:
        manual_overrides.add("assessment_components")
    elif "assessment_components" not in manual_overrides:
        manual_overrides.discard("assessment_components")
    course["manual_review_overrides"] = sorted(manual_overrides)
    if course.get("ects_user_override") and course.get("ects") is not None:
        course["ects"] = float(course["ects"])
    if course.get("name_user_override") and course.get("name"):
        course["name"] = name.strip()
    if course.get("attendance_scope") == "course-specific" and not course.get("attendance_source_refs"):
        course["attendance_source_refs"] = ["Student-reviewed course details"]


def _preference_object() -> Preferences:
    p = st.session_state.prefs
    return Preferences(p["priority"], p["assessment"], p["attendance"], p["workload"], p["language"], p["semester"], float(p["min_ects"] or 0), float(p["preferred_ects"] or 0), bool(p["hard_min"]))


def _draw_header() -> None:
    st.markdown('<div class="app-header"><div class="brand"><span class="brand-mark">🎓</span>Erasmus Course Advisor</div></div>', unsafe_allow_html=True)
    labels = [(1, "Preferences"), (2, "Course selection"), (3, "Recommendations")]
    steps = []
    for number, label in labels:
        cls = "active" if number == st.session_state.step else "done" if number < st.session_state.step else ""
        mark = "✓" if number < st.session_state.step else str(number)
        steps.append(f'<div class="step {cls}">{mark} &nbsp; {label}</div>')
    st.markdown('<div class="stepper">' + "".join(steps) + "</div>", unsafe_allow_html=True)
    _render_gemini_failure_history()


def _input_section(record: dict[str, Any], prefix: str, label: str, record_key: str) -> None:
    with st.container(border=True):
        st.subheader(label)
        if prefix == "home":
            st.caption("Provide one UdL course per comparison. Analyse separate UdL courses separately.")
        else:
            st.caption("Each destination candidate is compared independently.")
        a, b = st.columns([2, 1])
        with a:
            name_key = f"{prefix}_input_name"
            _text_input("Course name (optional override)", name_key, record.get("name", ""), _save_text, (record_key, "name", name_key), placeholder="Course title")
        with b:
            ects_key = f"{prefix}_input_ects"
            if ects_key not in st.session_state:
                st.session_state[ects_key] = float(record.get("ects_override") or 0)
            st.number_input("ECTS override (0 = use document)", min_value=0.0, max_value=60.0, step=0.5, key=ects_key, on_change=_save_text, args=(record_key, "ects_override", ects_key))
        left, right = st.columns(2, gap="large")
        with left:
            widget_key = f"{prefix}_upload_{record.get('upload_rev', 0)}"
            st.file_uploader("Upload PDF or HTML / HTM", type=["pdf", "html", "htm"], key=widget_key,
                on_change=_save_upload, args=(record_key, widget_key), help="PDF, HTML and HTM are supported. JavaScript is never executed.")
            if record.get("upload"):
                st.success(f"Saved {record['upload']['name']}")
                st.button("Remove saved document", key=f"remove_{prefix}_upload", on_click=_clear_upload, args=(record_key,))
        with right:
            manual_key = f"{prefix}_manual_input"
            _area("Paste text, raw HTML, or additional notes", manual_key, record.get("manual", ""), _save_text, (record_key, "manual", manual_key), height=142, placeholder="Paste syllabus information. This is added to the uploaded document when both are provided.")


_initial_state()
_draw_header()

if st.session_state.step == 1:
    st.title("What are you looking for?")
    st.markdown('<p class="subtitle">Tell us about your preferences so we can recommend courses that suit your Erasmus experience.</p>', unsafe_allow_html=True)
    p = st.session_state.prefs
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Academic priorities")
            options = ["Prioritise academic equivalence", "Balance equivalence and Erasmus convenience", "Prefer manageable courses, with minimum academic fit"]
            default = options.index(p["priority"])
            st.radio("Academic priority", options, index=default, key="pref_priority", label_visibility="collapsed", on_change=_save_preference, args=("priority", "pref_priority"))
            st.caption("Academic compatibility remains a separate score in your results.")
    with right:
        with st.container(border=True):
            st.subheader("Assessment preferences")
            options = ["No preference", "Prefer final examinations", "Prefer continuous assessment", "Prefer practical projects"]
            st.selectbox("Preferred assessment", options, index=options.index(p["assessment"]), key="pref_assessment", on_change=_save_preference, args=("assessment", "pref_assessment"))
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Attendance")
            options = ["No preference", "Prefer less mandatory attendance", "Comfortable with regular attendance"]
            st.selectbox("Attendance preference", options, index=options.index(p["attendance"]), key="pref_attendance", format_func=lambda x: {"Prefer less mandatory attendance": "Prefer flexible attendance", "Comfortable with regular attendance": "Regular attendance is acceptable"}.get(x, x), on_change=_save_preference, args=("attendance", "pref_attendance"))
    with right:
        with st.container(border=True):
            st.subheader("Workload")
            options = ["Prefer low workload", "Moderate workload", "Accept demanding courses when academic fit is strong"]
            st.selectbox("Workload preference", options, index=options.index(p["workload"]), key="pref_workload", format_func=lambda x: {"Accept demanding courses when academic fit is strong": "High workload is acceptable if academic compatibility is strong"}.get(x, x), on_change=_save_preference, args=("workload", "pref_workload"))
    with st.container(border=True):
        st.subheader("Other preferences")
        a, b, c = st.columns(3)
        with a:
            options = ["No preference", "English", "Spanish", "Catalan", "Czech"]
            st.selectbox("Preferred teaching language", options, index=options.index(p["language"]), key="pref_language", on_change=_save_preference, args=("language", "pref_language"))
        with b:
            options = ["No preference", "Autumn", "Spring"]
            st.selectbox("Relevant semester", options, index=options.index(p["semester"]), key="pref_semester", on_change=_save_preference, args=("semester", "pref_semester"))
        with c:
            st.number_input("Minimum host ECTS (optional)", min_value=0.0, max_value=60.0, step=1.0, value=float(p["min_ects"]), key="pref_min_ects", on_change=_save_preference, args=("min_ects", "pref_min_ects"))
        d, e = st.columns([1, 2])
        with d:
            st.number_input("Preferred host ECTS (optional)", min_value=0.0, max_value=60.0, step=1.0, value=float(p["preferred_ects"]), key="pref_preferred_ects", on_change=_save_preference, args=("preferred_ects", "pref_preferred_ects"))
        with e:
            st.checkbox("Treat minimum ECTS as mandatory", value=bool(p["hard_min"]), disabled=float(p["min_ects"]) <= 0, key="pref_hard_min", on_change=_save_preference, args=("hard_min", "pref_hard_min"))
            st.caption("The ECTS minimum is a preference unless you mark it as mandatory.")
    _, next_col = st.columns([3, 1])
    with next_col:
        if st.button("Continue to Course Selection →", type="primary", width="stretch"):
            st.session_state.step = 2
            st.rerun()

elif st.session_state.step == 2:
    st.title("Select your courses")
    st.markdown('<p class="subtitle">Upload PDF or HTML syllabi, paste text, or combine a document with your notes.</p>', unsafe_allow_html=True)
    _input_section(st.session_state.home_input, "home", "Home University · University of Lleida (UdL)", "home_input")
    st.subheader("Host University · Mendel University in Brno (MENDELU)")
    st.caption("Add one or more possible host courses. The same UdL course is compared against each candidate.")
    for index, candidate_id in enumerate(list(st.session_state.candidate_ids), 1):
        candidate = st.session_state.candidate_inputs[candidate_id]
        with st.container(border=True):
            header, remove = st.columns([5, 1])
            with header:
                st.subheader(f"Candidate {index}")
            with remove:
                if len(st.session_state.candidate_ids) > 1 and st.button("Remove", key=f"remove_candidate_{candidate_id}"):
                    removed = st.session_state.candidate_inputs[candidate_id]
                    st.session_state.bulk_imported_hashes.discard(removed.get("content_sha256"))
                    st.session_state.candidate_ids.remove(candidate_id)
                    st.session_state.candidate_inputs.pop(candidate_id, None)
                    _invalidate_review()
                    st.rerun()
            _input_section(candidate, f"candidate_{candidate_id}", f"MENDELU candidate {index}", f"candidate_input_{candidate_id}")
    if st.button("＋ Add another candidate"):
        _capture_review_snapshot()
        candidate_id = st.session_state.next_candidate_id
        st.session_state.next_candidate_id += 1
        st.session_state.candidate_ids.append(candidate_id)
        st.session_state.candidate_inputs[candidate_id] = {"name": "", "ects_override": 0.0, "manual": "", "upload": None, "upload_rev": 0}
        _invalidate_review(preserve_manual_review=True)
        st.rerun()

    st.markdown("#### Add destination guides in bulk")
    bulk_files = st.file_uploader("Select several PDF or HTML / HTM guides", type=["pdf", "html", "htm"],
                                  accept_multiple_files=True, key=f"bulk_upload_{st.session_state.bulk_upload_rev}",
                                  help="Each valid file becomes one candidate. Files are parsed locally; Gemini is called only when you choose extraction below.")
    if bulk_files and st.button("Add valid files as candidates", key="import_bulk_candidates"):
        _capture_review_snapshot()
        parsed_records, errors, duplicates, accepted_hashes, next_id = prepare_bulk_candidate_records(
            [(upload.name, upload.getvalue()) for upload in bulk_files],
            st.session_state.bulk_imported_hashes, st.session_state.next_candidate_id)
        empty_slots = [candidate_id for candidate_id in st.session_state.candidate_ids
                       if _candidate_record_is_empty(st.session_state.candidate_inputs[candidate_id])]
        next_new_id = st.session_state.next_candidate_id
        for _, record in parsed_records:
            if empty_slots:
                candidate_id = empty_slots.pop(0)
            else:
                candidate_id = next_new_id
                next_new_id += 1
                st.session_state.candidate_ids.append(candidate_id)
            st.session_state.candidate_inputs[candidate_id] = record
        st.session_state.bulk_imported_hashes = accepted_hashes
        st.session_state.next_candidate_id = next_new_id
        added = len(parsed_records)
        st.session_state.bulk_import_messages = [("success", f"Added {added} candidate(s).") if added else None]
        st.session_state.bulk_import_messages += [("warning", f"Skipped duplicate file(s): {', '.join(duplicates)}") if duplicates else None]
        st.session_state.bulk_import_messages += [("error", message) for message in errors]
        st.session_state.bulk_import_messages = [item for item in st.session_state.bulk_import_messages if item]
        st.session_state.bulk_upload_rev += 1
        _invalidate_review(preserve_manual_review=True)
        st.rerun()
    for kind, message in st.session_state.bulk_import_messages:
        getattr(st, kind)(message)

    if st.button("← Back to Preferences"):
        st.session_state.step = 1
        st.rerun()

    st.markdown("#### Extract and review course information")
    extraction_key = _extraction_key()
    extraction_busy = bool(st.session_state.gemini_operation)
    extraction_locked = bool(extraction_busy and st.session_state.gemini_operation.get("phase") == "prepare_courses")
    if extraction_locked:
        stuck = st.session_state.gemini_operation
        st.warning(f"A {stuck.get('phase', 'Gemini')} request was marked as running when the page last stopped. It may still be processing. Starting again creates a new request and may use additional quota.")
        retry_interrupted = st.button("Start a new extraction request", type="primary", disabled=False)
    else:
        retry_interrupted = False
        if extraction_busy:
            st.info("A Gemini comparison is currently marked as running. Complete or explicitly retry that operation before starting extraction.")
    if gemini_configured():
        extract_label = "Extract fields with Gemini"
        st.info("Live mode sends the supplied course text to Google Gemini for analysis. Check your provider terms before uploading sensitive information.")
    else:
        extract_label = "Prepare course review with local extraction"
        st.info("Gemini is not configured in GEMINI_API_KEY. You can still review the courses and run the deterministic demo.")
    extraction_cached = (st.session_state.completed_extraction_key == extraction_key
                         and st.session_state.review_home and st.session_state.review_candidates is not None)
    force_reextract = False
    if extraction_cached:
        live_extract_available = gemini_configured()
        refresh_label = "Re-extract with Gemini" if live_extract_available else "Re-run local extraction"
        force_reextract = st.button(
            refresh_label,
            key="force_course_reextraction",
            disabled=extraction_busy,
            help=("Run a NEW Gemini extraction of these same documents. This sends a new provider request and may consume additional API quota."
                  if live_extract_available else "Rebuild the course profiles from the supplied documents using the local parser."),
        )
        if live_extract_available:
            st.caption("Clicking this button sends a fresh Gemini request, even though a saved review already exists. The new result will be marked with its completion time.")
        else:
            st.caption("Clicking this button rebuilds the saved course profiles with the local parser; it does not contact Gemini.")
        if not force_reextract:
            last_attempt = st.session_state.get("last_extraction_attempt") or {}
            last_matches = last_attempt.get("key") == extraction_key and last_attempt.get("status") == "success"
            if st.session_state.get("fresh_extraction_notice_pending") and last_matches:
                completed_at = last_attempt.get("completed_at", "just now")
                source = last_attempt.get("source", "course extraction")
                st.success(
                    f"New extraction completed successfully at {completed_at} using {source}. "
                    "The course profiles below were generated by this extraction."
                )
                st.session_state.fresh_extraction_notice_pending = False
            elif last_matches:
                completed_at = last_attempt.get("completed_at", "time not recorded")
                source = last_attempt.get("source", "unknown extraction method")
                st.info(
                    f"Saved extraction reused. The current profiles were last generated at {completed_at} using {source}. "
                    "No new extraction request was sent during this page run. Click the button above to generate fresh profiles."
                )
            else:
                st.info(
                    "A previously saved course review matches these documents. No new Gemini request has been sent. "
                    "Click the button above to run a fresh extraction."
                )
    elif st.session_state.review_home and st.session_state.review_candidates is not None:
        st.warning("A saved course review exists, but it was created with an older extraction pipeline or a different input fingerprint. Re-extract the documents before comparing courses.")
    run_extraction = retry_interrupted or force_reextract or (not extraction_busy and not extraction_cached and st.button(extract_label, type="primary", width="stretch"))
    if run_extraction:
        # Preserve student-selected degree programme, attendance corrections and
        # other review-owned fields before replacing a stale/forced extraction.
        if st.session_state.review_home and st.session_state.review_candidates is not None:
            _capture_review_snapshot()
        # A fresh extraction attempt must not leave the previous review active.
        # Otherwise a failed Gemini response can appear beside (and be mistaken
        # for) a successful new extraction, or remain available for comparison.
        # Reviewed manual choices are retained in preserved_manual_review and
        # restored only after a new extraction/local rebuild succeeds.
        _invalidate_review(preserve_manual_review=True)
        st.session_state.gemini_error = None
        extraction_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        extraction_trigger = "manual refresh" if force_reextract else "retry after interrupted request" if retry_interrupted else "initial extraction"
        live_extract = gemini_configured()
        st.session_state.last_extraction_attempt = {
            "status": "running",
            "started_at": extraction_started_at,
            "completed_at": None,
            "source": "Gemini" if live_extract else "deterministic local extraction",
            "trigger": extraction_trigger,
            "key": extraction_key,
            "error": None,
        }
        st.session_state.fresh_extraction_notice_pending = False
        try:
            home_course, warnings = _collect_record(st.session_state.home_input, "UdL", "UdL course")
            candidates, extracted_candidate_ids, candidate_warnings = _collect_candidate_records(
                st.session_state.candidate_ids, st.session_state.candidate_inputs)
            warnings.extend(candidate_warnings)
            try:
                st.session_state.gemini_operation = {"phase": "prepare_courses", "key": extraction_key}
                with st.status("Preparing course review with Gemini…", expanded=True) as request_status:
                    st.write("Processing can take several minutes, especially when multiple detailed course guides are analyzed.")
                    st.write("No percentage progress is available from the provider. A timeout does not confirm that provider-side processing has stopped; retrying sends a new request.")
                    home_course, candidates, review_mode = prepare_courses(home_course, candidates, use_gemini=live_extract)
                    request_status.update(label="Course review is ready", state="complete", expanded=False)
            except GeminiAnalysisError as exc:
                _record_gemini_failure("prepare_courses", exc)
                st.session_state.gemini_error = exc.category
                st.session_state.last_extraction_attempt = {
                    **(st.session_state.get("last_extraction_attempt") or {}),
                    "status": "failed",
                    "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "error": exc.category,
                }
                st.error(str(exc))
                st.info("The new Gemini extraction FAILED. The previous review has been deactivated and is not being reused. No comparison can run until a new extraction succeeds or you explicitly choose local extraction.")
            else:
                # Keep explicit student overrides above model-extracted values.
                if st.session_state.home_input.get("name"):
                    home_course["name"] = st.session_state.home_input["name"]
                if st.session_state.home_input.get("ects_override"):
                    home_course["ects"] = float(st.session_state.home_input["ects_override"])
                for course, candidate_id in zip(candidates, extracted_candidate_ids):
                    record = st.session_state.candidate_inputs[candidate_id]
                    if record.get("name"):
                        course["name"] = record["name"]
                    if record.get("ects_override"):
                        course["ects"] = float(record["ects_override"])
                home_course, candidates = _preserve_reviewed_values(home_course, candidates, extracted_candidate_ids)
                st.session_state.review_home = home_course
                st.session_state.review_candidates = candidates
                st.session_state.review_candidate_ids = list(extracted_candidate_ids)
                st.session_state.review_mode = review_mode
                st.session_state.review_warnings = warnings
                st.session_state.completed_extraction_key = extraction_key
                st.session_state.completed_comparison_key = None
                st.session_state.last_extraction_attempt = {
                    "status": "success",
                    "started_at": extraction_started_at,
                    "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "source": review_mode,
                    "trigger": extraction_trigger,
                    "key": extraction_key,
                    "error": None,
                }
                st.session_state.fresh_extraction_notice_pending = True
                st.rerun()
            finally:
                st.session_state.gemini_operation = None
        except ValueError as exc:
            attempt = st.session_state.get("last_extraction_attempt") or {}
            if attempt.get("status") == "running":
                st.session_state.last_extraction_attempt = {
                    **attempt,
                    "status": "failed",
                    "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "error": "input_validation",
                }
            st.error(str(exc))
    if gemini_configured() and st.session_state.gemini_error:
        if st.button("Continue with deterministic local extraction"):
            try:
                home_course, warnings = _collect_record(st.session_state.home_input, "UdL", "UdL course")
                candidates, extracted_candidate_ids, candidate_warnings = _collect_candidate_records(
                    st.session_state.candidate_ids, st.session_state.candidate_inputs)
                for course, candidate_id in zip(candidates, extracted_candidate_ids):
                    record = st.session_state.candidate_inputs[candidate_id]
                    if record.get("name"):
                        course["name"] = record["name"]
                    if record.get("ects_override"):
                        course["ects"] = float(record["ects_override"])
                if st.session_state.home_input.get("name"):
                    home_course["name"] = st.session_state.home_input["name"]
                if st.session_state.home_input.get("ects_override"):
                    home_course["ects"] = float(st.session_state.home_input["ects_override"])
                home_course, candidates = _preserve_reviewed_values(home_course, candidates, extracted_candidate_ids)
                local_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
                st.session_state.review_home, st.session_state.review_candidates = home_course, candidates
                st.session_state.review_candidate_ids = list(extracted_candidate_ids)
                st.session_state.review_mode = "Deterministic local extraction (no live Gemini analysis)"
                st.session_state.review_warnings = warnings + candidate_warnings
                st.session_state.completed_extraction_key = extraction_key
                st.session_state.completed_comparison_key = None
                st.session_state.gemini_error = None
                st.session_state.last_extraction_attempt = {
                    "status": "success",
                    "started_at": local_started_at,
                    "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "source": "deterministic local extraction (no Gemini request)",
                    "trigger": "manual local fallback",
                    "key": extraction_key,
                    "error": None,
                }
                st.session_state.fresh_extraction_notice_pending = True
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    if st.session_state.review_home and st.session_state.review_candidates is not None:
        st.divider()
        st.subheader("Review extracted course information")
        st.caption(f"Extraction: {st.session_state.review_mode} · Changes are saved as you edit.")
        if st.session_state.review_warnings:
            for warning in st.session_state.review_warnings:
                st.warning(warning)
        _save_reviewed_course(st.session_state.review_home, "home", "UdL home course")
        for i, course in enumerate(st.session_state.review_candidates):
            with st.container(border=True):
                _save_reviewed_course(course, f"candidate_{i}", f"MENDELU candidate {i+1}")
                refs = course.get("source_refs", [])
                docs = course.get("source_documents", [])
                st.caption("Sources: " + ("; ".join(d["filename"] + " (" + d["file_type"] + ")" for d in docs) if docs else course.get("source", "Pasted text")))
                with st.expander("Inspect source text and references"):
                    st.write("**Source references**")
                    st.write("; ".join(refs) or "No page or section markers available.")
                    st.text_area("Original extracted text", course.get("original_text", ""), height=180, key=f"source_text_{i}", disabled=True)
        st.info(ATTENDANCE_GUIDANCE["text"])
        st.markdown("Absence rules: illness and other obstacles generally need formal justification and supporting evidence within **seven days**. PEF guidance says illness-related absences require a doctor's note; other accepted grounds may exist. See the [university-wide regulation](https://mendelu.cz/en/changes-of-study-requirements/) and [PEF-specific guidance](https://pef.mendelu.cz/student/potrebuji-vyresit/).")
        st.markdown("**Course-specific attendance rules take precedence.** The two-absence allowance above is general exchange-student guidance and must be confirmed for each course.")
        st.subheader("Comparison summary")
        st.write(f"**UdL:** {st.session_state.review_home.get('name') or 'Course name not specified'} · {st.session_state.review_home.get('ects') or 'ECTS not specified'} ECTS")
        st.dataframe([{"Candidate": course.get("name") or f"Candidate {i+1}", "ECTS": course.get("ects") if course.get("ects") is not None else "Not specified", "Assessment": "; ".join(course.get("assessment_methods", [])) or "Not specified", "Attendance": "Course-specific" if course.get("attendance_scope") == "course-specific" else "General guideline; course policy unconfirmed"} for i, course in enumerate(st.session_state.review_candidates)], width="stretch", hide_index=True, alt="Reviewed candidate courses with ECTS, assessment, and attendance details")
        st.caption("The application compares one UdL course with the candidates listed above. Analyse another home course separately.")
        back, compare = st.columns(2)
        with back:
            if st.button("← Back to course documents", width="stretch"):
                st.session_state.step = 2
                st.rerun()
        with compare:
            live_available = gemini_configured()
            live_label = "Run live Gemini comparison" if live_available else "Run deterministic demo comparison"
            current_extraction_key = _extraction_key()
            saved_extraction_key = st.session_state.get("completed_extraction_key")
            stale_review = bool(saved_extraction_key and saved_extraction_key != current_extraction_key)
            if stale_review:
                st.warning("This review was produced by an older extraction pipeline or different documents. Re-extract the documents above before running a comparison.")
            current_comparison_key = _comparison_key()
            cached_comparison = (st.session_state.completed_comparison_key == current_comparison_key
                                 and st.session_state.results is not None)
            comparison_busy = bool(st.session_state.gemini_operation)
            comparison_locked = bool(comparison_busy and st.session_state.gemini_operation.get("phase") == "semantic_comparison")
            retry_interrupted_comparison = False
            if cached_comparison:
                st.info("Comparison results are already complete for these reviewed courses and preferences; no Gemini request was repeated.")
            if comparison_busy:
                active_phase = st.session_state.gemini_operation.get("phase", "Gemini operation")
                st.warning(f"A {active_phase.replace('_', ' ')} operation was marked as running when the page last stopped. It may still be processing. Starting again creates a new request and may use additional quota.")
                if comparison_locked:
                    retry_interrupted_comparison = st.button("Start a new comparison request")
            if retry_interrupted_comparison or st.button(live_label, type="primary", width="stretch", disabled=comparison_busy or cached_comparison or stale_review):
                st.session_state.gemini_error = None
                try:
                    st.session_state.gemini_operation = {"phase": "semantic_comparison", "key": current_comparison_key}
                    with st.status("Comparing course content and student preferences…", expanded=True) as request_status:
                        st.write("Processing can take several minutes, especially when multiple detailed course guides are analyzed.")
                        st.write("No percentage progress is available from the provider. A timeout does not confirm that provider-side processing has stopped; retrying sends a new request.")
                        results, mode = analyze_courses(st.session_state.review_home, st.session_state.review_candidates, _preference_object(), use_gemini=live_available)
                        request_status.update(label="Course comparison is ready", state="complete", expanded=False)
                    st.session_state.results, st.session_state.result_mode = results, mode
                    st.session_state.completed_comparison_key = current_comparison_key
                    st.session_state.step = 3
                    st.rerun()
                except GeminiAnalysisError as exc:
                    _record_gemini_failure("semantic_comparison", exc)
                    st.session_state.gemini_error = exc.category
                    st.error(str(exc))
                finally:
                    st.session_state.gemini_operation = None
        if live_available and st.session_state.gemini_error:
            st.warning("Live comparison failed. Results have not been replaced by demo scores.")
            if st.button("Use deterministic demo comparison instead"):
                with st.spinner("Calculating transparent local demo scores…"):
                    results, mode = analyze_courses(st.session_state.review_home, st.session_state.review_candidates, _preference_object(), use_gemini=False)
                st.session_state.results, st.session_state.result_mode = results, mode
                st.session_state.gemini_error = None
                st.session_state.step = 3
                st.rerun()

elif st.session_state.step == 3:
    st.title("Your Course Recommendations")
    st.markdown('<p class="subtitle">Review academic fit, practical suitability and the evidence behind each result.</p>', unsafe_allow_html=True)
    results = st.session_state.results or []
    st.caption(f"Result mode: **{st.session_state.result_mode}** · Recommendations do not guarantee official academic recognition.")
    best_academic, best_balance, all_ineligible = best_recommendations(results)
    if all_ineligible:
        st.error("No candidate satisfies all mandatory eligibility constraints, which can include a minimum ECTS requirement or an explicit restriction on taking the course during mobility. Missing ECTS cannot be assumed to meet a required minimum.")
    elif results and any(r["academic_score"] is not None for r in results) and all(r["academic_score"] < 40 for r in results if r["academic_score"] is not None):
        st.warning("No candidate currently shows reasonable academic compatibility. Consider different course options.")
    elif results and all(r["academic_status"] == "Insufficient evidence" for r in results):
        st.info("Academic compatibility cannot be reliably scored from the submitted information. Review the evidence and add more detailed course topics or documents.")
    if best_academic or best_balance:
        a, b = st.columns(2, gap="large")
        with a:
            if best_academic:
                with st.container(border=True):
                    st.caption("BEST FEASIBLE ACADEMIC MATCH" if best_academic["academic_relevance"] in {"Strong relationship", "Meaningful relationship"} else "STRONGEST DOCUMENTED ACADEMIC RELATIONSHIP")
                    st.subheader(best_academic["name"])
                    st.metric("Academic compatibility", f"{best_academic['academic_score']}/100")
                    st.caption(f"{best_academic['academic_relevance']} · {best_academic['academic_status']}")
        with b:
            if best_balance:
                with st.container(border=True):
                    st.caption("BEST FEASIBLE BALANCE")
                    st.subheader(best_balance["name"])
                    st.metric("Preference-weighted utility", f"{best_balance['utility_score']}/100")
    if results:
        st.subheader("Candidate comparison")
        table = [{"Rank": i+1, "Course": r["name"], "ECTS": f"{r['ects']:g}" if r["ects"] is not None else "—", "Academic fit": f"{r['academic_score']}/100" if r["academic_score"] is not None else "Insufficient evidence", "Confidence": r["confidence"], "Evidence completeness": f"{r['academic_evidence_completeness']['score']}% · {r['academic_evidence_completeness']['label']}", "Relevance": r["academic_relevance"], "Overlap ECTS": _overlap_label(r), "Erasmus fit": (f"{r['suitability_score']}/100 · provisional ({r['suitability_assessment']['evaluated_count']}/{r['suitability_assessment']['requested_count']})" if r["suitability_score"] is not None and r["suitability_assessment"]["evaluated_count"] < r["suitability_assessment"]["requested_count"] else f"{r['suitability_score']}/100" if r["suitability_score"] is not None else r["suitability_assessment"]["status"]), "Utility": f"{r['utility_score']}" if r["utility_score"] is not None else "—", "Workload": (f"{r['practical_profile']['workload']['total_hours']:g} h · {r['practical_profile']['workload']['hours_per_ects']:g} h/ECTS" if r['practical_profile']['workload']['total_hours'] is not None and r['practical_profile']['workload']['hours_per_ects'] is not None else r['workload']), "Attendance flexibility": r['practical_profile']['attendance']['flexibility'], "Assessment": r['practical_profile']['assessment']['dominant_format'], "Mobility": r["mobility_status"], "Eligible": "Yes" if r["eligible"] is True else r["eligibility_reason"] or "No"} for i,r in enumerate(results)]
        st.dataframe(table, width="stretch", hide_index=True, alt="Candidate course comparison showing academic fit, language suitability, ECTS, and mobility eligibility")
        for i, result in enumerate(results, 1):
            academic_label = f"Academic {result['academic_score']}" if result["academic_score"] is not None else "Academic evidence insufficient"
            suitability_detail = result.get("suitability_assessment") or {}
            suitability_label = (f"Erasmus {result['suitability_score']} provisional ({suitability_detail.get('evaluated_count', 0)}/{suitability_detail.get('requested_count', 0)})"
                                 if result["suitability_score"] is not None and suitability_detail.get("evaluated_count", 0) < suitability_detail.get("requested_count", 0)
                                 else f"Erasmus {result['suitability_score']}" if result["suitability_score"] is not None
                                 else "Erasmus fit cannot be verified")
            with st.expander(f"{i}. {result['name']} · {academic_label} / {suitability_label} · {result['confidence']} confidence", expanded=(i == 1)):
                profile = result["practical_profile"]
                st.markdown("#### Practical course profile")
                st.write(profile["verdict"])
                wl = profile["workload"]
                hours_label = f"{wl['total_hours']:g} h" if wl["total_hours"] is not None else f"{wl['documented_hours']:g} h documented" if wl["documented_hours"] is not None else "Not documented"
                ects_rate = f"{wl['hours_per_ects']:g} h/ECTS" if wl["hours_per_ects"] is not None else "h/ECTS unavailable"
                att_profile = profile["attendance"]
                attendance_label = att_profile["flexibility"]
                if att_profile["minimum_presence_percent"] is not None:
                    attendance_label += f" · {att_profile['minimum_presence_percent']:g}% minimum"
                assessment_profile = profile["assessment"]
                profile_cols = st.columns(6)
                profile_cols[0].metric("Academic compatibility", f"{result['academic_score']}/100" if result['academic_score'] is not None else "Insufficient evidence")
                profile_cols[1].metric("Confidence", result["confidence"])
                profile_cols[2].metric("Evidence completeness", f"{result['academic_evidence_completeness']['score']}%", result['academic_evidence_completeness']['label'])
                suitability_metric_label = (f"Erasmus suitability · provisional ({suitability_detail['evaluated_count']}/{suitability_detail['requested_count']})"
                                             if result["suitability_score"] is not None and suitability_detail["evaluated_count"] < suitability_detail["requested_count"]
                                             else "Erasmus suitability")
                profile_cols[3].metric(suitability_metric_label, f"{result['suitability_score']}/100" if result['suitability_score'] is not None else "Cannot verify")
                profile_cols[4].metric("Workload", hours_label, ects_rate)
                profile_cols[5].metric("Attendance", attendance_label)
                weight_summary = (" · " + ", ".join(f"{name} {share:g}%" for name, share in assessment_profile["weights_by_format"].items())
                                  if assessment_profile["weights_documented"] else " · " + assessment_profile.get("weighting_status", "weighting unavailable"))
                st.caption("Assessment: " + assessment_profile["dominant_format"] + weight_summary)
                if profile["advantages"]:
                    st.write("**Advantages:** " + "; ".join(profile["advantages"]))
                if profile["disadvantages"]:
                    st.write("**Disadvantages:** " + "; ".join(profile["disadvantages"]))
                if profile["unknowns"]:
                    st.caption("Important unknowns: " + ", ".join(profile["unknowns"]))
                st.markdown("#### Academic compatibility")
                st.write(f"Academic relevance: **{result['academic_relevance']}** · assessment **{result['academic_status']}**.")
                st.write(result["academic_match_interpretation"] + ".")
                st.write(result["explanation"])
                if result.get("explanation_origin") == "Locally synthesized from validated Gemini fields":
                    st.caption("Narrative note: Gemini omitted its explanation text; this summary was assembled locally from the validated comparison fields shown below.")
                component_cols = st.columns(6)
                component_labels = {
                    "content": "Content similarity",
                    "topics": "Topic coverage",
                    "outcomes": "Outcomes / assessed skills",
                    "level": "Academic level",
                }
                evidence_dimensions = {
                    "content": "content_similarity",
                    "topics": "topic_coverage",
                    "outcomes": "outcomes_similarity",
                    "level": "level_similarity",
                }
                for col, (name, value) in zip(component_cols, result["academic_components"].items()):
                    effective = result["academic_effective_weights"].get(name)
                    label = component_labels.get(name, name.replace("_", " ").title()) + (f" · {effective:g}% weight" if effective is not None else "")
                    col.metric(label, f"{value:.0f}/100" if value is not None else "Not assessed")
                    evidence_key = evidence_dimensions.get(name, name)
                    for claim in result.get("academic_component_evidence", {}).get(evidence_key, []):
                        col.caption("Evidence: " + claim.get("claim", "") + " — " + ", ".join(claim.get("source_refs", [])))
                outcome_basis = result.get("academic_outcome_evidence_basis") or {}
                if outcome_basis.get("home") or outcome_basis.get("candidate"):
                    home_basis = ", ".join(outcome_basis.get("home") or []) or "none identified"
                    host_basis = ", ".join(outcome_basis.get("candidate") or []) or "none identified"
                    st.caption(f"Outcome / assessed-skills evidence basis: UdL — {home_basis}; MENDELU — {host_basis}.")
                    if outcome_basis.get("is_proxy_comparison"):
                        st.caption("This component uses course-specific assessment objectives and/or explicit intended skills in course aims as proxy evidence; these are not relabelled as formal learning-outcome lists.")
                st.write("**ECTS content overlap (separate from the academic score):** " + _overlap_label(result) + f" · {result['overlap_estimate_method']} · {result['ects_overlap_confidence']} confidence.")
                completeness = result["academic_evidence_completeness"]
                st.caption(f"Academic evidence completeness: {completeness['score']}% · {completeness['label']}. Evidence sources used: " + (", ".join(result.get("academic_evidence_sources_used", [])) or "none"))
                for evidence in result["overlap_evidence"]:
                    st.caption(f"Overlap evidence: {evidence['claim']} — " + ", ".join(evidence.get("source_refs", [])))
                home_coverage = f"{result['home_content_coverage_pct']:.0f}%" if result["home_content_coverage_pct"] is not None else "Not assessed"
                host_relevance = f"{result['host_course_relevance_pct']:.0f}%" if result["host_course_relevance_pct"] is not None else "Not assessed"
                st.write(f"Home-course content covered: **{home_coverage}** · host-course content relevant: **{host_relevance}**.")
                st.caption("Overlap method: " + result["overlap_methodology"])
                if completeness.get("missing_fields"):
                    st.caption("Evidence fields not available: " + "; ".join(completeness["missing_fields"]) + ".")
                if result["academic_components_unavailable"]:
                    st.caption("Components not assessed: " + ", ".join(result["academic_components_unavailable"]))
                    for component, reason in result.get("academic_component_reasons", {}).items():
                        st.caption(f"{component.title()} not assessed — {reason}")
                if result["confidence_factors"]:
                    st.caption("Confidence limits: " + " ".join(result["confidence_factors"]))
                topic_component_assessed = result.get("academic_components", {}).get("topics") is not None
                if topic_component_assessed:
                    st.markdown("**Overlapping topics:** " + (", ".join(result["overlap_topics"]) or "No clear overlap established."))
                    st.markdown("**Partially related topics:** " + (", ".join(result.get("partial_overlap_topics", [])) or "None specifically identified."))
                else:
                    st.markdown("**Conceptual matches from available course aims:** " + (", ".join(result["overlap_topics"]) or "No clear conceptual overlap established."))
                    st.markdown("**Partially related concepts from course aims:** " + (", ".join(result.get("partial_overlap_topics", [])) or "None specifically identified."))
                    st.caption("These are aim-level conceptual matches, not a topic-by-topic coverage assessment; detailed topic coverage is not assessed for this candidate.")
                candidate_topic_status = str((result.get("course") or {}).get("topic_detail_status") or "").casefold()
                if "unavailable in supplied language version" in candidate_topic_status:
                    missing_topic_heading = "Important topics not evidenced in the supplied candidate language version:"
                    st.caption("The MENDELU source states that detailed course content has not been saved in the supplied language version. These are verification gaps, not proof that the topics are absent from the complete course.")
                else:
                    missing_topic_heading = "Important topics not documented in supplied candidate course content:"
                st.markdown(f"**{missing_topic_heading}** " + (", ".join(result["missing_topics"]) or "No specific topic gaps identified from available evidence."))
                st.markdown("**Unrelated candidate areas:** " + (", ".join(result.get("unrelated_areas", [])) or "None specifically identified."))
                st.markdown("**Differences in learning outcomes / assessed skills:** " + ("; ".join(result["outcome_differences"]) or "No specific difference identified, or insufficient outcome/skill evidence to compare."))
                st.markdown("#### Erasmus suitability")
                st.write((f"Suitability **{result['suitability_score']}/100**" if result["suitability_score"] is not None else "Suitability cannot be verified") + (f" · utility **{result['utility_score']}/100** ({result['utility_basis']})." if result["utility_score"] is not None else ". Utility is unavailable without an academic score."))
                suitability_detail = result["suitability_assessment"]
                st.caption(f"Preference criteria evaluated: {suitability_detail['evaluated_count']} of {suitability_detail['requested_count']} selected · {suitability_detail['status']}.")
                if suitability_detail["not_evaluated_criteria"]:
                    st.caption("Cannot verify: " + ", ".join(suitability_detail["not_evaluated_criteria"]))
                if suitability_detail["effective_weights"]:
                    st.caption("Effective preference weights: " + "; ".join(f"{name} {weight:g}%" for name, weight in suitability_detail["effective_weights"].items()))
                language_distribution = result["course"].get("teaching_language_distribution")
                if language_distribution:
                    language_summary = ", ".join(f"{item.get('name') or item.get('code')} {item.get('percentage', 'share unknown')}%" for item in language_distribution.get("languages", [])) or "No verified languages"
                    st.caption("Teaching languages: " + language_summary + (" · complete distribution" if language_distribution.get("is_complete") else " · incomplete or unverified distribution"))
                if result["course"].get("teaching_language_origin"):
                    st.caption("Teaching-language source: " + result["course"]["teaching_language_origin"])
                st.write(f"Mobility status: **{result['mobility_status']}**" + (f" · suitability adjustment: −{result['mobility_penalty']} points for ‘Not recommended’." if result["mobility_penalty"] else "."))
                if result.get("mobility_conditions"):
                    st.info("Mobility conditions from the syllabus: " + result["mobility_conditions"])
                st.markdown("#### Difficulty and workload")
                st.write(f"Difficulty: **{result['difficulty']}**. " + ("; ".join(result["difficulty_reasons"]) or "No documented basis to estimate difficulty."))
                st.write(f"Workload: **{result['workload']}**. " + ("; ".join(result["workload_reasons"]) or "No documented basis to estimate workload."))
                workload = result["workload_comparison"]
                if workload["home_hours"] is not None or workload["candidate_hours"] is not None:
                    def workload_side(label: str, hours: float | None, scope: str | None, ects: float | None, rate: float | None) -> str:
                        if hours is None:
                            return f"{label}: hours not documented ({scope or 'scope not specified'})"
                        scope_label = scope or "scope not specified"
                        ects_label = f"{ects:g} ECTS" if ects is not None else "ECTS not documented"
                        rate_label = f" · {rate:.1f} h/ECTS" if rate is not None else ""
                        return f"{label}: {hours:g} h ({scope_label}; {ects_label}{rate_label})"
                    st.write(workload_side("UdL", workload["home_hours"], workload["home_scope"], workload["home_ects"], workload["home_hours_per_ect"]) + ".")
                    st.write(workload_side("MENDELU", workload["candidate_hours"], workload["candidate_scope"], workload["candidate_ects"], workload["candidate_hours_per_ect"]) + ".")
                    workload_sources = result["practical_profile"]["workload"].get("source_evidence") or []
                    for evidence in workload_sources:
                        if evidence.get("source_ref"):
                            st.caption(f"Workload source: {evidence.get('method', 'documented hours')} · {evidence['source_ref']}")
                    if workload["hours_comparable"] and workload["hours_difference"] is not None:
                        st.write(f"Comparable total-hour difference: **{workload['hours_difference']:+g} h**.")
                    else:
                        st.info("The documented hour totals cannot be directly compared because their scopes are missing or different.")
                    if workload["intensity_comparable"] and workload["hours_per_ect_difference_percent"] is not None:
                        st.write(f"Workload intensity difference: **{workload['hours_per_ect_difference_percent']:+.1f}% per ECTS**.")
                    elif workload["home_hours_per_ect"] is None or workload["candidate_hours_per_ect"] is None:
                        st.caption("A per-ECTS intensity comparison is unavailable because hours or positive ECTS are missing.")
                    elif not workload["scope_match"]:
                        st.caption("Hours per ECTS are shown for each course, but their workload scopes differ and cannot be compared directly.")
                st.markdown("#### Assessment and attendance")
                st.write(f"Assessment format: {assessment_profile['dominant_format']} · {assessment_profile.get('weighting_status', 'Weighting unavailable')}.")
                for requirement in assessment_profile.get("minimum_pass_requirements", []):
                    threshold = requirement.get("minimum_percent")
                    points = requirement.get("minimum_points")
                    available = requirement.get("points_available")
                    label = f"{threshold:g}% minimum" if isinstance(threshold, (int, float)) else "Minimum threshold"
                    if points is not None and available is not None:
                        label += f" ({points:g}/{available:g} points)"
                    st.caption(f"Pass requirement — {requirement.get('label') or 'Assessment'}: {label}. Not a final-grade weighting.")
                    if requirement.get("conditions"):
                        st.write("Requirement details: " + str(requirement["conditions"]))
                    if requirement.get("source_refs"):
                        _render_source_list(requirement["source_refs"])
                for component in assessment_profile.get("components", []):
                    code_label = f"{component['activity_code']} — " if component.get("activity_code") else ""
                    weight_label = (f"{component['weight_percent']:g}%" if assessment_profile["weights_documented"] and component.get("weight_percent") is not None
                                    else "weight not displayed because the distribution is incomplete" if component.get("weight_percent") is not None
                                    else "weight not stated")
                    ref_label = "; ".join(component.get("source_refs") or []) or "source reference unavailable"
                    st.caption(f"{code_label}{component.get('label') or 'Assessment component'} · {component['category']} · {weight_label}")
                    details = []
                    if component.get("status"):
                        details.append("Status: " + str(component["status"]))
                    if component.get("date"):
                        details.append("Date / period: " + str(component["date"]))
                    if component.get("minimum_score"):
                        details.append("Minimum score: " + str(component["minimum_score"]))
                    if component.get("conditions"):
                        details.append("Requirements: " + str(component["conditions"]))
                    if component.get("reviewed_by_student"):
                        details.append(component.get("manual_review_provenance") or "Student-reviewed information")
                    details.append("Source: " + ref_label)
                    st.write(" · ".join(details))
                assessment_refs = profile["assessment"].get("source_refs", [])
                if assessment_refs:
                    st.caption("Assessment source: " + "; ".join(assessment_refs))
                if profile["assessment"].get("weighting_status") not in {"Complete", "Weighting not stated"}:
                    st.caption("Assessment weighting: " + profile["assessment"].get("weighting_status", "unavailable"))
                att = result["attendance"]
                if att["display"]:
                    st.info(att["display"])
                else:
                    st.write(f"Course-specific rule: mandatory **{att['mandatory']}**; maximum absences **{att['max_absences'] if att['max_absences'] is not None else 'not specified'}**; frequency **{att['frequency'] or 'not specified'}**.")
                for condition in (att.get("requirement"), (f"At least {att['active_participations']} active computer-lab participations are required." if att.get("active_participations") else None), att.get("late_arrival_rule")):
                    if condition:
                        st.write(condition)
                if result["course"].get("examination_requirements"):
                    st.write("Examination requirements: " + result["course"]["examination_requirements"])
                st.caption("Absence guidance: " + att["justification_guidance"])
                if att.get("justification_scope") == "course-specific" and att.get("justification_sources"):
                    st.caption("Absence justification source: " + "; ".join(str(source) for source in att["justification_sources"]))
                if att.get("sources"):
                    st.caption("Attendance source: " + "; ".join(str(source) for source in att["sources"]))
                st.markdown("#### Challenges, warnings and missing information")
                messages = result["warnings"] + ([result["eligibility_reason"]] if result["eligibility_reason"] else [])
                st.write("; ".join(dict.fromkeys(messages)) or "No specific disadvantage identified from the submitted information.")
                st.markdown("#### Source evidence")
                if result["evidence"]:
                    for evidence in result["evidence"]:
                        refs = ", ".join(evidence.get("source_refs", [])) or "No source reference supplied"
                        st.write(f"- {evidence['claim']} — *{refs}*")
                with st.expander("Inspect extracted course information and sources"):
                    st.json(result["course"])
                    st.markdown("**Attendance policy sources**")
                    _render_source_list(att["sources"])
                    st.markdown("**Absence justification guidance sources**")
                    _render_source_list(att["justification_sources"])
                diagnostics = result.get("gemini_diagnostics") or {}
                if any(diagnostics.values()):
                    with st.expander("Developer audit: source → Gemini request → merge"):
                        st.caption("The field maps below describe the exact structured course fields submitted to each Gemini phase. Full sanitized prompts and structured responses are stored only when ERASMUS_DEBUG_GEMINI_AUDIT=1 is enabled before the request.")
                        for phase in ("prepare_courses", "semantic_comparison"):
                            info = diagnostics.get(phase) or {}
                            if not info:
                                continue
                            st.markdown(f"**{phase.replace('_', ' ').title()}**")
                            token_note = f" · ~{info.get('payload_token_estimate')} tokens (rough chars/4 estimate)" if info.get("payload_token_estimate") is not None else ""
                            st.write(f"Status: **{info.get('status', 'not recorded')}** · model: {info.get('model', '—')} · {info.get('payload_chars', '—')} characters · {info.get('payload_kb', '—')} KB{token_note} · {info.get('attempts', '—')} attempt(s) · {info.get('duration_seconds', '—')} s.")
                            st.caption(f"Response validation: {info.get('response_status', 'not recorded')} · returned fields: {', '.join(info.get('response_fields', [])) or 'not recorded'}.")
                            field_audit = info.get("payload_field_audit") or {}
                            if field_audit:
                                for side, records in field_audit.items():
                                    if side == "home":
                                        st.markdown("_Home course fields included_")
                                        rows = [{"Field": key, "Included": "Yes" if value.get("available") else "No / unavailable", "Items": value.get("item_count"), "Source refs": "; ".join(value.get("source_refs") or [])} for key, value in records.items()]
                                        st.dataframe(rows, hide_index=True, width="stretch")
                                    elif side == "candidates":
                                        for candidate_index, candidate_fields in enumerate(records):
                                            if candidate_index == result.get("candidate_index"):
                                                st.markdown(f"_Candidate {candidate_index + 1} fields included_")
                                                rows = [{"Field": key, "Included": "Yes" if value.get("available") else "No / unavailable", "Items": value.get("item_count"), "Source refs": "; ".join(value.get("source_refs") or [])} for key, value in candidate_fields.items()]
                                                st.dataframe(rows, hide_index=True, width="stretch")
                            if info.get("merge_audit"):
                                st.markdown("_Extraction merge decisions_")
                                merge_keys = ["home", f"candidate_{result.get('candidate_index', 0)}"]
                                for merge_key in merge_keys:
                                    audit = info["merge_audit"].get(merge_key) or {}
                                    if audit:
                                        st.caption(merge_key.replace("_", " ").title() + " · parser: " + str(audit.get("source_parser")))
                                        decisions = audit.get("field_decisions") or {}
                                        st.dataframe([{"Field": field, **values} for field, values in decisions.items()], hide_index=True, width="stretch")
                            request_audit = info.get("request_audit")
                            if request_audit:
                                with st.expander(f"Inspect sanitized {phase.replace('_', ' ')} request and response"):
                                    st.json(request_audit)
                        candidate_audit = diagnostics.get("candidate_extraction_audit")
                        if candidate_audit:
                            st.markdown("_Merged candidate profile audit_")
                            st.json(candidate_audit)
                        if not any((diagnostics.get(phase) or {}).get("request_audit") for phase in ("prepare_courses", "semantic_comparison")):
                            st.info("No full request/response snapshot was retained for this run. Set ERASMUS_DEBUG_GEMINI_AUDIT=1 before starting the next comparison to capture the sanitized prompt and structured response. API keys are never included in the audit.")
        comparison_json = build_comparison_json(st.session_state.review_home, st.session_state.prefs, st.session_state.result_mode, results)
        st.download_button("Download comparison (JSON)", comparison_json, file_name="erasmus-course-comparison.json", mime="application/json")
    back, fresh = st.columns(2)
    with back:
        if st.button("← Modify Courses", width="stretch"):
            st.session_state.step = 2
            st.rerun()
    with fresh:
        if st.button("Start a New Comparison", width="stretch"):
            st.session_state.confirm_new = True
    if st.session_state.confirm_new:
        st.warning("Starting over clears your preferences, uploaded course documents and results. Continue?")
        yes, no = st.columns(2)
        with yes:
            if st.button("Yes, start a new comparison", type="primary", width="stretch"):
                st.session_state.clear()
                st.rerun()
        with no:
            if st.button("Cancel", width="stretch"):
                st.session_state.confirm_new = False
                st.rerun()

st.markdown('<p class="notice">UdL → MENDELU · Verify course details and recognition with your academic coordinators.</p>', unsafe_allow_html=True)
