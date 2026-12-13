"""Regenerate the deterministic source and Gemini-payload audit from real syllabus fixtures.

This script does not read .env, does not call Gemini, and does not store raw HTML text.
Run from the repository root with: python audit/generate_pipeline_payload_audit.py
"""
from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import advisor

FIXTURES = ROOT / "tests" / "fixtures" / "ai_academic_regression"
OUTPUT = Path(__file__).with_name("pipeline_payload_audit.json")

SOURCES = {
    "home": ("udl_artificial_intelligence.htm", "UdL", "INTEL·LIGÈNCIA ARTIFICIAL _ Guia docent - Universitat de Lleida (UdL).htm"),
    "candidates": [
        ("machine_learning.htm", "MENDELU", "Course syllabus ENA-SU - Machine Learning (FBE - WS 2026_2027).htm"),
        ("computer_networks.htm", "MENDELU", "Course syllabus EBA-PS - Computer Networks (FBE - WS 2026_2027).htm"),
        ("computability_complexity.htm", "MENDELU", "Course syllabus ENA-VAS - Computability and Complexity (FBE - WS 2026_2027).htm"),
        ("artificial_intelligence.htm", "MENDELU", "Course syllabus ENA-AI - Artificial Intelligence (FBE - WS 2026_2027).htm"),
    ],
}

AUDITED_FIELDS = (
    "name", "university", "course_code", "description", "course_aim",
    "course_content_source_text", "topic_detail_status", "topics", "topic_groups",
    "learning_outcomes", "programme_competencies", "assessment_objectives",
    "academic_level", "degree_programmes", "ects", "expected_student_hours",
    "workload_hours_scope", "assessment_methods", "assessment_components",
    "minimum_pass_requirements", "mobility_status", "mobility_source_text",
    "mobility_conditions", "source_refs",
)


def load_course(fixture_name: str, university: str, source_filename: str) -> dict[str, Any]:
    path = FIXTURES / fixture_name
    document = advisor.extract_uploaded_document(path.read_bytes(), source_filename)
    return advisor.combine_course_sources(document, "", university)


def course_record(course: dict[str, Any], source_file: str) -> dict[str, Any]:
    availability = advisor._field_availability(course)
    fields: dict[str, Any] = {}
    for key in AUDITED_FIELDS:
        if key in course:
            fields[key] = course[key]
        else:
            fields[key] = None
    return {
        "source_file": source_file,
        "parser": course.get("source_specific_parser"),
        "fields": fields,
        "field_availability": availability,
        "notes": {
            "raw_document_text_included": False,
            "source_provenance_note": "Values and references are parser outputs; original full HTML text is intentionally omitted.",
        },
    }


def main() -> None:
    home_fixture, home_university, home_source_name = SOURCES["home"]
    home = load_course(home_fixture, home_university, home_source_name)
    candidates = [load_course(fixture, university, source_name)
                  for fixture, university, source_name in SOURCES["candidates"]]
    extraction_payload = advisor.build_course_extraction_payload(home, candidates)
    semantic_profiles_payload = advisor.build_semantic_comparison_payload(home, candidates)
    semantic_candidate_requests = []
    for index, candidate_payload in enumerate(semantic_profiles_payload["candidates"]):
        exact_request_payload = {
            "home": semantic_profiles_payload["home"],
            "host_candidate": candidate_payload,
            "candidate_number": index + 1,
        }
        serialized_request = json.dumps(exact_request_payload, ensure_ascii=False, separators=(",", ":"))
        semantic_candidate_requests.append({
            "candidate_index": index,
            "candidate_name": candidate_payload.get("name"),
            "json_character_count": len(serialized_request),
            "approximate_token_count_chars_div_4": (len(serialized_request) + 3) // 4,
            "exact_structured_json": exact_request_payload,
        })
    aggregate_semantic_chars = sum(item["json_character_count"] for item in semantic_candidate_requests)

    historical_path = FIXTURES / "erasmus-course-comparison-4.json"
    historical = json.loads(historical_path.read_text(encoding="utf-8"))
    historical_results = []
    for result in historical.get("results", []):
        profile = result.get("course") or {}
        historical_results.append({
            "candidate_index": result.get("candidate_index"),
            "name": result.get("name"),
            "academic_score": result.get("academic_score"),
            "academic_relevance": result.get("academic_relevance"),
            "confidence": result.get("confidence"),
            "suitability_score": result.get("suitability_score"),
            "suitability_assessment": result.get("suitability_assessment"),
            "explanation": result.get("explanation"),
            "profile_fields": {key: profile.get(key) for key in (
                "description", "course_aim", "topics", "topic_groups", "learning_outcomes",
                "academic_level", "ects", "expected_student_hours", "workload_hours_scope",
                "assessment_components", "minimum_pass_requirements", "mobility_status",
                "mobility_source_text", "mobility_conditions", "assessment_manual_override",
            )},
            "gemini_diagnostics": result.get("gemini_diagnostics"),
        })

    extraction_json = json.dumps(extraction_payload, ensure_ascii=False, separators=(",", ":"))

    output = {
        "audit_schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "execution_scope": {
            "live_gemini_called": False,
            "gemini_api_key_read": False,
            "automated_test_gemini_calls": "mocked only",
            "historical_actual_prompt_available": False,
            "historical_structured_gemini_response_available": False,
            "important_distinction": (
                "The request payload snapshots below are the exact structured JSON objects returned by the current request builders. "
                "They are not represented as a historical Gemini request. The previous comparison JSON retained payload sizes/status "
                "but did not retain the old full prompt or structured response."
            ),
        },
        "source_files": {
            "home": {"filename": home_source_name, "fixture_alias": home_fixture,
                     "sha256": hashlib.sha256((FIXTURES / home_fixture).read_bytes()).hexdigest()},
            "candidates": [{"filename": source_name, "fixture_alias": fixture,
                            "sha256": hashlib.sha256((FIXTURES / fixture).read_bytes()).hexdigest()}
                           for fixture, _, source_name in SOURCES["candidates"]],
            "historical_comparison": historical_path.name,
            "source_provenance_note": "Fixture files are byte-preserving copies of the user-supplied syllabus HTML; parser source references retain the original syllabus filenames.",
        },
        "current_parser_profiles": {
            "home": course_record(home, home_source_name),
            "candidates": [course_record(course, source[2]) for course, source in zip(candidates, SOURCES["candidates"])],
        },
        "current_gemini_request_payloads": {
            "prepare_courses": {
                "request_builder": "advisor.build_course_extraction_payload",
                "json_character_count": len(extraction_json),
                "approximate_token_count_chars_div_4": (len(extraction_json) + 3) // 4,
                "exact_structured_json": extraction_payload,
            },
            "semantic_comparison": {
                "request_strategy": "one home profile and one host candidate per independent request",
                "profile_builder": "advisor.build_semantic_comparison_payload",
                "candidate_request_count": len(semantic_candidate_requests),
                "aggregate_json_character_count": aggregate_semantic_chars,
                "aggregate_approximate_token_count_chars_div_4": (aggregate_semantic_chars + 3) // 4,
                "candidate_requests": semantic_candidate_requests,
                "response_contract": "SemanticCandidateJudgement; compact scores and topic lists only; no source refs/evidence objects or ECTS overlap estimate",
            },
        },
        "historical_comparison_4": {
            "mode": historical.get("mode"),
            "home_course": {
                "name": historical.get("home_course", {}).get("name"),
                "course_code": historical.get("home_course", {}).get("course_code"),
                "ects": historical.get("home_course", {}).get("ects"),
                "description": historical.get("home_course", {}).get("description"),
                "assessment_manual_override": historical.get("home_course", {}).get("assessment_manual_override"),
                "assessment_components": historical.get("home_course", {}).get("assessment_components"),
            },
            "results": historical_results,
            "interpretation_limit": (
                "These are the historic exported results. They show final/merged values and request metadata, not the exact old "
                "Gemini input or response. Stage attribution beyond the confirmed prior code paths is therefore qualified in PIPELINE_AUDIT.md."
            ),
        },
        "field_flow_contract": {
            "source_to_parser": "Original HTML fixtures are parsed by extract_uploaded_document and combine_course_sources.",
            "parser_to_extraction_request": "prepare_courses serializes build_course_extraction_payload(home, candidates) under INPUT JSON.",
            "parser_to_semantic_request": "_semantic_comparison uses build_semantic_comparison_payload and serializes one {home, host_candidate, candidate_number} object per Gemini request; each request contains exactly one host candidate.",
            "gemini_to_pydantic": "_gemini_generate validates the structured JSON response using the supplied Pydantic response model.",
            "merge": "prepare_courses passes validated Gemini fields through _merge_extracted_fields and records _merge_audit decisions.",
            "manual_review": "reconcile_reviewed_course refreshes parser-owned evidence and restores only explicit manual_review_overrides; assessment rows are reconciled by stable identity and removed-row tombstones.",
            "final_outputs": "analyze_courses adds semantic/scoring results; build_comparison_json serializes home profile and results, including per-candidate Gemini diagnostics.",
        },
    }
    OUTPUT.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")
    print(f"Extraction payload: {len(extraction_json):,} chars")
    print(f"Semantic candidate requests: {len(semantic_candidate_requests)}; aggregate {aggregate_semantic_chars:,} chars")


if __name__ == "__main__":
    main()
