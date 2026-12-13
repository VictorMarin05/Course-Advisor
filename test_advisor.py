"""Automated tests for extraction, attendance policy, utility scoring, and Streamlit navigation."""
import json
import os
import sys
import types
import unittest
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pymupdf as fitz

from advisor import (
    ATTENDANCE_GUIDANCE,
    GeminiAnalysisError,
    GeminiSmokeResponse,
    _gemini_generate,
    _parse_gemini_json_output,
    _gemini_provider_schema,
    _classify_provider_error,
    _preference_fit,
    _preference_fit_details,
    _assessment_fit,
    _assessment_profile,
    _attendance_fit,
    _merge_extracted_fields,
    assessment_component_identity,
    build_course_extraction_payload,
    build_semantic_comparison_payload,
    reconcile_assessment_components,
    reconcile_reviewed_course,
    _workload_comparison,
    _workload_fit,
    _practical_profile,
    analyze_courses,
    attendance_details,
    best_recommendations,
    build_comparison_json,
    combine_course_sources,
    extract_html_text,
    extract_pdf_document,
    extract_uploaded_document,
    extract_course,
    parse_mendelu_html,
    parse_udl_html,
    prepare_bulk_candidate_records,
    prepare_courses,
    run_gemini_smoke_test,
)
from models import Preferences

# Gemini request/retry tests mock the client and do not require the external SDK.
# Provide a narrow test-only namespace when the package is not installed locally.
try:
    from google import genai as _google_genai  # noqa: F401
except ImportError:
    try:
        import google as _google_package
    except ImportError:
        _google_package = types.ModuleType("google")
        _google_package.__path__ = []
        sys.modules["google"] = _google_package
    _genai_stub = types.ModuleType("google.genai")
    _genai_stub.Client = None
    sys.modules["google.genai"] = _genai_stub
    _google_package.genai = _genai_stub


def make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def home_course() -> dict:
    return {"name": "Marketing Strategy", "university": "UdL", "ects": 6, "description": "marketing strategy analytics", "learning_outcomes": ["analyze marketing strategy"], "topics": ["marketing strategy analytics"], "source_refs": ["home.pdf · PDF page 1"], "original_text": "marketing strategy analytics", "source_text": "marketing strategy analytics"}


def candidate(name="Candidate A", **overrides) -> dict:
    data = {"name": name, "university": "MENDELU", "ects": 6, "description": "marketing strategy analytics", "learning_outcomes": ["analyze marketing strategy"], "topics": ["marketing strategy analytics"], "assessment_methods": ["Final examination"], "workload_description": "Moderate workload", "teaching_language": "English", "semester": "Autumn", "attendance_mandatory": "Yes", "attendance_max_absences": 2, "source_refs": ["host.html · section: Topics"], "original_text": "marketing strategy analytics", "source_text": "marketing strategy analytics"}
    data.update(overrides)
    return data


def semantic_model(index=0, **overrides) -> dict:
    data = {"candidate_index": index, "content_similarity": 80, "outcomes_similarity": 75, "topic_coverage": 70,
        "level_similarity": 70, "ects_compatibility": 100, "academic_relevance": "Meaningful relationship",
        "overlapping_host_ects_estimate": 4, "overlapping_host_ects_min": 3.5, "overlapping_host_ects_max": 4.5,
        "overlap_estimate_method": "Model-based estimate", "home_content_coverage_pct": 65,
        "host_course_relevance_pct": 50, "overlap_methodology": "Structured topic comparison; range reflects uncertain topic weighting.",
        "overlap_evidence": [{"claim": "Candidate topics show relevant content", "source_refs": ["host.html · section: Topics"]}],
        "overlap_topics": ["marketing strategy"], "missing_topics": ["analytics lab not documented in the supplied syllabus"],
        "outcome_differences": [], "explanation": "Partial relationship supported by supplied topic evidence.",
        "difficulty": "Unknown", "difficulty_reasons": [], "workload": "Unknown", "workload_reasons": [],
        "challenges": [], "evidence": [{"claim": "Relevant strategy topics are listed", "source_refs": ["host.html · section: Topics"]}], "confidence": "Medium"}
    data.update(overrides)
    return data


class DocumentExtractionTests(unittest.TestCase):
    def test_pdf_pages_and_source_references_are_preserved(self):
        doc = extract_pdf_document(make_pdf(["Course title\nTopics: marketing", "Learning outcomes: analyse markets"]), "test.pdf")
        self.assertIn("test.pdf · PDF page 1", doc["original_text"])
        self.assertIn("test.pdf · PDF page 2", doc["original_text"])
        self.assertEqual(len(doc["source_refs"]), 2)

    def test_invalid_empty_and_scanned_pdf_errors_are_distinct(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            extract_pdf_document(b"")
        with self.assertRaisesRegex(ValueError, "not a readable PDF"):
            extract_pdf_document(b"not a pdf")
        image_doc = fitz.open()
        page = image_doc.new_page()
        page.draw_rect(fitz.Rect(20, 20, 200, 200), color=(0, 0, 0))
        scanned = image_doc.tobytes()
        image_doc.close()
        with self.assertRaisesRegex(ValueError, "No selectable text"):
            extract_pdf_document(scanned)

    def test_html_extracts_sections_lists_and_header_row_relationships(self):
        html = """<html><nav>ignore nav</nav><main><h1>Marketing</h1><p>Overview</p><h2>Assessment</h2><ul><li>Final test</li></ul><table><tr><th>Topic</th><th>Hours</th></tr><tr><td>Analytics</td><td>12</td></tr></table><script>alert('no')</script><footer>ignore footer</footer></main></html>"""
        text, refs = extract_html_text(html, "syllabus.htm")
        self.assertIn("Marketing", text)
        self.assertIn("Topic: Analytics; Hours: 12", text)
        self.assertIn("Final test", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("ignore nav", text)
        self.assertTrue(any("Table 1" in ref for ref in refs))

    def test_upload_supports_both_html_extensions_and_rejects_other_types(self):
        for filename in ("course.html", "course.htm"):
            doc = extract_uploaded_document(b"<h1>Economics</h1><p>Topics: markets</p>", filename)
            self.assertEqual(doc["file_type"], "html")
        with self.assertRaises(ValueError):
            extract_uploaded_document(b"x", "course.docx")

    def test_bulk_candidate_import_keeps_valid_files_and_skips_duplicates_and_bad_files(self):
        fixtures = Path(__file__).parent / "tests" / "fixtures" / "mendelu"
        one = (fixtures / "business_intelligence.htm").read_bytes()
        two = (fixtures / "econometrics_2.htm").read_bytes()
        records, errors, duplicates, hashes, next_id = prepare_bulk_candidate_records(
            [("bi.htm", one), ("bad.pdf", b"not a PDF"), ("econometrics.htm", two), ("duplicate.htm", one)], set(), 7)
        self.assertEqual([item[0] for item in records], [7, 8])
        self.assertEqual([item[1]["upload"]["name"] for item in records], ["bi.htm", "econometrics.htm"])
        self.assertEqual(len(errors), 1)
        self.assertEqual(duplicates, ["duplicate.htm"])
        self.assertEqual(len(hashes), 2)
        self.assertEqual(next_id, 9)

    def test_raw_html_and_additional_notes_are_combined_without_exact_duplication(self):
        html = "<h1>Finance</h1><p>ECTS: 6</p><table><tr><th>Topic</th></tr><tr><td>Accounting</td></tr></table>"
        document = extract_uploaded_document(html.encode(), "course.html")
        course = combine_course_sources(document, "Additional note: group work required", "MENDELU")
        self.assertEqual(course["ects"], 6)
        self.assertEqual(len(course["source_documents"]), 2)
        self.assertIn("Additional note", course["original_text"])
        duplicate = combine_course_sources(document, "Finance ECTS 6 Accounting", "MENDELU")
        self.assertEqual(len(duplicate["source_documents"]), 1)
        raw_html = combine_course_sources(None, "<h1>Strategy</h1><p>Topics: market analysis</p>", "UdL")
        self.assertIn("market analysis", raw_html["original_text"])

    def test_mixed_pdf_html_and_pasted_text_are_kept_as_separate_sources(self):
        pdf = extract_uploaded_document(make_pdf(["Management\nECTS: 6\nTopics: Strategy"]), "home.pdf")
        home = combine_course_sources(pdf, "Additional outcome: evaluate market strategy", "UdL")
        html = extract_uploaded_document(b"<h1>International Marketing</h1><table><tr><th>Topic</th></tr><tr><td>Strategy</td></tr></table>", "host.htm")
        first = combine_course_sources(html, "Notes: project work", "MENDELU")
        second = combine_course_sources(None, "Finance\nTopics: accounting analysis", "MENDELU")
        self.assertEqual(home["source_documents"][0]["file_type"], "pdf")
        self.assertEqual(first["source_documents"][0]["file_type"], "html")
        self.assertEqual(second["source_documents"][0]["file_type"], "text")
        self.assertEqual(len([home, first, second]), 3)

    def test_course_attendance_fields_detect_two_absences_and_medical_evidence(self):
        course = combine_course_sources(None, "Course\nAttendance: mandatory\nMaximum 2 absences. A doctor's note is required within 7 days.", "MENDELU")
        self.assertEqual(course["attendance_mandatory"], "Yes")
        self.assertEqual(course["attendance_max_absences"], 2)
        self.assertEqual(course["medical_certificate_required"], "Yes")
        self.assertEqual(course["absence_justification_deadline_days"], 7)

    def test_incidental_presence_and_illness_mentions_do_not_create_attendance_policy(self):
        course = extract_course("Course title\nIllness may justify a missed assessment. Presence is discussed in the course overview.", "manual text", "UdL")
        self.assertEqual(course["attendance_mandatory"], "Not specified")
        self.assertIsNone(course["attendance_max_absences"])

    def test_only_explicit_ects_labels_supply_ects_and_invalid_values_are_preserved(self):
        invalid = extract_course("Course title\nECTS: 95\nWorkload: 224 hours", "manual text", "UdL")
        self.assertIsNone(invalid["ects"])
        self.assertEqual(invalid["source_ects_raw"], "95")
        self.assertIn("outside the allowed 0–60 range", invalid["ects_warning"])
        workload_only = extract_course("Course title\nTotal student workload: 224 hours\nAssessment: 6 tests", "manual text", "MENDELU")
        self.assertIsNone(workload_only["ects"])


class MendeluGuideRegressionTests(unittest.TestCase):
    FIXTURES = Path(__file__).parent / "tests" / "fixtures" / "mendelu"

    def load_course(self, filename: str) -> dict:
        doc = extract_uploaded_document((self.FIXTURES / filename).read_bytes(), filename)
        return combine_course_sources(doc, "", "MENDELU")

    def test_business_intelligence_ects_workload_and_mobility_status(self):
        course = self.load_course("business_intelligence.htm")
        self.assertEqual((course["name"], course["ects"], course["expected_student_hours"]), ("Business Intelligence", 8.0, 224.0))
        self.assertEqual(course["mobility_status"], "Not recommended")
        self.assertIn("course code:", course["original_text"].lower())
        self.assertNotIn("Row 1: Course code", course["original_text"])
        self.assertNotIn("Course code::", course["original_text"])

    def test_econometrics_mobility_restriction_excludes_course(self):
        course = self.load_course("econometrics_2.htm")
        self.assertEqual((course["name"], course["ects"], course["expected_student_hours"]), ("Econometrics 2", 6.0, 168.0))
        self.assertEqual(course["mobility_status"], "Cannot be taken during mobility")
        results, _ = analyze_courses(home_course(), [course], Preferences(), use_gemini=False)
        self.assertIs(results[0]["eligible"], False)
        self.assertIn("cannot be taken during mobility", results[0]["eligibility_reason"])
        self.assertEqual(course["required_active_participations"], 9)
        self.assertIn("more than 30 minutes", course["late_arrival_absence_rule"])
        self.assertIn("10 out of 20", course["examination_requirements"])
        self.assertIn("40 out of 80", course["examination_requirements"])
        self.assertIsNone(course["attendance_max_absences"])

    def test_microeconomics_mobility_is_unknown_and_remains_distinct(self):
        course = self.load_course("microeconomics_2.htm")
        self.assertEqual((course["name"], course["ects"], course["expected_student_hours"]), ("Microeconomics 2", 6.0, 168.0))
        self.assertEqual(course["mobility_status"], "Unknown")
        results, _ = analyze_courses(home_course(), [course], Preferences(), use_gemini=False)
        self.assertIs(results[0]["eligible"], True)
        self.assertTrue(any("availability is not stated" in warning for warning in results[0]["warnings"]))
        self.assertEqual(course["attendance_mandatory"], "Yes")
        self.assertIn("60%", course["attendance_requirement"])
        self.assertIn("30 out of 50", course["examination_requirements"])

    def test_not_recommended_is_visible_and_penalized_without_affecting_academic_fit(self):
        bi = candidate("Business Intelligence", mobility_status="Not recommended", expected_student_hours=224, ects=8)
        home = {**home_course(), "expected_student_hours": 150, "workload_hours_scope": "total student workload"}
        bi = {**bi, "workload_hours_scope": "total student workload"}
        results, _ = analyze_courses(home, [bi], Preferences(), use_gemini=False)
        result = results[0]
        self.assertIs(result["eligible"], True)
        self.assertEqual(result["mobility_penalty"], 15)
        self.assertEqual(result["mobility_status"], "Not recommended")
        self.assertEqual(result["workload_comparison"]["hours_difference"], 74)
        self.assertAlmostEqual(result["workload_comparison"]["candidate_hours_per_ect"], 28)
        self.assertAlmostEqual(result["workload_comparison"]["hours_per_ect_difference_percent"], 12)

    def test_parser_detects_syllabus_template_without_fixture_path_dependency(self):
        raw = (self.FIXTURES / "econometrics_2.htm").read_bytes()
        parsed = parse_mendelu_html(raw, "uploaded-anywhere.htm")
        self.assertEqual(parsed["source_specific_parser"], "MENDELU course syllabus")
        self.assertNotIn("tests/fixtures", parsed["extraction_text"])

    def test_gemini_receives_clean_mendelu_text_and_structured_course_conditions(self):
        course = self.load_course("econometrics_2.htm")
        with patch("advisor._gemini_generate", return_value={"home": {}, "candidates": [{}]}) as generate:
            prepare_courses(home_course(), [course], use_gemini=True)
        payload = json.loads(generate.call_args.args[0].split("INPUT JSON:\n", 1)[1])
        source = payload["candidates"][0]
        self.assertIn("At least nine active participations", source["attendance_requirement"])
        self.assertIn("30 minutes", source["late_arrival_absence_rule"])
        self.assertNotIn("extraction_text", source)
        self.assertTrue(source["topic_groups"])
        self.assertTrue(all(group.get("source_ref") in source["source_refs"] for group in source["topic_groups"]))
        self.assertTrue(any("allowance" in group.get("raw_allowance", "").lower() or group.get("raw_allowance") for group in source["topic_groups"]))
        self.assertTrue(all(len(subtopic) < 400 for group in source["topic_groups"] for subtopic in group["subtopics"]))
        self.assertEqual(source["academic_level"], "Master's")


class UdlGuideRegressionTests(unittest.TestCase):
    FIXTURES = Path(__file__).parent / "tests" / "fixtures" / "udl"
    TARGET_DEGREE = "Doble titulació: Grau en Enginyeria Informàtica i Grau en Administració i Direcció d'Empreses"

    @staticmethod
    def activity_rows_guide(rows: str) -> str:
        return f'''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact activity</th><th>Contact hours</th><th>Autonomous activity</th><th>Autonomous hours</th></tr>
        {rows}</table></div></main>'''

    def load_course(self, filename: str) -> dict:
        document = extract_uploaded_document((self.FIXTURES / filename).read_bytes(), filename)
        course = combine_course_sources(document, "", "UdL")
        expected_sections = {
            "Professorat, crèdits impartits i idioma", "Tutories", "Informació complementària de l'assignatura",
            "Competències", "Continguts fonamentals de l'assignatura", "Eixos metodològics de l'assignatura",
            "Pla de desenvolupament de l'assignatura", "Sistema d'avaluació", "Bibliografia i recursos d'informació",
        }
        self.assertTrue(expected_sections <= {section["name"] for section in course["course_sections"]})
        self.assertIn("2026-27", course["academic_year"])
        return course

    @staticmethod
    def section_text(course: dict, section_name: str) -> str:
        section = next(item for item in course["course_sections"] if item["name"] == section_name)
        return " ".join(str(value) for block in section["blocks"] for value in (
            [block.get("text", "")] if block.get("type") in {"paragraph", "text"}
            else block.get("items", []) if block.get("type") == "list"
            else [" ".join(" ".join(row) for row in block.get("rows", []))]
        ))

    def target_programme(self, course: dict) -> dict:
        return next(program for program in course["degree_programmes"] if program["programme"] == self.TARGET_DEGREE)

    def test_language_codes_are_invariant_across_catalan_spanish_and_english_guides(self):
        examples = [
            ("Professorat, crèdits impartits i idioma", "Professor/a", "Crèdits impartits", "Idioma d'impartició", "CAT"),
            ("Profesorado, créditos impartidos e idioma", "Profesor/a", "Créditos impartidos", "Idioma de impartición", "CAS"),
            ("Teaching staff, credits taught and language of instruction", "Teacher", "Credits taught", "Language of instruction", "ANG"),
        ]
        expected_names = {"ANG": "English", "CAS": "Spanish / Castilian", "CAT": "Catalan"}
        for guide_index, (section, teacher, credits, language, _example_code) in enumerate(examples):
            for code, expected_name in expected_names.items():
                with self.subTest(section=section, code=code):
                    html = f'''<main id="main"><dl class="guia-info"><div class="guia-info__row"><dt>Course</dt><dd>Example</dd></div></dl>
                    <h2 class="section-title">{section}</h2><div class="section-content"><table><thead><tr>
                    <th>{language}</th><th>{teacher}</th><th>{credits}</th></tr></thead><tbody><tr>
                    <td>{code}: 100%</td><td>Teacher {guide_index}</td><td>6</td></tr></tbody></table></div></main>'''
                    course = parse_udl_html(html, f"guide-{guide_index}-{code}.html")
                    self.assertEqual(len(course["teaching_staff"]), 1)
                    self.assertEqual(course["teaching_staff"][0]["teacher"], f"Teacher {guide_index}")
                    self.assertEqual(course["teaching_staff"][0]["credits_taught"], "6")
                    self.assertEqual(course["teaching_staff"][0]["original_language"], f"{code}: 100%")
                    self.assertEqual(course["teaching_staff"][0]["language_codes"], [code])
                    self.assertEqual(course["teaching_language_distribution"]["languages"], [
                        {"code": code, "name": expected_name, "percentage": 100.0}])
                    self.assertTrue(course["teaching_language_distribution"]["is_complete"])
                    self.assertIn(f"section: {section}", course["teaching_staff"][0]["source_evidence"])

    def test_language_code_mapping_is_fixed_and_unknown_codes_stay_unknown(self):
        from advisor import _parse_language_cell
        expected = {"ANG": "English", "CAS": "Spanish / Castilian", "CAT": "Catalan"}
        for code, name in expected.items():
            self.assertEqual(_parse_language_cell(code)[0]["name"], name)
        for label, name in (("Català", "Catalan"), ("Castellà", "Spanish / Castilian"),
                            ("Español", "Spanish / Castilian"), ("Anglès", "English")):
            self.assertEqual(_parse_language_cell(label)[0]["name"], name)
        unknown = _parse_language_cell("XYZ")
        self.assertEqual(unknown[0]["code"], "XYZ")
        self.assertIsNone(unknown[0]["name"])

    def test_language_distribution_preserves_incomplete_percentages_and_aggregates_credits(self):
        incomplete = parse_udl_html('''<main id="main"><dl class="guia-info"><dt>x</dt><dd>x</dd></dl>
        <h2 class="section-title">Teaching staff and language of instruction</h2><div class="section-content"><table>
        <tr><th>Teacher</th><th>Credits delivered</th><th>Teaching language</th></tr>
        <tr><td>A</td><td>6</td><td>ANG: 70%</td></tr><tr><td>B</td><td>4</td><td>XYZ</td></tr></table></div></main>''')
        dist = incomplete["teaching_language_distribution"]
        self.assertFalse(dist["is_complete"])
        self.assertEqual(dist["languages"][0]["percentage"], 70.0)
        self.assertEqual(dist["unknown_percentage"], 30.0)
        weighted = parse_udl_html('''<main id="main"><dl class="guia-info"><dt>x</dt><dd>x</dd></dl>
        <h2 class="section-title">Profesorado, créditos impartidos e idioma</h2><div class="section-content"><table>
        <tr><th>Idioma de impartición</th><th>Profesor/a</th><th>Créditos impartidos</th></tr>
        <tr><td>ANG</td><td>A</td><td>6</td></tr><tr><td>CAS</td><td>B</td><td>3</td></tr></table></div></main>''')
        self.assertEqual(weighted["teaching_language_distribution"]["aggregation_method"], "credit_weighted_teacher_allocations")
        self.assertEqual(weighted["teaching_language_distribution"]["languages"], [
            {"code": "ANG", "name": "English", "percentage": 66.7}, {"code": "CAS", "name": "Spanish / Castilian", "percentage": 33.3}])

    def test_rounding_adjustment_and_ambiguous_distribution_are_explicit(self):
        rounded = parse_udl_html('''<main id="main"><dl class="guia-info"><dt>x</dt><dd>x</dd></dl>
        <h2 class="section-title">Teaching staff, credits and language</h2><div class="section-content"><table>
        <tr><th>Teacher</th><th>Credits taught</th><th>Language of instruction</th></tr>
        <tr><td>A</td><td>6</td><td>ANG: 66.6%</td></tr><tr><td>B</td><td>3</td><td>CAS: 33.3%</td></tr></table></div></main>''')
        dist = rounded["teaching_language_distribution"]
        self.assertTrue(dist["is_complete"])
        self.assertEqual(dist["aggregation_method"], "explicit_percentages")
        self.assertAlmostEqual(sum(item["percentage"] for item in dist["languages"]), 100.0)
        ambiguous = parse_udl_html('''<main id="main"><dl class="guia-info"><dt>x</dt><dd>x</dd></dl>
        <h2 class="section-title">Teaching staff, credits and language</h2><div class="section-content"><table>
        <tr><th>Teacher</th><th>Language of instruction</th></tr>
        <tr><td>A</td><td>ANG</td></tr><tr><td>B</td><td>CAS</td></tr></table></div></main>''')
        self.assertFalse(ambiguous["teaching_language_distribution"]["is_complete"])
        self.assertEqual(ambiguous["teaching_language_distribution"]["aggregation_method"], "incomplete")

    def test_economia_ii_course_fields_sections_schedule_and_assessment(self):
        course = self.load_course("economia_ii.htm")
        self.assertEqual((course["course_code"], course["ects"]), ("101313", 6.0))
        self.assertEqual(course["name"], "ECONOMIA II")
        self.assertEqual(self.target_programme(course)["academic_year"], "4")
        self.assertEqual([(a["activity"], a["credits"], a["groups"]) for a in course["activity_distribution"]], [("PRAULA", "2.4", "3"), ("TEORIA", "3.6", "3")])
        section_names = {section["name"] for section in course["course_sections"]}
        self.assertTrue({"Continguts fonamentals de l'assignatura", "Pla de desenvolupament de l'assignatura", "Sistema d'avaluació"} <= section_names)
        self.assertTrue(any(row["contact_hours"] for row in course["timetable_activities"]))
        self.assertTrue(any(row["autonomous_hours"] for row in course["timetable_activities"]))
        assessment_text = self.section_text(course, "Sistema d'avaluació").casefold()
        self.assertIn("avaluació continuada", assessment_text)
        self.assertEqual([row["weighting"] for row in course["assessment_activities"]], ["29%", "5%", "16%", "50%"])

    def test_udl_timetable_total_row_prevents_duplicate_workload_hours(self):
        strategy = self.load_course("direccio_estrategica.htm")
        self.assertEqual(strategy["expected_student_hours"], 150)
        self.assertTrue(any("TOTAL" in str(row.get("period", "")).upper() for row in strategy["timetable_activities"]))
        self.assertEqual(strategy["expected_student_hours_evidence"][0]["method"], "explicit timetable total row")
        self.assertIn("source_row", strategy["expected_student_hours_evidence"][0])
        self.assertEqual(strategy["expected_student_hours_evidence"][0]["source_ref"],
                         "direccio_estrategica.htm · section: Pla de desenvolupament de l'assignatura")
        workload = _workload_comparison(strategy, strategy)
        self.assertEqual(workload["home_hours_per_ect"], 25)

    def test_explicit_total_requires_every_workload_category_to_be_known(self):
        valid = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact activity</th><th>Contact hours</th><th>Autonomous activity</th><th>Autonomous hours</th></tr>
        <tr><td>TOTAL</td><td></td><td>60</td><td></td><td>90</td></tr>
        </table></div></main>''', "valid-total.htm")
        self.assertEqual(valid["expected_student_hours"], 150)
        self.assertEqual(valid["expected_student_hours_evidence"][0]["method"], "explicit timetable total row")

        malformed = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact activity</th><th>Contact hours</th><th>Autonomous activity</th><th>Autonomous hours</th></tr>
        <tr><td>TOTAL</td><td></td><td>60</td><td></td><td>Not specified</td></tr>
        </table></div></main>''', "malformed-total.htm")
        self.assertIsNone(malformed["expected_student_hours"])
        evidence = malformed["expected_student_hours_evidence"][0]
        self.assertEqual(evidence["method"], "incomplete explicit timetable total row; no total calculated")
        self.assertEqual(evidence["invalid_hour_cells"], [{"field": "autonomous_hours", "value": "Not specified"}])
        self.assertIn("Not specified", malformed["timetable_activities"][0]["source_values"].values())

    def test_explicit_total_ignores_only_structurally_not_applicable_empty_category(self):
        parsed = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact activity</th><th>Contact hours</th><th>Autonomous activity</th><th>Autonomous hours</th></tr>
        <tr><td>TOTAL</td><td></td><td>60</td><td>Not applicable</td><td></td></tr>
        </table></div></main>''', "na-total.htm")
        self.assertEqual(parsed["expected_student_hours"], 60)
        self.assertIn("Not applicable", parsed["expected_student_hours_evidence"][0]["source_row"].values())

    def test_explicit_total_with_both_hour_cells_missing_is_unknown(self):
        parsed = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact activity</th><th>Contact hours</th><th>Autonomous activity</th><th>Autonomous hours</th></tr>
        <tr><td>TOTAL</td><td></td><td></td><td></td><td></td></tr>
        </table></div></main>''', "missing-total.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        evidence = parsed["expected_student_hours_evidence"][0]
        self.assertEqual(evidence["method"], "incomplete explicit timetable total row; no total calculated")
        self.assertEqual({cell["field"] for cell in evidence["missing_hour_cells"]}, {"contact_hours", "autonomous_hours"})

    def test_total_and_subtotal_rows_select_one_unambiguous_total(self):
        parsed = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact hours</th><th>Autonomous hours</th></tr>
        <tr><td>Topic A</td><td>10</td><td>20</td></tr>
        <tr><td>SUB-TOTAL</td><td>40</td><td>60</td></tr>
        <tr><td>TOTAL</td><td>60</td><td>90</td></tr>
        </table></div></main>''', "subtotal-total.htm")
        self.assertEqual(parsed["expected_student_hours"], 150)
        self.assertEqual([row["row_role"] for row in parsed["timetable_activities"]], ["activity", "subtotal", "total"])

        ambiguous = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact hours</th><th>Autonomous hours</th></tr>
        <tr><td>TOTAL</td><td>60</td><td>90</td></tr>
        <tr><td>Total student workload</td><td>150</td><td></td></tr>
        </table></div></main>''', "multiple-totals.htm")
        self.assertIsNone(ambiguous["expected_student_hours"])
        self.assertIn("ambiguous multiple timetable total rows", ambiguous["expected_student_hours_evidence"][0]["method"])

    def test_udl_workload_without_total_uses_explicit_deduplicated_rows(self):
        economics = self.load_course("economia_ii.htm")
        self.assertFalse(any(row.get("row_role") == "total" for row in economics["timetable_activities"]))
        self.assertEqual(economics["expected_student_hours"], 150)
        self.assertEqual(economics["expected_student_hours_evidence"][0]["method"], "sum of explicit activity-row hour cells")
        incomplete = self.load_course("dret_del_treball.htm")
        self.assertIsNone(incomplete["expected_student_hours"])
        self.assertIn("group-specific", incomplete["expected_student_hours_evidence"][0]["method"])
        self.assertIn("which groups one student must attend", incomplete["expected_student_hours_evidence"][0]["reason"])
        allocations = incomplete["expected_student_hours_evidence"][0]["group_specific_rows"][0]["allocations"]
        self.assertEqual([(item["group_code"], item["group_name"], item["hours"]) for item in allocations],
                         [("GG", "Grup Gran", 2.0), ("GM", "Grup Mitjà", 1.5)])
        raw_first_row = incomplete["timetable_activities"][0]
        self.assertEqual(raw_first_row["contact_hours"], "GG 2 h. GM 1,5 h.")
        self.assertEqual(len(raw_first_row["group_hour_allocations"]), 2)

    def test_activity_row_missing_autonomous_hours_keeps_total_unknown(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td>2</td><td>Independent study</td><td></td></tr>'),
            "missing-autonomous.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        missing = parsed["expected_student_hours_evidence"][0]["missing_hour_cells"]
        self.assertEqual([(item["field"], item["activity"]) for item in missing],
                         [("autonomous_hours", "Independent study")])
        self.assertEqual(missing[0]["source_row"]["autonomous activity"], "Independent study")

    def test_activity_row_missing_contact_hours_keeps_total_unknown(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td></td><td>Independent study</td><td>3</td></tr>'),
            "missing-contact.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        missing = parsed["expected_student_hours_evidence"][0]["missing_hour_cells"]
        self.assertEqual([(item["field"], item["activity"]) for item in missing],
                         [("contact_hours", "Lecture")])
        self.assertEqual(missing[0]["source_row"]["contact activity"], "Lecture")

    def test_activity_row_with_both_categories_and_hours_calculates_complete_total(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td>2</td><td>Independent study</td><td>3</td></tr>'),
            "complete-activities.htm")
        self.assertEqual(parsed["expected_student_hours"], 5)

    def test_activity_row_explicit_not_applicable_category_is_excluded(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td>2</td><td>Not applicable</td><td></td></tr>'),
            "not-applicable-activity.htm")
        self.assertEqual(parsed["expected_student_hours"], 2)

    def test_activity_row_completely_empty_category_pair_is_ignored(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td>2</td><td></td><td></td></tr>'),
            "empty-activity-pair.htm")
        self.assertEqual(parsed["expected_student_hours"], 2)

    def test_activity_row_malformed_nonempty_hours_keeps_total_unknown(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td>2</td><td>Independent study</td><td>Not specified</td></tr>'),
            "malformed-activity-hours.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        invalid = parsed["expected_student_hours_evidence"][0]["invalid_hour_cells"]
        self.assertEqual([(item["field"], item["value"]) for item in invalid],
                         [("autonomous_hours", "Not specified")])
        self.assertEqual(invalid[0]["source_row"]["autonomous activity"], "Independent study")

    def test_one_incomplete_activity_row_invalidates_multirow_total_with_row_evidence(self):
        parsed = parse_udl_html(self.activity_rows_guide(
            '<tr><td>Week 1</td><td>Lecture</td><td>2</td><td>Study</td><td>3</td></tr>'
            '<tr><td>Week 2</td><td>Seminar</td><td>1</td><td>Independent study</td><td></td></tr>'),
            "incomplete-multirow.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        missing = parsed["expected_student_hours_evidence"][0]["missing_hour_cells"]
        self.assertEqual(len(missing), 1)
        self.assertEqual(missing[0]["field"], "autonomous_hours")
        self.assertEqual(missing[0]["source_row"]["contact activity"], "Seminar")

    def test_udl_timetable_total_labels_support_translations_and_formatting(self):
        for label in ("TOTAL", "Total horas", "Hores totals", "TOTAL HOURS", "Sumatori"):
            with self.subTest(label=label):
                guide = f'''<main id="main"><div class="guia-info"></div>
                <h2 class="section-title">Course programme</h2><div class="section-content"><table>
                <tr><th>Description</th><th>Contact hours</th><th>Autonomous hours</th></tr>
                <tr><td>Topic A</td><td>10</td><td>20</td></tr>
                <tr><td> {label} </td><td>12</td><td>18</td></tr>
                </table></div></main>'''
                parsed = parse_udl_html(guide, "total-label.htm")
                self.assertEqual(parsed["expected_student_hours"], 30)
                self.assertEqual(parsed["expected_student_hours_evidence"][0]["method"], "explicit timetable total row")

    def test_udl_timetable_incomplete_hours_are_not_filled_or_reported_as_total(self):
        guide = '''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact hours</th><th>Autonomous hours</th></tr>
        <tr><td>Topic A</td><td>GG 2 h. GM 1,5 h.</td><td></td></tr>
        </table></div></main>'''
        parsed = parse_udl_html(guide, "incomplete.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        self.assertEqual(parsed["timetable_activities"][0]["contact_hours"], "GG 2 h. GM 1,5 h.")
        self.assertEqual([(item["group_code"], item["hours"]) for item in parsed["timetable_activities"][0]["group_hour_allocations"]],
                         [("GG", 2.0), ("GM", 1.5)])
        self.assertEqual(parsed["expected_student_hours_evidence"][0]["method"],
                         "group-specific hour allocations; individual total cannot be established")

    def test_synthetic_group_specific_rows_are_preserved_without_aggregation(self):
        parsed = parse_udl_html('''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Week</th><th>Description</th><th>Contact hours</th><th>Autonomous hours</th></tr>
        <tr><td>1</td><td>Lecture</td><td>GG 2 h.</td><td>1 h.</td></tr>
        <tr><td>1</td><td>Practice</td><td>GM 1,5 h.</td><td>1 h.</td></tr>
        </table></div></main>''', "synthetic-groups.htm")
        self.assertIsNone(parsed["expected_student_hours"])
        evidence = parsed["expected_student_hours_evidence"][0]
        self.assertIn("which groups one student must attend", evidence["reason"])
        self.assertEqual([row["allocations"][0]["hours"] for row in evidence["group_specific_rows"]], [2.0, 1.5])

    def test_udl_timetable_sums_identical_activity_once_and_ignores_subtotals(self):
        guide = '''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Course programme</h2><div class="section-content"><table>
        <tr><th>Description</th><th>Contact hours</th><th>Autonomous hours</th></tr>
        <tr><td>Topic A</td><td>3</td><td>4</td></tr>
        <tr><td>Topic A</td><td>3</td><td>4</td></tr>
        <tr><td>Sub-total</td><td>99</td><td>99</td></tr>
        </table></div></main>'''
        parsed = parse_udl_html(guide, "duplicate-rows.htm")
        self.assertEqual(parsed["expected_student_hours"], 7)
        self.assertEqual(len(parsed["timetable_activities"]), 3)
        self.assertEqual([row["row_role"] for row in parsed["timetable_activities"]], ["activity", "activity", "subtotal"])

    def test_udl_absence_justification_uses_only_relevant_complementary_section_text(self):
        guide = '''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Información complementaria de la asignatura</h2>
        <div class="section-content"><p>En caso de enfermedad, la ausencia a la prueba deberá justificarse con certificado médico.</p>
        <p>La asignatura estudia macroeconomía, salarios, comercio y mercados.</p></div>
        <h2 class="section-title">Timetable</h2><div class="section-content"><p>Monday at 10:00; Professor Example.</p></div>
        <h2 class="section-title">Bibliografía</h2><div class="section-content"><p>Bibliography about international trade.</p></div></main>'''
        document = extract_uploaded_document(guide.encode("utf-8"), "absence.htm")
        course = combine_course_sources(document, "", "UdL")
        self.assertEqual(course["absence_justification_requirements"],
                         "En caso de enfermedad, la ausencia a la prueba deberá justificarse con certificado médico.")
        self.assertEqual(course["absence_justification_source_refs"], [
            "absence.htm · section: Información complementaria de la asignatura"])
        extracted = course["absence_justification_requirements"]
        self.assertNotIn("macroeconomía", extracted.casefold())
        self.assertNotIn("professor", extracted.casefold())
        self.assertNotIn("bibliography", extracted.casefold())

    def test_udl_absence_justification_is_bounded_and_unknown_when_not_documented(self):
        unrelated = '''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Informació complementària de l'assignatura</h2>
        <div class="section-content"><p>Temes, horaris, professorat i bibliografia.</p></div>
        <h2 class="section-title">Assessment</h2><div class="section-content"><p>In case of illness, the absence requires a medical certificate.</p></div></main>'''
        parsed = parse_udl_html(unrelated, "unknown.htm")
        self.assertIsNone(parsed["absence_justification_requirements"])
        self.assertEqual(parsed["absence_justification_source_refs"], [])
        long_text = " ".join(f"En cas de malaltia, l'absència {i} s'ha de justificar amb certificat mèdic." for i in range(40))
        bounded = parse_udl_html(f'''<main id="main"><div class="guia-info"></div>
        <h2 class="section-title">Additional course information</h2><div class="section-content"><p>{long_text}</p></div></main>''', "long.htm")
        self.assertLessEqual(len(bounded["absence_justification_requirements"]), 1500)
        self.assertEqual(bounded["absence_justification_source_refs"], [
            "long.htm · section: Additional course information"])

    def test_dret_del_treball_metadata_staff_schedule_and_four_assessments(self):
        course = self.load_course("dret_del_treball.htm")
        self.assertEqual((course["course_code"], course["ects"]), ("101324", 6.0))
        self.assertEqual(self.target_programme(course)["academic_year"], "4")
        self.assertEqual([(a["activity"], a["credits"], a["groups"]) for a in course["activity_distribution"]], [("PRAULA", "2.4", "3"), ("TEORIA", "3.6", "3")])
        self.assertEqual(len(course["teaching_staff"]), 2)
        self.assertEqual(sum(float(person["credits_taught"]) for person in course["teaching_staff"]), 18.0)
        self.assertEqual(course["ects"], 6.0)  # Staff allocations are not course ECTS.
        self.assertTrue(all(person["language"] for person in course["teaching_staff"]))
        self.assertIsNone(course.get("teaching_language"))  # Per-teacher language is not course-wide language.
        self.assertTrue(all(activity["period"] or activity["description"] for activity in course["timetable_activities"]))
        self.assertTrue(any(activity["autonomous_hours"] is None for activity in course["timetable_activities"]))
        assessments = course["assessment_activities"]
        self.assertEqual(len(assessments), 4)
        self.assertEqual([assessment["weighting"] for assessment in assessments], ["25%"] * 4)
        self.assertEqual({assessment["status"] for assessment in assessments}, {"o"})
        self.assertTrue(all(assessment["conditions"] for assessment in assessments))
        self.assertTrue(any("pràctic" in assessment["activity"].casefold() and "cas" in assessment["conditions"].casefold() for assessment in assessments))
        self.assertTrue(any("teòric" in assessment["activity"].casefold() and "50 preguntes" in assessment["conditions"].casefold() for assessment in assessments))
        self.assertEqual(sum(assessment["weighting"].count("%") for assessment in assessments), 4)

    def test_direccio_estrategica_target_programme_and_four_coded_exams(self):
        course = self.load_course("direccio_estrategica.htm")
        self.assertEqual((course["course_code"], course["ects"]), ("101320", 6.0))
        programme = self.target_programme(course)
        self.assertEqual(programme["academic_year"], "4")
        self.assertEqual(programme["status"], "OBLIGATÒRIA")
        self.assertEqual(programme["modality"], "Presencial")
        self.assertEqual(programme["state"], "Docència")
        assessments = course["assessment_activities"]
        self.assertEqual([row["activity"] for row in assessments], ["EX1", "EX2", "EX3", "EX4"])
        self.assertEqual([row["weighting"] for row in assessments], ["24%", "26%", "24%", "26%"])
        self.assertTrue(all("obligatori" in row["status"].casefold() for row in assessments))
        self.assertIn("≥ 5", assessments[-1]["status"])
        profile_ex4 = next(item for item in _assessment_profile(course)["components"] if item["activity_code"] == "EX4")
        self.assertEqual(profile_ex4["status"], assessments[-1]["status"])
        self.assertEqual(profile_ex4["date"], assessments[-1]["date"])
        self.assertIn("excepte", profile_ex4["status"].casefold())
        self.assertIn("obligatori", self.section_text(course, "Sistema d'avaluació").casefold())
        self.assertGreaterEqual(len(course["degree_programmes"]), 2)

    def test_direccio_estrategica_ex4_conditional_status_survives_json_export(self):
        course = self.load_course("direccio_estrategica.htm")
        results, mode = analyze_courses(home_course(), [course], Preferences(), use_gemini=False)
        exported = json.loads(build_comparison_json(home_course(), Preferences().__dict__, mode, results))
        saved = exported["results"][0]
        component = next(item for item in saved["practical_profile"]["assessment"]["components"] if item["activity_code"] == "EX4")
        self.assertIn("excepte", component["status"].casefold())
        self.assertIn("EX1, EX2 i EX3", component["status"])
        self.assertTrue(component["date"])
        self.assertIn("direccio_estrategica.htm · section: Sistema d'avaluació", component["source_refs"])

    def test_udl_detects_template_and_never_uses_staff_or_activity_credits_as_ects(self):
        raw = (self.FIXTURES / "dret_del_treball.htm").read_bytes()
        parsed = parse_udl_html(raw, "dret_del_treball.htm")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["ects"], 6.0)
        self.assertEqual(sum(float(item["credits"]) for item in parsed["activity_distribution"]), 6.0)
        self.assertEqual(sum(float(person["credits_taught"]) for person in parsed["teaching_staff"]), 18.0)
        self.assertNotIn("<script", parsed["extraction_text"].lower())

    def test_gemini_receives_normalized_udl_sections_without_page_html(self):
        course = self.load_course("dret_del_treball.htm")
        empty_fields = {"home": {}, "candidates": [{}]}
        with patch("advisor._gemini_generate", return_value=empty_fields) as generate:
            prepare_courses(course, [candidate()], use_gemini=True)
        prompt = generate.call_args.args[0]
        payload = json.loads(prompt.split("INPUT JSON:\n", 1)[1])
        self.assertNotIn("source_text", payload["home"])
        self.assertIn("course_sections", payload["home"])
        self.assertIn("teaching_language_distribution", payload["home"])
        self.assertNotIn("activity_distribution", payload["home"])
        self.assertNotIn("timetable_activities", payload["home"])
        self.assertIn("topics", payload["home"])
        self.assertNotIn("<html", prompt.lower())
        self.assertNotIn("<script", prompt.lower())

    def test_parser_language_distribution_cannot_be_overwritten_by_gemini(self):
        from advisor import _merge_extracted_fields
        parsed = self.load_course("dret_del_treball.htm")
        distribution = parsed["teaching_language_distribution"]
        self.assertTrue(distribution["is_complete"])
        merged = _merge_extracted_fields(parsed, {"teaching_language": "English", "teaching_staff": [], "teaching_language_distribution": {"is_complete": True, "languages": [{"code": "ANG", "name": "English", "percentage": 100}]}})
        self.assertEqual(merged["teaching_language_distribution"], distribution)
        self.assertEqual(merged["teaching_staff"], parsed["teaching_staff"])
        self.assertIsNone(merged["teaching_language"])  # Mixed CAS/CAT rows remain mixed.
        corrected = _merge_extracted_fields({**parsed, "teaching_language": "English", "teaching_language_user_override": True},
                                            {"teaching_language": "Spanish / Castilian"})
        self.assertEqual(corrected["teaching_language"], "English")
        self.assertEqual(corrected["teaching_language_distribution"], distribution)
        cleared = _merge_extracted_fields({**parsed, "teaching_language": None, "teaching_language_user_override": True},
                                          {"teaching_language": "English"})
        self.assertIsNone(cleared["teaching_language"])
        no_table = {"source_specific_parser": "UdL teaching guide", "source_refs": ["guide.html · section: Language of instruction"],
                    "teaching_staff": [], "teaching_language_distribution": {"is_complete": False, "languages": []}}
        explicit = _merge_extracted_fields(no_table, {"teaching_language": "English", "teaching_language_evidence": ["guide.html · section: Language of instruction"]})
        unsupported = _merge_extracted_fields(no_table, {"teaching_language": "English", "teaching_language_evidence": ["invented reference"]})
        self.assertEqual(explicit["teaching_language"], "English")
        self.assertIsNone(unsupported["teaching_language"])

    def test_gemini_payload_diagnostics_are_safe_and_phase_specific(self):
        course = self.load_course("dret_del_treball.htm")
        with self.assertLogs("advisor", level="INFO") as logs, patch("advisor._gemini_generate", return_value={"home": {}, "candidates": [{}]}):
            prepare_courses(course, [candidate("private candidate title")], use_gemini=True)
        message = " ".join(logs.output)
        self.assertIn("phase=prepare_courses", message)
        self.assertIn("chars=", message)
        self.assertIn("candidates=1", message)
        self.assertNotIn("private candidate title", message)
        self.assertNotIn(course["name"], message)

    def test_semantic_payload_is_isolated_per_candidate_and_retains_topic_credit_evidence(self):
        from advisor import _semantic_comparison
        home = {**home_course(), "source_text": "PRIVATE-RAW-DOCUMENT", "topic_ects_evidence": [{"topic": "analytics", "ects": 2.0}]}
        host = {**candidate(), "source_text": "PRIVATE-RAW-DOCUMENT", "topic_ects_evidence": [{"topic": "analytics", "ects": 1.5}]}
        with self.assertLogs("advisor", level="INFO") as logs, patch("advisor._gemini_generate", return_value=semantic_model()) as generate:
            _semantic_comparison(home, [host])
        prompt = generate.call_args.args[0]
        payload = json.loads(prompt.split("INPUT JSON:\n", 1)[1])
        self.assertIn("host_candidate", payload)
        self.assertNotIn("candidates", payload)
        self.assertEqual(payload["home"]["topic_ects_evidence"][0]["ects"], 2.0)
        self.assertEqual(payload["candidate_number"], 1)
        self.assertNotIn("source_text", payload["home"])
        self.assertNotIn("PRIVATE-RAW-DOCUMENT", prompt)
        self.assertTrue(generate.call_args.kwargs.get("use_response_schema"))
        self.assertEqual(generate.call_args.kwargs.get("candidate_count"), 1)
        diagnostic = " ".join(logs.output)
        self.assertIn("phase=semantic_comparison", diagnostic)
        self.assertIn("candidates=1", diagnostic)
        self.assertNotIn("PRIVATE-RAW-DOCUMENT", diagnostic)

    def test_udl_absence_justification_does_not_become_attendance_rule(self):
        for filename in ("economia_ii.htm", "dret_del_treball.htm", "direccio_estrategica.htm"):
            with self.subTest(filename=filename):
                course = self.load_course(filename)
                self.assertEqual(course["attendance_mandatory"], "Not specified")
                self.assertIsNone(course["attendance_max_absences"])
                self.assertIsNone(course["absence_justification_requirements"])
                self.assertEqual(course["absence_justification_source_refs"], [])
        course = self.load_course("economia_ii.htm")
        self.assertEqual(course["expected_student_hours"], 150)
        self.assertTrue(any("Macroeconomia d’una economia oberta" in topic for topic in course["topics"]))
        self.assertEqual(course["learning_outcomes"], [])
        self.assertTrue(course["programme_competencies"])
        reference = "economia_ii.htm · section: Informació complementària de l'assignatura"
        model_claim = _merge_extracted_fields(course, {
            "absence_justification_requirements": "Unsupported model claim.",
            "field_evidence": {"absence_justification_requirements": [reference]},
        })
        self.assertIsNone(model_claim["absence_justification_requirements"])


class SuppliedUserProbeRegressionTests(unittest.TestCase):
    FIXTURES = Path(__file__).parent / "tests" / "fixtures" / "user_probes"

    def test_operations_logistics_keeps_all_source_programmes_and_no_assessment_as_description(self):
        filename = "DIRECCIÓ D'OPERACIONS I LOGÍSTICA _ Guia docent - Universitat de Lleida (UdL).htm"
        course = combine_course_sources(extract_uploaded_document((self.FIXTURES / filename).read_bytes(), filename), "", "UdL")
        self.assertEqual(course["name"], "DIRECCIÓ D'OPERACIONS I LOGÍSTICA")
        self.assertEqual(course["ects"], 6.0)
        self.assertIsNone(course.get("description"))
        self.assertGreaterEqual(len(course["degree_programmes"]), 2)
        self.assertIsNone(course.get("degree_program"))
        chosen = course["degree_programmes"][1]["programme"]
        course["degree_programme_selected"] = chosen
        course["degree_program"] = chosen
        exported = json.loads(build_comparison_json(course, {}, "local", []))
        self.assertEqual(len(exported["home_course"]["degree_programmes"]), len(course["degree_programmes"]))
        self.assertEqual(exported["home_course"]["degree_programme_selected"], chosen)

    def test_business_intelligence_ratio_table_excludes_workload_hours(self):
        filename = "Course syllabus EBA-BI - Business Intelligence (FBE - WS 2026_2027).htm"
        course = combine_course_sources(extract_uploaded_document((self.FIXTURES / filename).read_bytes(), filename), "", "MENDELU")
        profile = _assessment_profile(course)
        self.assertEqual({row["label"]: row["weight_percent"] for row in profile["components"]}, {
            "Mid-term test(s)": 30.0,
            "Submission and defence of the semester project": 70.0,
        })
        self.assertTrue(profile["weights_documented"])
        self.assertFalse(any("28 h" in str(row) for row in profile["components"]))
        self.assertEqual(course["expected_student_hours"], 224.0)

    def test_mendelu_assessment_thresholds_survive_practical_profile_and_json(self):
        for filename in ("Course syllabus ENA-MI - Microeconomics 2 (FBE - WS 2026_2027).htm",
                         "Course syllabus ENA-EKM - Econometrics 2 (FBE - WS 2026_2027).htm"):
            course = combine_course_sources(extract_uploaded_document((self.FIXTURES / filename).read_bytes(), filename), "", "MENDELU")
            profile = _assessment_profile(course)
            self.assertTrue(profile["weights_documented"])
            self.assertEqual(profile["weight_total_percent"], 100.0)
            results, mode = analyze_courses(home_course(), [course], Preferences(), use_gemini=False)
            assessment = results[0]["practical_profile"]["assessment"]
            self.assertTrue(assessment["minimum_pass_requirements"])
            exported = json.loads(build_comparison_json(home_course(), Preferences().__dict__, mode, results))
            self.assertEqual(exported["results"][0]["practical_profile"]["assessment"]["minimum_pass_requirements"], assessment["minimum_pass_requirements"])


class AttendanceAndUtilityTests(unittest.TestCase):
    def test_quantitative_workload_keeps_total_hours_distinct_from_intensity(self):
        home = {"expected_student_hours": 168, "workload_hours_scope": "total student workload", "ects": 6}
        same_intensity = {"expected_student_hours": 224, "workload_hours_scope": "total student workload", "ects": 8}
        comparison = _workload_comparison(home, same_intensity)
        self.assertEqual(comparison["hours_difference"], 56)
        self.assertEqual(comparison["home_hours_per_ect"], 28)
        self.assertEqual(comparison["candidate_hours_per_ect"], 28)
        self.assertEqual(comparison["hours_per_ect_difference_percent"], 0)
        self.assertLess(_workload_fit({**same_intensity}, "Prefer low workload", 80, home)[0], 100)
        intense = {"expected_student_hours": 240, "workload_hours_scope": "total student workload", "ects": 6}
        self.assertGreater(_workload_comparison(home, intense)["hours_per_ect_difference_percent"], 0)

    def test_workload_missing_fields_and_incompatible_scopes_are_not_compared(self):
        home = {"expected_student_hours": 168, "workload_hours_scope": "total student workload", "ects": 6}
        self.assertIsNone(_workload_comparison(home, {"expected_student_hours": 90, "workload_hours_scope": "total student workload"})["candidate_hours_per_ect"])
        self.assertFalse(_workload_comparison(home, {"ects": 6})["hours_comparable"])
        diff_scope = _workload_comparison(home, {"expected_student_hours": 100, "workload_hours_scope": "timetabled contact hours only", "ects": 6})
        self.assertFalse(diff_scope["hours_comparable"])
        self.assertFalse(_workload_comparison({"expected_student_hours": 10}, {"expected_student_hours": 12})["scope_match"])
        equivalent = _workload_comparison(home, {"expected_student_hours": 150, "workload_hours_scope": "total workload", "ects": 6})
        self.assertTrue(equivalent["hours_comparable"])
        self.assertTrue(equivalent["intensity_comparable"])
        self.assertFalse(_workload_comparison(home, {"expected_student_hours": 150, "workload_hours_scope": "total student workload"})["intensity_comparable"])
        missing_home_ects = _workload_comparison({"expected_student_hours": 168, "workload_hours_scope": "total student workload"},
                                                 {"expected_student_hours": 160, "workload_hours_scope": "total student workload", "ects": 6})
        self.assertTrue(missing_home_ects["hours_comparable"])
        self.assertFalse(missing_home_ects["intensity_comparable"])
        self.assertFalse(_workload_comparison(home, {"workload_hours_scope": "total student workload", "ects": 6})["hours_comparable"])
        no_home_hours = _workload_comparison({"ects": 6, "workload_hours_scope": "total student workload"},
                                             {"expected_student_hours": 100, "workload_hours_scope": "total student workload", "ects": 6})
        self.assertFalse(no_home_hours["hours_comparable"])
        self.assertFalse(no_home_hours["intensity_comparable"])
        score, note = _workload_fit({"workload_description": "Heavy workload"}, "Prefer low workload", 50, {})
        self.assertEqual(score, 30)

    def test_zero_workload_values_are_valid_and_never_divided_by_zero(self):
        comparison = _workload_comparison(
            {"expected_student_hours": 0, "workload_hours_scope": "total student workload", "ects": 0},
            {"expected_student_hours": 0, "workload_hours_scope": "total workload", "ects": 0},
        )
        self.assertTrue(comparison["hours_comparable"])
        self.assertEqual(comparison["hours_difference"], 0)
        self.assertIsNone(comparison["home_hours_per_ect"])
        self.assertIsNone(comparison["candidate_hours_per_ect"])
        self.assertFalse(comparison["intensity_comparable"])

    def test_attendance_scoring_uses_presence_limit_and_obligations(self):
        self.assertGreater(_attendance_fit({"attendance_mandatory": "No"}, "Prefer less mandatory attendance")[0],
                           _attendance_fit({"attendance_mandatory": "Yes", "minimum_presence_percent": 90}, "Prefer less mandatory attendance")[0])
        sixty = {"attendance_mandatory": "Yes", "minimum_presence_percent": 60}
        strict = {"attendance_mandatory": "Yes", "minimum_presence_percent": 90, "attendance_max_absences": 1,
                  "mandatory_practical_sessions": 4, "required_active_participations": 3, "late_arrival_counts_as_absence": True}
        self.assertGreater(_attendance_fit(sixty, "Prefer less mandatory attendance")[0], _attendance_fit(strict, "Prefer less mandatory attendance")[0])
        regular = "Comfortable with regular attendance"
        flexible_course = {"attendance_mandatory": "No", "attendance_max_absences": 8}
        strict_course = {"attendance_mandatory": "Yes", "minimum_presence_percent": 90, "attendance_max_absences": 1,
                         "mandatory_practical_sessions": 4, "required_active_participations": 3}
        self.assertGreater(_attendance_fit(strict_course, regular)[0], _attendance_fit(flexible_course, regular)[0])
        self.assertIsNone(_attendance_fit({"attendance_mandatory": None}, regular)[0])
        self.assertIsNone(_attendance_fit({"attendance_mandatory": None}, "Prefer less mandatory attendance")[0])
        general = attendance_details({"attendance_mandatory": None})
        self.assertIsNone(general["mandatory_bool"])
        self.assertFalse(general["scope"] == "course-specific")

    def test_assessment_scoring_respects_weighted_mixed_formats(self):
        final = {"assessment_components": [{"label": "Final examination", "weight_percent": 100}]}
        mixed = {"assessment_components": [{"label": "Final examination", "weight_percent": 30}, {"label": "Group project", "weight_percent": 70}]}
        score_final = _assessment_fit(final, "Prefer final examinations")[0]
        score_mixed = _assessment_fit(mixed, "Prefer final examinations")[0]
        score_projects = _assessment_fit(mixed, "Prefer practical projects")[0]
        self.assertEqual(score_final, 90)
        self.assertLess(score_mixed, score_final)
        self.assertGreater(score_projects, score_mixed)
        unweighted = {"assessment_components": [{"label": "Final exam"}, {"label": "Weekly assignment"}, {"label": "Group project"}]}
        self.assertFalse(_assessment_profile(unweighted)["weights_documented"])
        self.assertIsNone(_assessment_fit({}, "Prefer final examinations")[0])

    def test_real_udl_assessment_guides_produce_single_source_backed_components(self):
        fixtures = Path(__file__).parent / "tests" / "fixtures" / "udl"
        expected = {
            "economia_ii.htm": [29.0, 5.0, 16.0, 50.0],
            "dret_del_treball.htm": [25.0, 25.0, 25.0, 25.0],
            "direccio_estrategica.htm": [24.0, 26.0, 24.0, 26.0],
        }
        for filename, weights in expected.items():
            with self.subTest(filename=filename):
                document = extract_uploaded_document((fixtures / filename).read_bytes(), filename)
                course = combine_course_sources(document, "", "UdL")
                profile = _assessment_profile(course)
                self.assertEqual(len(profile["components"]), 4)
                self.assertEqual([item["weight_percent"] for item in profile["components"]], weights)
                self.assertEqual(len({(item.get("activity_code"), item["label"], item.get("conditions")) for item in profile["components"]}), 4)
                self.assertTrue(profile["weights_documented"])
                self.assertAlmostEqual(profile["weight_total_percent"], 100)
                self.assertTrue(all(item["source_refs"] for item in profile["components"]))
                self.assertTrue(all(len(item["categories"]) == 1 for item in profile["components"]))
                self.assertTrue(all(item.get("assessment_type") or item.get("description") for item in profile["components"]))
                final_score = _assessment_fit(course, "Prefer final examinations")[0]
                continuous_score = _assessment_fit(course, "Prefer continuous assessment")[0]
                practical_score = _assessment_fit(course, "Prefer practical projects")[0]
                self.assertIsNotNone(final_score)
                self.assertGreater(final_score, continuous_score)
                self.assertNotEqual(final_score, practical_score)
                self.assertAlmostEqual(sum(profile["weights_by_format"].values()), 100)
                self.assertEqual(sum(profile["counts_by_format"].values()), 4)
                if filename == "economia_ii.htm":
                    self.assertEqual([item["activity_code"] for item in profile["components"]], ["Activitat 1", "Activitat 2", "Activitat 3", "Activitat 4"])
        strategy = combine_course_sources(extract_uploaded_document((fixtures / "direccio_estrategica.htm").read_bytes(), "direccio_estrategica.htm"), "", "UdL")
        self.assertEqual([item["activity_code"] for item in _assessment_profile(strategy)["components"]], ["EX1", "EX2", "EX3", "EX4"])

    def test_assessment_incomplete_and_inconsistent_weights_are_not_reported_as_distribution(self):
        incomplete = _assessment_profile({"assessment_components": [{"label": "Final exam", "weight_percent": 60}, {"label": "Group presentation"}]})
        inconsistent = _assessment_profile({"assessment_components": [{"label": "Final exam", "weight_percent": 60}, {"label": "Group project", "weight_percent": 20}]})
        self.assertFalse(incomplete["weights_documented"])
        self.assertEqual(incomplete["weighting_status"], "Incomplete weighting")
        self.assertEqual(incomplete["weights_by_format"], {})
        self.assertFalse(inconsistent["weights_documented"])
        self.assertIn("Inconsistent", inconsistent["weighting_status"])
        self.assertEqual(inconsistent["weights_by_format"], {})
        score, note = _assessment_fit({"assessment_components": [{"label": "Final exam", "weight_percent": 60}, {"label": "Group project"}]}, "Prefer final examinations")
        self.assertIsNotNone(score)
        self.assertIn("unweighted component counts", note)

    def test_mendelu_exam_thresholds_are_separate_from_complete_grade_weights(self):
        fixtures = Path(__file__).parent / "tests" / "fixtures" / "mendelu"
        expected = {
            "microeconomics_2.htm": {"Active lecture/seminar/workshop/tutorial participation": 10.0, "Mid-term test(s)": 40.0, "Final test": 50.0},
            "econometrics_2.htm": {"Active lecture/seminar/workshop/tutorial participation": 10.0, "Term paper": 0.0, "Mid-term test(s)": 20.0, "Final test": 70.0},
        }
        for filename, weights in expected.items():
            course = combine_course_sources(extract_uploaded_document((fixtures / filename).read_bytes(), filename), "", "MENDELU")
            profile = _assessment_profile(course)
            self.assertTrue(profile["weights_documented"])
            self.assertEqual(profile["weight_total_percent"], 100.0)
            self.assertEqual({component["label"]: component["weight_percent"] for component in profile["components"]}, weights)
            self.assertTrue(course["minimum_pass_requirements"])
            self.assertTrue(all(item.get("minimum_points") is not None for item in course["minimum_pass_requirements"]))
            self.assertTrue(all("assessment requirements" in ref for item in course["minimum_pass_requirements"] for ref in item["source_refs"]))

    def test_merge_preserves_local_values_and_accepts_only_cited_gemini_gaps(self):
        original = {"source_specific_parser": "MENDELU course syllabus", "source_refs": ["guide · Attendance"],
                    "attendance_mandatory": "Yes", "mandatory_seminar_sessions": None, "assessment_components": [],
                    "ects": 6.0, "mobility_status": "Unknown", "source_text": "Final exam grade weighting 70%"}
        extracted = {"attendance_mandatory": "No", "mandatory_seminar_sessions": 4, "ects": 5.0,
                     "mobility_status": "Available", "field_evidence": {"mandatory_seminar_sessions": ["guide · Attendance"]},
                     "assessment_components": [{"label": "Final exam", "weight_percent": 70, "weight_source_label": "grade weighting", "source_refs": ["guide · Attendance"]}]}
        merged = _merge_extracted_fields(original, extracted)
        self.assertEqual(merged["attendance_mandatory"], "Yes")
        self.assertEqual(merged["mandatory_seminar_sessions"], 4)
        self.assertEqual(merged["ects"], 6.0)
        self.assertEqual(merged["mobility_status"], "Unknown")
        self.assertEqual(len(merged["assessment_components"]), 1)
        self.assertEqual(merged["assessment_components"][0]["weight_percent"], 70)
        local_assessment = {"source_specific_parser": "MENDELU course syllabus", "source_refs": ["guide · Assessment"],
            "source_text": "Final examination 100%", "assessment_components": [{"label": "Final examination", "weight_percent": 100,
                "weight_source_label": "grade weighting", "source_refs": ["guide · Assessment"]}]}
        conflicting_assessment = {"assessment_components": [{"label": "Group project", "weight_percent": 100,
            "weight_source_label": "grade weighting", "source_refs": ["guide · Assessment"]}]}
        merged_assessments = _merge_extracted_fields(local_assessment, conflicting_assessment)
        self.assertEqual(_assessment_profile(merged_assessments)["dominant_format"], "Exam")
        threshold_only = _merge_extracted_fields({"source_specific_parser": "MENDELU course syllabus", "source_refs": ["guide · Assessment"],
            "source_text": "Final exam requires at least 60% to pass", "assessment_components": []},
            {"assessment_components": [{"label": "Final exam", "weight_percent": 60,
                "weight_source_label": "minimum pass threshold", "source_refs": ["guide · Assessment"]}]})
        self.assertNotIn("weight_percent", threshold_only["assessment_components"][0])
        invalid = _merge_extracted_fields({**original, "source_refs": []}, {
            "mandatory_seminar_sessions": 4, "field_evidence": {"mandatory_seminar_sessions": ["invented ref"]},
            "assessment_components": [{"label": "Exam", "source_refs": ["invented ref"]}]})
        self.assertIsNone(invalid.get("mandatory_seminar_sessions"))
        self.assertEqual(invalid.get("assessment_components"), [])
        missing_ref = _merge_extracted_fields({"source_specific_parser": "MENDELU course syllabus", "source_refs": [], "source_text": "Final exam"},
            {"assessment_components": [{"label": "Final exam"}]})
        self.assertEqual(missing_ref.get("assessment_components"), [])
        no_local = _merge_extracted_fields({"source_specific_parser": "MENDELU course syllabus", "source_refs": ["guide · Attendance"],
                                            "mandatory_seminar_sessions": None, "assessment_components": [], "source_text": "Final exam grade weighting 70%"}, extracted)
        self.assertEqual(no_local["mandatory_seminar_sessions"], 4)

    def test_practical_profile_preserves_unknowns_and_supported_facts(self):
        profile = _practical_profile(home_course(), candidate(attendance_mandatory=None, attendance_max_absences=None,
            assessment_methods=[], assessment_components=[], expected_student_hours=None))
        self.assertEqual(profile["workload"]["documented_hours"], None)
        self.assertEqual(profile["attendance"]["mandatory_status"], "Not specified")
        self.assertEqual(profile["attendance"]["flexibility"], "Unverified")
        self.assertEqual(profile["assessment"]["dominant_format"], "Not specified")
        self.assertIn("course-specific attendance policy", profile["unknowns"])

    def test_general_attendance_guideline_is_not_mislabeled_course_specific(self):
        details = attendance_details(candidate(attendance_mandatory="Not specified", attendance_max_absences=None, attendance_frequency=None))
        self.assertEqual(details["scope"], "general MENDELU exchange-student guideline; not confirmed for this course")
        self.assertEqual(details["max_absences"], ATTENDANCE_GUIDANCE["max_absences"])
        self.assertIsNone(details["course_max_absences"])
        self.assertIn("confirm", details["display"])
        self.assertTrue(details["justification_sources"])

    def test_course_specific_attendance_overrides_general_guideline(self):
        details = attendance_details(candidate(attendance_max_absences=1, attendance_source_refs=["page 2"]))
        self.assertEqual(details["scope"], "course-specific")
        self.assertEqual(details["max_absences"], 1)
        self.assertEqual(details["sources"], ["page 2"])

    def test_assessment_workload_and_attendance_preferences_change_suitability(self):
        course = candidate(workload_description="High workload", attendance_mandatory="Yes", attendance_max_absences=1)
        baseline = Preferences(assessment="No preference", workload="Moderate workload", attendance="No preference")
        low_work = Preferences(assessment="No preference", workload="Prefer low workload", attendance="No preference")
        high_ok = Preferences(assessment="No preference", workload="Accept demanding courses when academic fit is strong", attendance="No preference")
        flex = Preferences(assessment="No preference", workload="Moderate workload", attendance="Prefer less mandatory attendance")
        final_exam = Preferences(assessment="Prefer final examinations", workload="Moderate workload", attendance="No preference")
        continuous = Preferences(assessment="Prefer continuous assessment", workload="Moderate workload", attendance="No preference")
        scores = [_preference_fit(course, pref, 85)[0] for pref in (baseline, low_work, high_ok, flex, final_exam, continuous)]
        self.assertGreater(scores[2], scores[1])
        self.assertNotEqual(scores[3], scores[0])
        self.assertNotEqual(scores[4], scores[5])

    def test_unknown_attendance_is_a_caveat_not_a_strict_policy(self):
        course = candidate(attendance_mandatory="Not specified", attendance_max_absences=None, attendance_frequency=None)
        score, notes = _preference_fit(course, Preferences(attendance="Prefer less mandatory attendance", workload="No preference"))
        self.assertIn("Cannot verify", " ".join(notes))
        self.assertIsNone(score)
        _, _, details = _preference_fit_details(course, Preferences(attendance="Prefer less mandatory attendance", workload="No preference"))
        self.assertEqual((details["evaluated_count"], details["requested_count"]), (0, 1))

    def test_ects_unknown_is_ineligible_and_best_picks_only_feasible(self):
        results, _ = analyze_courses(home_course(), [candidate("unknown", ects=None), candidate("below", ects=3)], Preferences(min_ects=5, hard_min_ects=True), use_gemini=False)
        academic, balance, all_excluded = best_recommendations(results)
        self.assertIsNone(academic)
        self.assertIsNone(balance)
        self.assertTrue(all_excluded)
        self.assertTrue(all(r["eligible"] is not True for r in results))
        self.assertTrue(any("Cannot verify" in (r["eligibility_reason"] or "") for r in results))

    def test_best_recommendation_never_uses_an_excluded_candidate(self):
        models = [semantic_model(0, overlapping_host_ects_estimate=0, overlapping_host_ects_min=0, overlapping_host_ects_max=0), semantic_model(1)]
        with patch("advisor._semantic_comparison", return_value=models):
            results, _ = analyze_courses(home_course(), [candidate("excluded", ects=1), candidate("feasible", ects=6)], Preferences(min_ects=5, hard_min_ects=True), use_gemini=True)
        academic, balance, all_excluded = best_recommendations(results)
        self.assertFalse(all_excluded)
        self.assertEqual(academic["name"], "feasible")
        self.assertEqual(balance["name"], "feasible")

    def test_demo_scores_are_bounded_and_do_not_invent_difficulty(self):
        results, mode = analyze_courses(home_course(), [candidate()], Preferences(), use_gemini=False)
        self.assertIn("no live Gemini", mode)
        self.assertEqual(results[0]["difficulty"], "Unknown")
        self.assertEqual(results[0]["workload"], "Unknown")
        self.assertEqual(results[0]["confidence"], "Low")
        self.assertIsNone(results[0]["academic_score"])
        self.assertEqual(results[0]["academic_status"], "Insufficient evidence")
        self.assertIsNone(results[0]["overlapping_host_ects_estimate"])
        self.assertIn("no academic equivalence", results[0]["analysis_basis"])

    def test_no_preference_does_not_contribute_or_artificially_raise_suitability(self):
        no_pref = Preferences(assessment="No preference", workload="No preference", attendance="No preference", language="No preference", semester="No preference")
        score, notes = _preference_fit(candidate(), no_pref)
        self.assertIsNone(score)
        self.assertEqual(notes, [])
        results, _ = analyze_courses(home_course(), [candidate()], no_pref, use_gemini=False)
        self.assertIsNone(results[0]["suitability_score"])
        self.assertEqual(results[0]["suitability_assessment"]["status"], "No preference selected")

    def test_teaching_language_preference_uses_complete_proportions_only(self):
        english = dict(candidate(), teaching_language_distribution={"is_complete": True, "known_percentage": 100,
            "languages": [{"code": "ANG", "name": "English", "percentage": 100}]}, teaching_language=None)
        mixed = dict(candidate(), teaching_language_distribution={"is_complete": True, "known_percentage": 100,
            "languages": [{"code": "ANG", "name": "English", "percentage": 67}, {"code": "CAS", "name": "Spanish / Castilian", "percentage": 33}]}, teaching_language=None)
        incomplete = dict(candidate(), teaching_language_distribution={"is_complete": False, "known_percentage": 70,
            "unknown_percentage": 30, "languages": [{"code": "ANG", "name": "English", "percentage": 70}]}, teaching_language="English")
        pref = Preferences(language="English", assessment="No preference", attendance="No preference", workload="No preference", semester="No preference")
        self.assertEqual(_preference_fit_details(english, pref)[2]["evaluated_count"], 1)
        self.assertEqual(_preference_fit_details(english, pref)[0], 90)
        self.assertAlmostEqual(_preference_fit_details(mixed, pref)[0], 68.6, places=1)
        self.assertIsNone(_preference_fit_details(incomplete, pref)[0])
        spanish_guide_english_course = dict(candidate(), teaching_language="Spanish / Castilian")
        self.assertEqual(_preference_fit_details(spanish_guide_english_course, pref)[0], 25)
        unknown = dict(candidate(), teaching_language="XYZ")
        self.assertIsNone(_preference_fit_details(unknown, pref)[0])


class AcademicCompatibilityTests(unittest.TestCase):
    @staticmethod
    def evaluate(home=None, host=None, model=None):
        home = home or home_course()
        host = host or candidate()
        with patch("advisor._semantic_comparison", return_value=[model or semantic_model()]):
            return analyze_courses(home, [host], Preferences(workload="No preference"), use_gemini=True)[0][0]

    def test_ects_overlap_changes_without_changing_academic_similarity(self):
        low = semantic_model(overlapping_host_ects_estimate=1, overlapping_host_ects_min=0.5, overlapping_host_ects_max=1.5)
        high = semantic_model(overlapping_host_ects_estimate=4, overlapping_host_ects_min=3.5, overlapping_host_ects_max=4.5)
        low_result, high_result = self.evaluate(model=low), self.evaluate(model=high)
        self.assertEqual(low_result["academic_score"], high_result["academic_score"])
        self.assertLess(low_result["ects_content_overlap_score"], high_result["ects_content_overlap_score"])

    def test_matching_total_ects_does_not_rescue_unrelated_topics(self):
        unrelated = semantic_model(content_similarity=10, outcomes_similarity=10, topic_coverage=10,
            academic_relevance="No meaningful relationship", overlapping_host_ects_estimate=0,
            overlapping_host_ects_min=0, overlapping_host_ects_max=0)
        result = self.evaluate(model=unrelated)
        self.assertEqual(result["ects_volume_compatibility"], 100)
        self.assertEqual(result["ects_content_overlap_score"], 0)
        self.assertNotIn("ects_volume", result["academic_components"])
        self.assertLess(result["academic_score"], 40)

    def test_no_meaningful_relationship_is_not_presented_as_a_match(self):
        unrelated = semantic_model(content_similarity=10, outcomes_similarity=10, topic_coverage=10,
            academic_relevance="No meaningful relationship", overlapping_host_ects_estimate=0,
            overlapping_host_ects_min=0, overlapping_host_ects_max=0)
        with patch("advisor._semantic_comparison", return_value=[unrelated]):
            results, _ = analyze_courses(home_course(), [candidate()], Preferences(workload="No preference"), use_gemini=True)
        academic, balance, all_excluded = best_recommendations(results)
        self.assertIsNone(academic)
        self.assertIsNone(balance)
        self.assertFalse(all_excluded)
        self.assertTrue(results[0]["eligible"])
        self.assertIn("Not a plausible academic match", results[0]["academic_match_interpretation"])

    def test_missing_learning_outcomes_are_excluded_and_weights_redistributed(self):
        host = candidate(learning_outcomes=[])
        a = self.evaluate(host=host, model=semantic_model(outcomes_similarity=0))
        b = self.evaluate(host=host, model=semantic_model(outcomes_similarity=100))
        self.assertIsNone(a["academic_components"]["outcomes"])
        self.assertEqual(a["academic_score"], b["academic_score"])
        self.assertAlmostEqual(sum(a["academic_effective_weights"].values()), 100, delta=0.2)

    def test_missing_overlap_does_not_make_an_assessed_score_provisional(self):
        unknown = semantic_model(overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate", confidence="High")
        result = self.evaluate(model=unknown)
        self.assertEqual(result["academic_status"], "Assessed")
        self.assertIsNotNone(result["academic_score"])
        self.assertEqual(result["confidence"], "Medium")
        self.assertEqual(result["ects_overlap_status"], "Not reliably estimable")
        self.assertIsNone(result["ects_content_overlap_score"])

    def test_insufficient_content_evidence_has_no_numeric_academic_score(self):
        home = {**home_course(), "topics": [], "description": None}
        host = {**candidate(), "topics": [], "description": None}
        model = semantic_model(academic_relevance="Insufficient evidence", content_similarity=80, topic_coverage=80)
        result = self.evaluate(home, host, model)
        self.assertIsNone(result["academic_score"])
        self.assertEqual(result["academic_status"], "Insufficient evidence")

    def test_negative_model_label_without_content_evidence_remains_insufficient(self):
        home = {**home_course(), "topics": [], "description": None}
        host = {**candidate(), "topics": [], "description": None}
        model = semantic_model(academic_relevance="No meaningful relationship", content_similarity=0,
            topic_coverage=0, overlapping_host_ects_estimate=0, overlapping_host_ects_min=0,
            overlapping_host_ects_max=0)
        result = self.evaluate(home, host, model)
        self.assertEqual(result["academic_relevance"], "Insufficient evidence")
        self.assertIsNone(result["ects_content_overlap_score"])
        self.assertIsNone(result["academic_score"])
        self.assertEqual(result["academic_status"], "Insufficient evidence")

    def test_demonstrated_mismatch_is_not_discarded_as_insufficient(self):
        home = {**home_course(), "topics": ["marketing strategy", "market segmentation"], "topic_groups": [{"title": "Marketing", "subtopics": ["strategy"]}]}
        host = {**candidate(), "topics": ["soil chemistry", "crop pathology"], "topic_groups": [{"title": "Agronomy", "subtopics": ["soil"]}]}
        model = semantic_model(academic_relevance="Insufficient evidence", content_similarity=5, topic_coverage=0,
                               overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
                               overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate")
        result = self.evaluate(home, host, model)
        self.assertEqual(result["academic_relevance"], "No meaningful relationship")
        self.assertIsNotNone(result["academic_score"])
        self.assertEqual(result["academic_status"], "Assessed")

    def test_course_names_do_not_change_scoring_when_syllabus_evidence_is_identical(self):
        a = self.evaluate(home={**home_course(), "name": "Course X"}, host={**candidate(), "name": "Host Y"})
        b = self.evaluate(home={**home_course(), "name": "Different title"}, host={**candidate(), "name": "Another title"})
        self.assertEqual(a["academic_score"], b["academic_score"])
        self.assertEqual(a["overlapping_host_ects_estimate"], b["overlapping_host_ects_estimate"])

    def test_host_overlap_and_home_coverage_are_separate_directions(self):
        result = self.evaluate(model=semantic_model(home_content_coverage_pct=60, host_course_relevance_pct=35))
        self.assertEqual(result["overlapping_host_ects_min"], 3.5)
        self.assertEqual(result["home_content_coverage_pct"], 60)
        self.assertEqual(result["host_course_relevance_pct"], 35)

    def test_comparison_json_includes_estimates_weights_and_unavailable_states(self):
        result = self.evaluate(model=semantic_model())
        exported = json.loads(build_comparison_json(home_course(), Preferences().__dict__, "test", [result]))
        saved = exported["results"][0]
        for field in ("academic_relevance", "academic_effective_weights", "overlapping_host_ects_min", "overlap_estimate_method", "overlap_evidence", "home_content_coverage_pct", "host_course_relevance_pct", "suitability_assessment", "academic_status"):
            self.assertIn(field, saved)

    def test_syllabus_change_is_reflected_by_current_semantic_evaluation(self):
        def dynamic_comparison(home, hosts):
            topic_text = " ".join(hosts[0].get("topics", [])).lower()
            estimate = 4 if "marketing strategy" in topic_text else 0.5
            return [semantic_model(overlapping_host_ects_estimate=estimate, overlapping_host_ects_min=max(0, estimate-0.5),
                overlapping_host_ects_max=estimate+0.5, content_similarity=80 if estimate > 1 else 30,
                topic_coverage=75 if estimate > 1 else 25)]
        host_a, host_b = candidate(topics=["marketing strategy analytics"]), candidate(topics=["geology field mapping"])
        with patch("advisor._semantic_comparison", side_effect=dynamic_comparison):
            result_a = analyze_courses(home_course(), [host_a], Preferences(workload="No preference"), use_gemini=True)[0][0]
            result_b = analyze_courses(home_course(), [host_b], Preferences(workload="No preference"), use_gemini=True)[0][0]
        self.assertGreater(result_a["academic_score"], result_b["academic_score"])
        self.assertNotEqual(result_a["overlapping_host_ects_estimate"], result_b["overlapping_host_ects_estimate"])

    def test_model_only_point_without_an_uncertainty_range_is_unavailable(self):
        model = semantic_model(overlapping_host_ects_estimate=3, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Model-based estimate", confidence="High")
        result = self.evaluate(model=model)
        self.assertIsNone(result["overlapping_host_ects_estimate"])
        self.assertEqual(result["overlap_estimate_method"], "Cannot reliably estimate")
        self.assertEqual(result["confidence"], "Medium")

    def test_best_candidate_ranking_uses_academic_overlap_after_eligibility(self):
        low = semantic_model(0, overlapping_host_ects_estimate=1, overlapping_host_ects_min=0.5, overlapping_host_ects_max=1.5)
        high = semantic_model(1, overlapping_host_ects_estimate=5, overlapping_host_ects_min=4.5, overlapping_host_ects_max=5.5)
        with patch("advisor._semantic_comparison", return_value=[low, high]):
            results, _ = analyze_courses(home_course(), [candidate("Lower overlap"), candidate("Higher overlap")], Preferences(workload="No preference"), use_gemini=True)
        academic, balance, _ = best_recommendations(results)
        self.assertEqual(academic["name"], "Higher overlap")
        self.assertEqual(balance["name"], "Higher overlap")


class GeminiIntegrationTests(unittest.TestCase):
    def test_json_parser_ignores_trailing_prose_only_after_a_complete_valid_root(self):
        changes = []
        parsed = _parse_gemini_json_output('{"status":"ok"}\nCompleted successfully.', changes)
        self.assertEqual(parsed, {"status": "ok"})
        self.assertIn("trailing_non_json_text_ignored", [item["action"] for item in changes])

    def test_json_parser_handles_markdown_fences_and_short_preamble(self):
        changes = []
        parsed = _parse_gemini_json_output('Here is the requested result:\n```json\n{"status":"ok"}\n```', changes)
        self.assertEqual(parsed, {"status": "ok"})
        self.assertIn("leading_non_json_text_ignored", [item["action"] for item in changes])

    def test_json_parser_merges_concatenated_candidate_envelopes_in_index_order(self):
        changes = []
        first = {"candidates": [semantic_model(0), semantic_model(1)]}
        second = {"candidates": [semantic_model(2), semantic_model(3)]}
        parsed = _parse_gemini_json_output(json.dumps(first) + "\n" + json.dumps(second), changes)
        self.assertEqual([item["candidate_index"] for item in parsed["candidates"]], [0, 1, 2, 3])
        self.assertIn("concatenated_candidate_fragments_merged", [item["action"] for item in changes])

    def test_json_parser_wraps_concatenated_individual_candidate_objects(self):
        changes = []
        parts = [json.dumps(semantic_model(index)) for index in range(3)]
        parsed = _parse_gemini_json_output("".join(parts), changes)
        self.assertEqual([item["candidate_index"] for item in parsed["candidates"]], [0, 1, 2])

    def test_json_parser_rejects_conflicting_duplicate_candidates(self):
        first = semantic_model(0, content_similarity=55)
        conflicting = semantic_model(0, content_similarity=75)
        with self.assertRaisesRegex(ValueError, "Conflicting candidate JSON fragments"):
            _parse_gemini_json_output(json.dumps({"candidates": [first]}) + json.dumps({"candidates": [conflicting]}))

    def test_json_parser_rejects_truncated_or_malformed_additional_json(self):
        for raw in ('{"status":"ok"}{"status":', '{"status":"ok"}{not json}'):
            with self.subTest(raw=raw), self.assertRaises(json.JSONDecodeError):
                _parse_gemini_json_output(raw)

    def test_gemini_generate_merges_concatenated_candidate_fragments_before_validation(self):
        from pydantic import create_model
        from advisor import CandidateAnalysis

        envelope = create_model("ConcatenatedCandidateEnvelope", candidates=(list[CandidateAnalysis], ...))
        first = {"candidates": [semantic_model(0), semantic_model(1)]}
        second = {"candidates": [semantic_model(2), semantic_model(3)]}
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(
            output_text=json.dumps(first) + "\n" + json.dumps(second)
        )
        diagnostics = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            parsed = _gemini_generate(
                "Return one candidates envelope.", envelope, phase="semantic_comparison",
                diagnostics=diagnostics, use_response_schema=False,
            )
        self.assertEqual([item["candidate_index"] for item in parsed["candidates"]], [0, 1, 2, 3])
        self.assertTrue(any(
            item["action"] == "concatenated_candidate_fragments_merged"
            for item in diagnostics["response_normalizations"]
        ))

    def test_semantic_comparison_uses_compact_single_candidate_contract(self):
        response = semantic_model()
        with patch("advisor._gemini_generate", return_value=response) as generate:
            from advisor import _semantic_comparison, SemanticCandidateJudgement, _gemini_provider_schema
            result = _semantic_comparison(home_course(), [candidate()])
        prompt = generate.call_args.args[0]
        response_model = generate.call_args.args[1]
        schema = _gemini_provider_schema(response_model)
        schema_text = json.dumps(schema)
        self.assertIs(response_model, SemanticCandidateJudgement)
        self.assertTrue(generate.call_args.kwargs.get("use_response_schema"))
        self.assertEqual(generate.call_args.kwargs.get("candidate_count"), 1)
        self.assertIn("one JSON object for the single host candidate", prompt)
        self.assertIn("Do not estimate overlapping host ECTS", prompt)
        self.assertIn("do not use memorised course equivalences", prompt)
        self.assertNotIn("EvidencePoint", schema_text)
        self.assertNotIn("component_evidence", response_model.model_fields)
        self.assertNotIn("overlap_evidence", response_model.model_fields)
        self.assertNotIn("candidate_index", response_model.model_fields)
        self.assertLess(len(schema_text), 2500)
        self.assertEqual(result[0]["candidate_index"], 0)
        self.assertEqual(result[0]["request_diagnostics"]["candidate_index"], 0)
        self.assertLessEqual(schema_text.count("properties"), 4)
    def test_semantic_comparison_sends_one_isolated_request_per_candidate(self):
        from advisor import _semantic_comparison, SemanticCandidateJudgement
        hosts = [candidate("Host A"), candidate("Host B"), candidate("Host C"), candidate("Host D")]
        scores = {"Host A": 81, "Host B": 44, "Host C": 12, "Host D": 66}
        requests = []

        def fake_generate(prompt, response_model, **kwargs):
            self.assertIs(response_model, SemanticCandidateJudgement)
            self.assertEqual(kwargs.get("candidate_count"), 1)
            payload = json.loads(prompt.split("INPUT JSON:\n", 1)[1])
            self.assertIn("home", payload)
            self.assertIn("host_candidate", payload)
            self.assertNotIn("candidates", payload)
            self.assertNotIn("host_candidates", payload)
            self.assertNotIn("source_refs", payload["home"])
            self.assertNotIn("source_refs", payload["host_candidate"])
            self.assertNotIn("topics_source_refs", payload["home"])
            name = payload["host_candidate"]["name"]
            requests.append((name, payload["candidate_number"], len(json.dumps(payload))))
            return {
                "content_similarity": scores[name], "topic_coverage": scores[name],
                "outcomes_similarity": None, "level_similarity": None, "ects_compatibility": 100,
                "overlap_topics": [f"Evidence for {name}"], "partial_overlap_topics": [],
                "missing_topics": [], "unrelated_areas": [], "outcome_differences": [],
                "difficulty": "Unknown", "difficulty_reasons": [], "workload": "Unknown",
                "workload_reasons": [], "confidence": "Medium", "challenges": [],
                "explanation": f"The supplied material supports a judgement for {name}.",
            }

        with patch("advisor._gemini_generate", side_effect=fake_generate) as generate:
            results = _semantic_comparison(home_course(), hosts)

        self.assertEqual(generate.call_count, 4)
        self.assertEqual([entry[0] for entry in requests], ["Host A", "Host B", "Host C", "Host D"])
        self.assertEqual([entry[1] for entry in requests], [1, 2, 3, 4])
        self.assertEqual([item["candidate_index"] for item in results], [0, 1, 2, 3])
        self.assertEqual([item["content_similarity"] for item in results], [81, 44, 12, 66])
        self.assertEqual([item["request_diagnostics"]["candidate_name"] for item in results],
                         ["Host A", "Host B", "Host C", "Host D"])
        self.assertTrue(all(item["request_diagnostics"]["response_status"] == "compact_judgement_validated" for item in results))

    def test_comparison_prompt_uses_practical_erasmus_voice_with_compact_schema(self):
        response = semantic_model()
        with patch("advisor._gemini_generate", return_value=response) as generate:
            from advisor import _semantic_comparison
            _semantic_comparison(home_course(), [candidate()])
        self.assertTrue(generate.call_args.kwargs.get("use_response_schema"))
        prompt = generate.call_args.args[0]
        self.assertIn("Return exactly one JSON object", prompt)
        self.assertIn("pragmatic, experienced Erasmus student", prompt)
        self.assertIn("calm, direct, slightly informal", prompt)
        self.assertIn("Do not change facts, scores or evidence", prompt)
        self.assertIn("Never suggest falsifying absences", prompt)
        # Tone instructions remain presentation guidance; academic scoring and provenance are local.
        course = candidate(expected_student_hours=168, workload_hours_scope="total student workload",
                           assessment_components=[{"label": "Final examination", "weight_percent": 100,
                                                  "source_refs": ["host.html · Assessment"]}])
        self.assertEqual(course["expected_student_hours"], 168)
        self.assertEqual(course["assessment_components"][0]["source_refs"], ["host.html · Assessment"])
        self.assertEqual(_assessment_fit(course, "Prefer final examinations")[0], 90)
    def test_schema_state_limit_gets_actionable_diagnostic_with_schema_metrics(self):
        class TooManyStatesError(Exception):
            code = 400
            status = "INVALID_ARGUMENT"
            message = "The specified schema produces a constraint that has too many states for serving"

        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.side_effect = TooManyStatesError()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("minimal request", GeminiSmokeResponse, phase="prepare_courses")
        self.assertEqual(err.exception.category, "schema_too_complex")
        self.assertIn("schema_chars=", err.exception.diagnostic)
        self.assertIn("schema_properties=", err.exception.diagnostic)
        self.assertIn("schema_max_depth=", err.exception.diagnostic)
        self.assertEqual(client.interactions.create.call_count, 1)

    def test_missing_key_fails_explicitly_in_live_mode(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaises(GeminiAnalysisError) as err:
                prepare_courses(home_course(), [candidate()], use_gemini=True)
        self.assertEqual(err.exception.category, "missing_key")

    def test_mocked_live_response_maps_candidate_identity_and_mode(self):
        model = semantic_model(content_similarity=80, outcomes_similarity=70, topic_coverage=75, level_similarity=65,
            overlap_topics=["strategy"], missing_topics=["analytics lab not documented in supplied syllabus"],
            outcome_differences=["One outcome differs"], explanation="Supported by source excerpts.",
            evidence=[{"claim": "Strategy topic listed", "source_refs": ["host.html · section: Topics"]}])
        with patch("advisor._semantic_comparison", return_value=[model]):
            results, mode = analyze_courses(home_course(), [candidate("Host One")], Preferences(), use_gemini=True)
        self.assertIn("Live Gemini", mode)
        self.assertEqual(results[0]["name"], "Host One")
        self.assertEqual(results[0]["evidence"][0]["source_refs"], ["host.html · section: Topics"])
        self.assertEqual(results[0]["overlapping_host_ects_min"], 3.5)
        self.assertEqual(results[0]["academic_relevance"], "Strong relationship")
        self.assertIn("analytics lab", results[0]["missing_topics"][0])

    def test_bad_ai_scores_are_rejected(self):
        invalid = {"content_similarity": 140, "outcomes_similarity": 70, "topic_coverage": 75, "level_similarity": 65, "ects_compatibility": 100, "explanation": "bad"}
        with patch("advisor._gemini_generate", return_value=invalid):
            with self.assertRaises(GeminiAnalysisError) as err:
                from advisor import _semantic_comparison
                _semantic_comparison(home_course(), [candidate()])
        self.assertEqual(err.exception.category, "invalid_response")

    def test_provider_failures_are_classified_without_displaying_raw_details(self):
        self.assertEqual(_classify_provider_error(429, "resource exhausted"), "quota")
        self.assertEqual(_classify_provider_error(403, "secret key was rejected"), "auth")
        self.assertEqual(_classify_provider_error(404, "model not found"), "model")
        self.assertEqual(_classify_provider_error(400, "response schema is invalid"), "invalid_request")
        self.assertEqual(_classify_provider_error(400, "The specified schema produces a constraint that has too many states for serving"), "schema_too_complex")
        self.assertEqual(_classify_provider_error(None, "connection timeout"), "network")
        self.assertEqual(_classify_provider_error(503, "unexpected server response"), "temporary")
        for status in (500, 502, 504):
            self.assertEqual(_classify_provider_error(status, "temporary server error"), "temporary")
        self.assertEqual(_classify_provider_error(429, "temporarily unavailable"), "quota")

    def test_interactions_api_request_uses_structured_json_and_validates_text_output(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text='{"status":"ok"}')
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key", "GEMINI_MODEL": "configured-test-model"}, clear=False), patch("google.genai.Client", return_value=client) as client_factory:
            self.assertEqual(_gemini_generate("minimal request", GeminiSmokeResponse), {"status": "ok"})
        client_factory.assert_called_once_with(api_key="unit-test-key")
        request = client.interactions.create.call_args.kwargs
        self.assertEqual(request["model"], "configured-test-model")
        self.assertEqual(request["input"], "minimal request")
        self.assertEqual(request["response_format"], {"type": "text", "mime_type": "application/json", "schema": _gemini_provider_schema(GeminiSmokeResponse)})
        self.assertIs(request["store"], False)
        self.assertEqual(request["timeout"], 150)

    def test_gemini_provider_schema_simplifies_complex_pydantic_constraints(self):
        from pydantic import create_model
        from advisor import GeminiCourseFields, CandidateAnalysis

        course_envelope = create_model(
            "CourseReviewEnvelopeForSchemaTest",
            home=(GeminiCourseFields, ...),
            candidates=(list[GeminiCourseFields], ...),
        )
        comparison_envelope = create_model(
            "CourseComparisonEnvelopeForSchemaTest",
            candidates=(list[CandidateAnalysis], ...),
        )

        def _walk_schema_nodes(value):
            if isinstance(value, dict):
                yield value
                for nested in value.values():
                    yield from _walk_schema_nodes(nested)
            elif isinstance(value, list):
                for nested in value:
                    yield from _walk_schema_nodes(nested)

        for model in (course_envelope, comparison_envelope):
            schema = _gemini_provider_schema(model)
            serialized = json.dumps(schema)
            self.assertIn("$defs", schema)
            self.assertIn("$ref", serialized)
            for reference in (
                node.get("$ref")
                for node in _walk_schema_nodes(schema)
                if isinstance(node, dict) and "$ref" in node
            ):
                self.assertTrue(reference.startswith("#/$defs/"))
                definition_name = reference.split("/", 2)[-1]
                self.assertIn(definition_name, schema["$defs"])
            self.assertNotIn("anyOf", serialized)
            self.assertNotIn("enum", serialized)
            def schema_keys(value):
                if isinstance(value, dict):
                    yield from value.keys()
                    for nested in value.values():
                        yield from schema_keys(nested)
                elif isinstance(value, list):
                    for nested in value:
                        yield from schema_keys(nested)
            keys = set(schema_keys(schema))
            self.assertNotIn("minimum", keys)
            self.assertNotIn("maximum", keys)
            self.assertNotIn("minItems", keys)
            self.assertNotIn("maxItems", keys)
            self.assertLess(len(serialized), len(json.dumps(model.model_json_schema())) * 2)

        course_schema = _gemini_provider_schema(course_envelope)
        home_schema = course_schema["$defs"]["GeminiCourseFields"]
        self.assertLessEqual(len(home_schema["properties"]), 50)
        self.assertEqual(home_schema["properties"]["ects"]["type"], ["number", "null"])
        self.assertIn("ects", home_schema["required"])
        self.assertEqual(home_schema["properties"]["assessment_components"]["type"], "array")

    def test_json_mode_normalizes_single_string_and_null_collection_fields(self):
        from pydantic import create_model
        from advisor import GeminiCourseFields

        envelope = create_model(
            "CourseEnvelopeForShapeNormalizationTest",
            home=(GeminiCourseFields, ...),
            candidates=(list[GeminiCourseFields], ...),
        )
        response = {
            "home": {
                "name": "Artificial Intelligence",
                "teaching_language_evidence": "udl.html · section: Language of instruction",
                "topics": "Search algorithms",
                "assessment_components": {"label": "Term paper", "weight_percent": 50},
                "field_evidence": {"topics": "udl.html · section: Continguts"},
            },
            "candidates": [{
                "name": "Machine Learning",
                "teaching_language_evidence": None,
                "topics": ["Classification"],
            }],
        }
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(response))
        diagnostics = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            result = _gemini_generate(
                "Return course extraction JSON.", envelope,
                phase="prepare_courses", diagnostics=diagnostics, use_response_schema=False,
            )

        self.assertEqual(result["home"]["teaching_language_evidence"], ["udl.html · section: Language of instruction"])
        self.assertEqual(result["home"]["topics"], ["Search algorithms"])
        self.assertEqual(result["home"]["assessment_components"], [{"label": "Term paper", "weight_percent": 50}])
        self.assertEqual(result["home"]["field_evidence"]["topics"], ["udl.html · section: Continguts"])
        self.assertEqual(result["candidates"][0]["teaching_language_evidence"], [])
        self.assertEqual(diagnostics["response_status"], "pydantic_validated_with_normalization")
        self.assertIn(
            {"path": "response.home.teaching_language_evidence", "action": "single_string_wrapped_as_list", "from_type": "string"},
            diagnostics["response_normalizations"],
        )
        self.assertIn(
            {"path": "response.home.assessment_components", "action": "single_object_wrapped_as_list", "from_type": "object"},
            diagnostics["response_normalizations"],
        )
        self.assertIn(
            {"path": "response.candidates[0].teaching_language_evidence", "action": "null_to_empty_list", "from_type": "null"},
            diagnostics["response_normalizations"],
        )

    def test_semantic_json_normalizes_evidence_strings_and_missing_explanation(self):
        from pydantic import create_model
        from advisor import CandidateAnalysis, _normalise_gemini_model_object

        envelope = create_model("SemanticEnvelopeForShapeTest", candidates=(list[CandidateAnalysis], ...))
        raw = {"candidates": [{
            "candidate_index": 0,
            "content_similarity": 58,
            "topic_coverage": 61,
            "academic_relevance": "Meaningful relationship",
            "overlap_evidence": "Both syllabi document related machine-learning topics.",
            "component_evidence": {
                "content_similarity": "The course aims overlap conceptually.",
                "topic_coverage": ["Classification and clustering appear in both topic lists."],
            },
            "overlap_topics": "Classification",
            "missing_topics": ["Search algorithms"],
            "confidence": "Medium",
        }]}
        changes = []
        normalized = _normalise_gemini_model_object(raw, envelope, changes=changes)
        parsed = envelope.model_validate(normalized).model_dump(mode="json")
        candidate_item = parsed["candidates"][0]
        self.assertEqual(candidate_item["overlap_evidence"][0]["claim"], "Both syllabi document related machine-learning topics.")
        self.assertEqual(candidate_item["component_evidence"]["content_similarity"][0]["claim"], "The course aims overlap conceptually.")
        self.assertEqual(candidate_item["component_evidence"]["topic_coverage"][0]["claim"], "Classification and clustering appear in both topic lists.")
        self.assertIsNone(candidate_item["explanation"])
        self.assertTrue(any(change["action"] == "single_evidence_claim_wrapped_as_list" for change in changes))
        self.assertTrue(any(change["action"] == "evidence_claim_string_to_object" for change in changes))

    def test_semantic_literal_aliases_are_normalized_to_canonical_values(self):
        from pydantic import create_model
        from advisor import CandidateAnalysis, _normalise_gemini_model_object

        envelope = create_model("SemanticEnumEnvelopeForAliasTest", candidates=(list[CandidateAnalysis], ...))
        raw = {"candidates": [{
            "candidate_index": 0,
            "academic_relevance": "Partial compatibility (40–54)",
            "difficulty": "Moderate difficulty based on syllabus",
            "workload": "Not specified in the supplied guide",
            "confidence": "Moderate confidence in the available evidence",
        }]}
        changes = []
        normalized = _normalise_gemini_model_object(raw, envelope, changes=changes)
        parsed = envelope.model_validate(normalized).model_dump(mode="json")
        result = parsed["candidates"][0]

        self.assertEqual(result["academic_relevance"], "Limited relationship")
        self.assertEqual(result["difficulty"], "Medium")
        self.assertEqual(result["workload"], "Unknown")
        self.assertEqual(result["confidence"], "Medium")
        self.assertEqual(sum(change["action"] == "literal_alias_normalized" for change in changes), 4)

    def test_semantic_literal_aliases_cover_rubric_endpoints(self):
        from pydantic import create_model
        from advisor import CandidateAnalysis, _normalise_gemini_model_object

        envelope = create_model("SemanticEnumEnvelopeForRubricTest", candidates=(list[CandidateAnalysis], ...))
        expected = {
            "Very strong compatibility": "Strong relationship",
            "Meaningful compatibility": "Meaningful relationship",
            "Low compatibility": "Limited relationship",
            "Negligible compatibility": "No meaningful relationship",
            "Insufficient information": "Insufficient evidence",
        }
        for supplied, canonical in expected.items():
            with self.subTest(supplied=supplied):
                normalized = _normalise_gemini_model_object(
                    {"candidates": [{"candidate_index": 0, "academic_relevance": supplied}]}, envelope
                )
                parsed = envelope.model_validate(normalized)
                self.assertEqual(parsed.candidates[0].academic_relevance, canonical)

    def test_gemini_json_response_normalizes_semantic_enum_aliases_before_pydantic(self):
        from pydantic import create_model
        from advisor import CandidateAnalysis

        envelope = create_model("SemanticEnumEnvelopeForGeminiResponseTest", candidates=(list[CandidateAnalysis], ...))
        response = {"candidates": [{
            "candidate_index": 0,
            "academic_relevance": "Very strong compatibility",
            "difficulty": "Moderate",
            "workload": "Moderate workload",
            "confidence": "Moderate confidence",
        }]}
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(response))
        diagnostics = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            parsed = _gemini_generate(
                "Return semantic course-comparison JSON.", envelope,
                phase="semantic_comparison", diagnostics=diagnostics, use_response_schema=False,
            )

        self.assertEqual(parsed["candidates"][0]["academic_relevance"], "Strong relationship")
        self.assertEqual(parsed["candidates"][0]["difficulty"], "Medium")
        self.assertEqual(parsed["candidates"][0]["workload"], "Medium")
        self.assertEqual(parsed["candidates"][0]["confidence"], "Medium")
        self.assertEqual(diagnostics["response_status"], "pydantic_validated_with_normalization")
        self.assertEqual(sum(item["action"] == "literal_alias_normalized" for item in diagnostics["response_normalizations"]), 4)

    def test_unrecognized_semantic_literal_is_not_silently_coerced(self):
        from pydantic import create_model, ValidationError
        from advisor import CandidateAnalysis, _normalise_gemini_model_object

        envelope = create_model("SemanticEnumEnvelopeForRejectTest", candidates=(list[CandidateAnalysis], ...))
        changes = []
        normalized = _normalise_gemini_model_object(
            {"candidates": [{"candidate_index": 0, "academic_relevance": "Potentially related"}]},
            envelope, changes=changes,
        )
        self.assertTrue(any(change["action"] == "unrecognized_literal_left_for_validation" for change in changes))
        with self.assertRaises(ValidationError):
            envelope.model_validate(normalized)

    def test_comparison_prompt_declares_compact_categorical_vocabulary(self):
        response = semantic_model()
        with patch("advisor._gemini_generate", return_value=response) as generate:
            from advisor import _semantic_comparison, SemanticCandidateJudgement
            _semantic_comparison(home_course(), [candidate()])
        prompt = generate.call_args.args[0]
        response_model = generate.call_args.args[1]
        self.assertIs(response_model, SemanticCandidateJudgement)
        self.assertIn("difficulty: exactly `Low`, `Medium`, `High` or `Unknown`", prompt)
        self.assertIn("confidence: exactly `High`, `Medium` or `Low`", prompt)
        self.assertIn("85–100 very strong", prompt)
        self.assertNotIn("academic_relevance", response_model.model_fields)
        self.assertNotIn("candidate_index", response_model.model_fields)
    def test_json_mode_requests_json_mime_without_complex_schema(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text='{"status":"ok"}')
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            self.assertEqual(_gemini_generate("minimal request", GeminiSmokeResponse, use_response_schema=False), {"status": "ok"})
        self.assertEqual(client.interactions.create.call_args.kwargs["response_format"], {"type": "text", "mime_type": "application/json"})

    def test_json_mode_retries_once_after_client_validation_failure(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.side_effect = [
            SimpleNamespace(output_text='{"status":"not-ok"}'),
            SimpleNamespace(output_text='{"status":"ok"}'),
        ]
        diagnostics = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            result = _gemini_generate(
                "Return JSON with status ok.", GeminiSmokeResponse,
                phase="semantic_comparison", diagnostics=diagnostics, use_response_schema=False,
            )
        self.assertEqual(result, {"status": "ok"})
        self.assertEqual(client.interactions.create.call_count, 2)
        self.assertEqual(diagnostics["validation_repair_attempts"], 1)
        self.assertEqual(diagnostics["response_status"], "pydantic_validated_after_repair")
        self.assertIn("LOCAL VALIDATION ERRORS", client.interactions.create.call_args_list[1].kwargs["input"])

    def test_json_mode_does_not_coerce_unrelated_scalar_into_list_field(self):
        from pydantic import create_model
        from advisor import GeminiCourseFields

        envelope = create_model(
            "CourseEnvelopeForInvalidShapeTest",
            home=(GeminiCourseFields, ...),
            candidates=(list[GeminiCourseFields], ...),
        )
        response = {"home": {"teaching_language_evidence": 17}, "candidates": []}
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(response))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("Return course extraction JSON.", envelope, use_response_schema=False)
        self.assertEqual(err.exception.category, "invalid_response")
        self.assertIn("teaching_language_evidence", err.exception.diagnostic)

    def test_json_mode_omits_complex_provider_schema_but_keeps_pydantic_validation(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text='{"status":"ok"}')
        diagnostics = {}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            result = _gemini_generate(
                "Return only a JSON object with status=ok.", GeminiSmokeResponse,
                phase="prepare_courses", diagnostics=diagnostics, use_response_schema=False,
            )
        self.assertEqual(result, {"status": "ok"})
        request = client.interactions.create.call_args.kwargs
        self.assertEqual(request["response_format"], {"type": "text", "mime_type": "application/json"})
        self.assertEqual(diagnostics["response_mode"], "json_mime_type_client_validated")
        self.assertEqual(diagnostics["schema_chars"], 0)

        client.interactions.create.return_value = SimpleNamespace(output_text='{"status":"not-ok"}')
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("bad output", GeminiSmokeResponse, use_response_schema=False)
        self.assertEqual(err.exception.category, "invalid_response")

    def test_provider_schema_relaxes_generation_but_pydantic_still_rejects_invalid_values(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text='{"status":"not-ok"}')
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("minimal request", GeminiSmokeResponse)
        self.assertEqual(err.exception.category, "invalid_response")
        sent_schema = client.interactions.create.call_args.kwargs["response_format"]["schema"]
        self.assertEqual(sent_schema, _gemini_provider_schema(GeminiSmokeResponse))
        self.assertNotIn("const", json.dumps(sent_schema))

    def test_timeout_categories_and_configured_bounds(self):
        from advisor import _gemini_timeout_seconds
        class APITimeoutError(Exception):
            pass
        class ReadTimeout(Exception):
            pass
        class DeadlineExceeded(Exception):
            pass
        for error in (APITimeoutError(), TimeoutError(), ReadTimeout(), DeadlineExceeded()):
            self.assertEqual(_classify_provider_error(None, "", error), "timeout")
        self.assertEqual(_classify_provider_error(502, "gateway timeout", TimeoutError()), "temporary")
        self.assertEqual(_classify_provider_error(None, "Request timed out"), "timeout")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_gemini_timeout_seconds(), 150)
        with patch.dict(os.environ, {"GEMINI_REQUEST_TIMEOUT_SECONDS": "240"}, clear=False):
            self.assertEqual(_gemini_timeout_seconds(), 240)
        for value in ("0", "-3", "99999", "bad"):
            with patch.dict(os.environ, {"GEMINI_REQUEST_TIMEOUT_SECONDS": value}, clear=False):
                self.assertEqual(_gemini_timeout_seconds(), 150)

    def test_client_timeout_is_not_retried_and_has_safe_duration_diagnostics(self):
        class APITimeoutError(Exception):
            message = "Request timed out. This is a client-side timeout."
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.side_effect = APITimeoutError()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key", "GEMINI_REQUEST_TIMEOUT_SECONDS": "45"}, clear=False), patch("google.genai.Client", return_value=client), patch("advisor.time.sleep") as sleep:
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("minimal request", GeminiSmokeResponse, phase="prepare_courses", candidate_count=2, payload_chars=123, payload_kb=0.1)
        self.assertEqual(err.exception.category, "timeout")
        self.assertIn("request_duration_seconds=", err.exception.diagnostic)
        self.assertIn("payload_chars=123", err.exception.diagnostic)
        self.assertIn("timeout_seconds=45", err.exception.diagnostic)
        self.assertEqual(client.interactions.create.call_count, 1)
        sleep.assert_not_called()

    def test_gemini_retries_transient_errors_at_most_three_times_and_respects_retry_after(self):
        class TemporaryError(Exception):
            code = 503
            message = "service_unavailable"
            headers = {"Retry-After": "4"}
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.side_effect = [TemporaryError(), TemporaryError(), SimpleNamespace(output_text='{"status":"ok"}')]
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client), patch("advisor.time.sleep") as sleep:
            self.assertEqual(_gemini_generate("minimal request", GeminiSmokeResponse), {"status": "ok"})
        self.assertEqual(client.interactions.create.call_count, 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [4, 4])
        self.assertEqual(len({call.kwargs["model"] for call in client.interactions.create.call_args_list}), 1)

    def test_nontransient_provider_errors_are_not_retried(self):
        class QuotaError(Exception):
            code = 429
            message = "resource exhausted"
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.side_effect = QuotaError()
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client), patch("advisor.time.sleep") as sleep:
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("minimal request", GeminiSmokeResponse)
        self.assertEqual(err.exception.category, "quota")
        self.assertEqual(client.interactions.create.call_count, 1)
        sleep.assert_not_called()

    def test_interactions_invalid_json_and_schema_outputs_are_classified(self):
        for output in ("not json", '{"status":"not-ok"}'):
            client = MagicMock()
            client.__enter__.return_value = client
            client.interactions.create.return_value = SimpleNamespace(output_text=output)
            with self.subTest(output=output), patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
                with self.assertRaises(GeminiAnalysisError) as err:
                    _gemini_generate("minimal request", GeminiSmokeResponse)
            self.assertEqual(err.exception.category, "invalid_response")
            self.assertIn("pydantic_validation", err.exception.diagnostic)

    def test_invalid_request_logs_safe_provider_diagnostics_and_classifies_http_400(self):
        class FakeProviderError(Exception):
            code = 400
            status = "INVALID_ARGUMENT"
            message = "response schema is not supported"

        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.side_effect = FakeProviderError("response schema is not supported")
        with self.assertLogs("advisor", level="ERROR") as captured, patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            with self.assertRaises(GeminiAnalysisError) as err:
                _gemini_generate("private course contents", GeminiSmokeResponse)
        self.assertEqual(err.exception.category, "invalid_request")
        self.assertIn("http_status=400", err.exception.diagnostic)
        self.assertIn("phase=api_request", err.exception.diagnostic)
        self.assertIn("INVALID_ARGUMENT", " ".join(captured.output))
        logs = " ".join(captured.output)
        self.assertNotIn("unit-test-key", logs)
        self.assertNotIn("private course contents", logs)

    def test_smoke_test_validates_structured_reply_and_checks_missing_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            with self.assertRaises(GeminiAnalysisError) as err:
                run_gemini_smoke_test()
        self.assertEqual(err.exception.category, "missing_key")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("advisor._gemini_generate", return_value={"status": "ok"}) as generate:
            self.assertEqual(run_gemini_smoke_test(), {"status": "ok"})
        self.assertIs(generate.call_args.args[1], GeminiSmokeResponse)

    def test_three_host_candidates_remain_attached_to_their_source_identity(self):
        courses = [candidate("Host A"), candidate("Host B", ects=5), candidate("Host C", ects=3)]
        results, _ = analyze_courses(home_course(), courses, Preferences(), use_gemini=False)
        self.assertEqual({r["name"] for r in results}, {"Host A", "Host B", "Host C"})
        self.assertEqual({r["candidate_index"] for r in results}, {0, 1, 2})

    def test_semantic_comparison_ignores_nested_model_evidence_and_builds_provenance_locally(self):
        home = {
            **home_course(),
            "name": "Artificial Intelligence",
            "source_refs": ["udl.html · section: Continguts", "udl.html · section: Competencies"],
            "topics_source_refs": ["udl.html · section: Continguts"],
            "course_aim_source_refs": ["udl.html · section: Competencies"],
        }
        host = {
            **candidate("Machine Learning"),
            "source_refs": ["host.html · section: Topics", "host.html · section: Aim"],
            "topics_source_refs": ["host.html · section: Topics"],
            "course_aim_source_refs": ["host.html · section: Aim"],
        }
        raw = {
            "content_similarity": 58,
            "topic_coverage": 61,
            "overlap_topics": ["Classification and clustering"],
            "partial_overlap_topics": ["Data analysis methods"],
            "missing_topics": ["DFS, BFS and A* search algorithms"],
            "confidence": "Medium",
            # Legacy, nested and malformed fields are not part of the model-facing contract.
            "overlap_evidence": "fabricated evidence object",
            "component_evidence": {"topic_coverage": "not a structured point"},
            "evidence": [{"text": "not a claim", "source_refs": ["made-up.pdf"]}],
        }
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(raw))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            from advisor import _semantic_comparison
            result = _semantic_comparison(home, [host])[0]
        self.assertIn("Directly overlapping content: Classification and clustering", result["explanation"])
        self.assertEqual(result["explanation_origin"], "Locally synthesized from validated Gemini fields")
        self.assertEqual(result["overlap_topics"], ["Classification and clustering"])
        self.assertIsNone(result["overlapping_host_ects_estimate"])
        self.assertTrue(result["component_evidence"]["topic_coverage"][0]["source_refs"])
        self.assertTrue(all("made-up.pdf" not in point["source_refs"] for point in result["evidence"]))
        self.assertEqual(result["request_diagnostics"]["semantic_contract"], "single_candidate_compact_judgement_v2")
        self.assertEqual(result["request_diagnostics"]["provenance_mode"], "source_refs_built_locally")
    def test_semantic_model_cannot_supply_unverified_host_ects_overlap(self):
        home = {**home_course(), "source_refs": ["udl.html · section: Topics"], "topics_source_refs": ["udl.html · section: Topics"]}
        host = {**candidate(), "source_refs": ["host.html · section: Topics"], "topics_source_refs": ["host.html · section: Topics"]}
        raw = {
            "content_similarity": 40,
            "topic_coverage": 35,
            "confidence": "Low",
            # These extra values are intentionally ignored by the compact judgement contract.
            "overlapping_host_ects_estimate": 2.0,
            "overlapping_host_ects_min": 1.0,
            "overlapping_host_ects_max": 3.0,
            "overlap_evidence": "A credit estimate without source-specific allocation references.",
        }
        client = MagicMock()
        client.__enter__.return_value = client
        client.interactions.create.return_value = SimpleNamespace(output_text=json.dumps(raw))
        with patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False), patch("google.genai.Client", return_value=client):
            from advisor import _semantic_comparison
            result = _semantic_comparison(home, [host])[0]
        self.assertIsNone(result["overlapping_host_ects_estimate"])
        self.assertIsNone(result["overlapping_host_ects_min"])
        self.assertIsNone(result["overlapping_host_ects_max"])
        self.assertEqual(result["overlap_estimate_method"], "Cannot reliably estimate")
        self.assertEqual(result["request_diagnostics"]["ects_overlap_estimate"], "not_requested_from_model; unavailable unless a separate source-based method is implemented")
    def test_evidence_references_are_built_only_from_submitted_sources(self):
        invalid = {"content_similarity": 80, "outcomes_similarity": 70,
                   "topic_coverage": 75, "level_similarity": 65, "ects_compatibility": 100,
                   "explanation": "supported", "evidence": [{"claim": "Unverified", "source_refs": ["made-up.pdf page 99"]}]}
        with patch("advisor._gemini_generate", return_value=invalid):
            from advisor import _semantic_comparison
            result = _semantic_comparison(home_course(), [candidate()])[0]
        allowed_refs = set(home_course()["source_refs"]) | set(candidate()["source_refs"])
        for point in result["evidence"]:
            self.assertTrue(point["source_refs"])
            self.assertTrue(set(point["source_refs"]) <= allowed_refs)
        self.assertNotIn("made-up.pdf page 99", json.dumps(result["evidence"]))
class RealSyllabusAcademicRegressionTests(unittest.TestCase):
    FIXTURES = Path(__file__).parent / "tests" / "fixtures" / "ai_academic_regression"

    def read_course(self, filename: str, university: str) -> dict:
        document = extract_uploaded_document((self.FIXTURES / filename).read_bytes(), filename)
        return combine_course_sources(document, "", university)

    def setUp(self):
        self.home = self.read_course("udl_artificial_intelligence.htm", "UdL")
        self.hosts = {
            "Machine Learning": self.read_course("machine_learning.htm", "MENDELU"),
            "Computability and Complexity": self.read_course("computability_complexity.htm", "MENDELU"),
            "Computer Networks": self.read_course("computer_networks.htm", "MENDELU"),
            "Artificial Intelligence": self.read_course("artificial_intelligence.htm", "MENDELU"),
        }

    def test_udl_general_description_is_not_an_assessment_label(self):
        self.assertIsNone(self.home.get("description"))
        self.assertNotEqual(self.home.get("description"), "Pràctica P2")
        self.assertIsNone(self.home.get("course_aim"))
        self.assertEqual(self.home.get("learning_outcomes"), [])

    def test_udl_preserves_programmes_competencies_and_structured_topics_separately(self):
        self.assertGreaterEqual(len(self.home.get("degree_programmes", [])), 2)
        self.assertGreaterEqual(len(self.home.get("programme_competencies", [])), 1)
        self.assertEqual(self.home.get("learning_outcomes"), [])
        topics = " ".join(self.home.get("topics", []))
        for expected in ("DFS", "BFS", "IDS", "UCS", "BestH", "A*", "Bayesià", "k-means"):
            self.assertIn(expected, topics)
        self.assertGreaterEqual(len(self.home.get("topic_groups", [])), 3)
        self.assertTrue(all(group.get("source_ref") for group in self.home["topic_groups"]))

    def test_udl_assessment_objectives_remain_associated_with_their_activities(self):
        objectives = {group["activity_code"]: group["objectives"] for group in self.home["assessment_objectives"]}
        self.assertEqual(set(objectives), {"PE1", "PE2", "P1", "P2"})
        self.assertTrue(any("cerca" in item.casefold() for item in objectives["PE1"]))
        self.assertTrue(any("aprenentatge supervisat" in item.casefold() for item in objectives["PE2"]))
        self.assertNotIn("Pràctica P2", self.home.get("learning_outcomes", []))
        self.assertTrue(all(group["source_refs"] for group in self.home["assessment_objectives"]))

    def test_udl_assessment_weights_are_25_percent_and_participation_is_points(self):
        profile = _assessment_profile(self.home)
        percentages = [row for row in profile["components"] if row["weight_percent"] is not None]
        points = [row for row in profile["components"] if row["points_value"] is not None]
        self.assertEqual([row["weight_percent"] for row in percentages], [25.0, 25.0, 25.0, 25.0])
        self.assertEqual(profile["weight_total_percent"], 100.0)
        self.assertEqual([(row["label"], row["points_value"], row["weighting_unit"]) for row in points],
                         [("Participació Classe", 0.5, "points")])

    def test_mendelu_aim_is_not_mislabeled_as_description_or_formal_outcome(self):
        for course in self.hosts.values():
            self.assertTrue(course.get("course_aim"), course.get("name"))
            self.assertIsNone(course.get("description"))
            self.assertEqual(course.get("learning_outcomes"), [])
            self.assertTrue(course.get("course_aim_source_refs"))

    def test_machine_learning_assessment_50_50_and_actual_topic_evidence(self):
        course = self.hosts["Machine Learning"]
        profile = _assessment_profile(course)
        self.assertTrue(profile["weights_documented"])
        self.assertEqual(profile["weight_total_percent"], 100.0)
        self.assertEqual({row["label"]: row["weight_percent"] for row in profile["components"]},
                         {"Term paper": 50.0, "Final oral exam": 50.0})
        topics = " ".join(course.get("topics", []) + [sub for group in course.get("topic_groups", []) for sub in group.get("subtopics", [])]).casefold()
        for expected in ("classification", "bayesian", "decision trees", "clustering", "k-means"):
            self.assertIn(expected, topics)
        self.assertTrue(all(row["source_refs"] for row in profile["components"]))

    def test_four_mendelu_mobility_statuses_keep_conditional_wording(self):
        self.assertEqual(self.hosts["Machine Learning"]["mobility_status"], "Available")
        for name in ("Computability and Complexity", "Computer Networks", "Artificial Intelligence"):
            self.assertEqual(self.hosts[name]["mobility_status"], "Available with conditions")
            self.assertTrue(self.hosts[name].get("mobility_conditions"))
            self.assertEqual(self.hosts[name]["mobility_conditions"], self.hosts[name]["mobility_source_text"])
        self.assertIn("discussed with teachers in advance", self.hosts["Computability and Complexity"]["mobility_conditions"])
        self.assertIn("course supervisor", self.hosts["Computer Networks"]["mobility_conditions"])
        self.assertIn("lecturer instructions", self.hosts["Artificial Intelligence"]["mobility_conditions"])

    def test_artificial_intelligence_keeps_aim_without_inventing_missing_english_topics(self):
        course = self.hosts["Artificial Intelligence"]
        self.assertEqual(course.get("ects"), 5.0)
        self.assertTrue(course.get("course_aim"))
        self.assertEqual(course.get("topics"), [])
        self.assertEqual(course.get("topic_groups"), [])
        self.assertEqual(course.get("learning_outcomes"), [])

    def test_ai_course_content_absence_reference_is_preserved_in_canonical_sources(self):
        import advisor as advisor_module
        course = self.hosts["Artificial Intelligence"]
        content_ref = course["course_content_source_refs"][0]
        self.assertIn(content_ref, course["source_refs"])

        evidence, component_evidence = advisor_module._build_local_semantic_evidence(
            {"missing_topics": ["Supervised learning"]}, self.home, course
        )
        gap = next(point for point in evidence if "not evidenced in the supplied MENDELU language version" in point["claim"])
        self.assertIn(content_ref, gap["source_refs"])
        self.assertIn(self.home["topics_source_refs"][0], gap["source_refs"])
        host_topic_claim = next(point for point in component_evidence["topic_coverage"]
                                if "Host-course source explicitly states" in point["claim"])
        self.assertEqual(host_topic_claim["source_refs"], [content_ref])

    def test_ai_course_aim_and_udl_assessment_objectives_enable_proxy_outcomes_score(self):
        from advisor import _academic_evaluation
        model = semantic_model(topic_coverage=60, outcomes_similarity=70, level_similarity=75,
                               overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
                               overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate")
        result = _academic_evaluation(self.home, self.hosts["Artificial Intelligence"], model)
        reasons = result["academic_component_reasons"]
        self.assertIn("not been saved in the supplied language version", reasons["topics"])
        self.assertNotIn("outcomes", reasons)
        self.assertEqual(result["academic_components"]["outcomes"], 70)
        basis = result["academic_outcome_evidence_basis"]
        self.assertIn("course-specific assessment objectives", basis["home"])
        self.assertIn("explicit intended skills in the course aim", basis["candidate"])
        self.assertTrue(basis["is_proxy_comparison"])
        self.assertIn("multiple degree programmes", reasons["level"])

    def test_previous_json_only_contained_three_host_candidates(self):
        previous = json.loads((self.FIXTURES / "previous_comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(len(previous.get("results", [])), 3)
        self.assertEqual(len(self.hosts), 4)

    def test_udl_topics_are_cleaned_and_four_assessment_objective_groups_keep_provenance(self):
        self.assertNotIn("El contingut del curs és el següent:", self.home.get("topics", []))
        self.assertEqual(len(self.home.get("topic_groups") or []), 3)
        self.assertTrue(self.home.get("topics_source_refs"))
        self.assertTrue(self.home.get("programme_competencies_source_refs"))
        self.assertTrue(self.home.get("assessment_objectives_source_refs"))
        self.assertEqual(len(self.home.get("assessment_objectives") or []), 4)
        self.assertEqual(len(self.home.get("assessment_components") or []), 5)
        self.assertEqual([row.get("weight_percent") for row in self.home["assessment_components"][:4]], [25.0] * 4)
        self.assertEqual(self.home["assessment_components"][4].get("points_value"), 0.5)
        self.assertIsNone(self.home.get("description"), "No official UdL overview is labelled in the source; assessment activity text must not be substituted.")

    def test_mendelu_aim_and_course_content_availability_are_explicit_in_parser_profile(self):
        for name, course in self.hosts.items():
            self.assertTrue(course.get("course_aim"), name)
            self.assertTrue(course.get("course_aim_source_refs"), name)
            self.assertTrue(course.get("mobility_source_refs"), name)
        ai = self.hosts["Artificial Intelligence"]
        self.assertEqual(ai.get("topic_detail_status"), "Unavailable in supplied language version")
        self.assertIn("has not been saved in this language version", ai.get("course_content_source_text", ""))
        self.assertEqual(ai.get("topics"), [])
        self.assertEqual(ai.get("topic_groups"), [])
        self.assertEqual(ai.get("ects"), 5.0)

    def test_field_provenance_audit_includes_catalogue_and_explicit_absence_references(self):
        import advisor as advisor_module
        home_audit = advisor_module._field_availability(self.home)
        self.assertTrue(any("credits ects" in ref for ref in home_audit["ects"]["source_refs"]))
        self.assertTrue(any("caracter" in ref for ref in home_audit["degree_programmes"]["source_refs"]))
        ai_audit = advisor_module._field_availability(self.hosts["Artificial Intelligence"])
        self.assertEqual(ai_audit["topics"]["state"], "source_explicitly_unavailable")
        self.assertTrue(any("Course content" in ref for ref in ai_audit["topic_groups"]["source_refs"]))
        self.assertTrue(ai_audit["course_aim"]["source_refs"])
        self.assertTrue(ai_audit["mobility_source_text"]["source_refs"])

    def test_payload_builders_include_actual_source_evidence_and_explicit_missingness(self):
        extraction = build_course_extraction_payload(self.home, list(self.hosts.values()))
        home_payload = extraction["home"]
        self.assertIsNone(home_payload.get("description"))
        self.assertIn("topics", home_payload)
        self.assertIn("assessment_objectives", home_payload)
        self.assertIn("PE1", {item.get("activity_code") for item in home_payload["assessment_objectives"]})
        ai_index = next(i for i, row in enumerate(extraction["candidates"]) if row.get("course_code") == "ENA-AI")
        ai_payload = extraction["candidates"][ai_index]
        self.assertIn("state space search", ai_payload.get("course_aim", "").casefold())
        self.assertIn("not been saved in this language version", ai_payload.get("course_content_source_text", ""))
        self.assertFalse(ai_payload["field_availability"]["topics"]["available"])
        self.assertTrue(ai_payload["field_availability"]["course_aim"]["available"])
        self.assertTrue(ai_payload["field_availability"]["mobility_source_text"]["available"])
        semantic = build_semantic_comparison_payload(self.home, list(self.hosts.values()))
        semantic_ai = next(row for row in semantic["candidates"] if row.get("course_code") == "ENA-AI")
        self.assertIn("course_aim", semantic_ai)
        self.assertNotIn("topics", semantic_ai, "An explicitly absent topic list must not be fabricated or emitted as content.")
        self.assertEqual(semantic_ai["topic_detail_status"], "Unavailable in supplied language version")
        self.assertFalse(semantic_ai["field_availability"]["topics"]["available"])
        self.assertTrue(semantic_ai["field_availability"]["course_aim"]["available"])

    def test_prepare_courses_audits_the_exact_payload_and_preserves_parser_authoritative_data(self):
        captured = {}
        def fake_generate(prompt, response_model, **kwargs):
            captured["prompt"] = prompt
            captured["diagnostics"] = kwargs["diagnostics"]
            captured["use_response_schema"] = kwargs.get("use_response_schema")
            return {"home": {}, "candidates": [{} for _ in self.hosts]}
        with patch("advisor._gemini_generate", side_effect=fake_generate):
            reviewed_home, reviewed_hosts, mode = prepare_courses(self.home, list(self.hosts.values()), use_gemini=True)
        self.assertFalse(captured["use_response_schema"], "Large course-extraction envelopes must use prompted JSON text plus local Pydantic validation.")
        self.assertIn("Return ONLY one valid JSON object", captured["prompt"])
        self.assertIn("state space search", captured["prompt"].casefold())
        self.assertIn("The content of the course has not been saved in this language version.", captured["prompt"])
        self.assertIn("Active lecture/seminar/workshop/tutorial participation", captured["prompt"])
        self.assertTrue(captured["diagnostics"]["payload_field_audit"]["home"]["assessment_objectives"]["available"])
        self.assertIn("merge_audit", captured["diagnostics"])
        self.assertTrue(reviewed_home.get("_gemini_extraction_audit"))
        self.assertEqual(len(reviewed_hosts), 4)
        reviewed_ai = next(row for row in reviewed_hosts if row.get("course_code") == "ENA-AI")
        self.assertTrue(reviewed_ai.get("course_aim"))
        self.assertEqual(reviewed_ai.get("topic_detail_status"), "Unavailable in supplied language version")
        self.assertEqual(reviewed_ai.get("mobility_status"), "Available with conditions")

    def test_assessment_reconciliation_adds_new_source_rows_without_overwriting_reviewed_components(self):
        source = self.hosts["Machine Learning"]["assessment_components"]
        final = next(row for row in source if row.get("label") == "Final oral exam")
        reviewed_final = {**final, "weight_percent": 55.0, "reviewed_by_student": True,
                          "manual_review_provenance": "Student changed the exam weight",
                          "component_key": assessment_component_identity(final)}
        reconciled = reconcile_assessment_components(source, [reviewed_final])
        self.assertEqual({row["label"]: row["weight_percent"] for row in reconciled},
                         {"Term paper": 50.0, "Final oral exam": 55.0})
        self.assertTrue(next(row for row in reconciled if row["label"] == "Final oral exam")["reviewed_by_student"])
        self.assertEqual(len(reconciled), 2)

    def test_assessment_tombstone_prevents_reintroducing_a_user_removed_source_component(self):
        source = self.hosts["Machine Learning"]["assessment_components"]
        removed_key = assessment_component_identity(next(row for row in source if row.get("label") == "Term paper"))
        reconciled = reconcile_assessment_components(source, [], [removed_key])
        self.assertEqual([row["label"] for row in reconciled], ["Final oral exam"])

    def test_review_merge_refreshes_source_fields_but_keeps_explicit_manual_corrections(self):
        source = {"course_aim": "New source aim", "topics": ["Fresh topic"], "assessment_components": [
            {"activity_code": "EX", "label": "Final exam", "weight_percent": 50, "source_refs": ["new.htm · Assessment"]},
            {"activity_code": "TP", "label": "Term paper", "weight_percent": 50, "source_refs": ["new.htm · Assessment"]}],
            "source_refs": ["new.htm · Assessment"]}
        reviewed = {"course_aim": "Student corrected aim", "topics": ["Stale topic"],
            "manual_review_overrides": ["course_aim"], "assessment_manual_override": True,
            "assessment_components": [{"activity_code": "EX", "label": "Final exam", "weight_percent": 60,
                "source_refs": ["old.htm · Assessment"], "reviewed_by_student": True,
                "manual_review_provenance": "Student correction"}]}
        merged = reconcile_reviewed_course(source, reviewed)
        self.assertEqual(merged["course_aim"], "Student corrected aim")
        self.assertEqual(merged["topics"], ["Fresh topic"])
        self.assertEqual({row["activity_code"]: row["weight_percent"] for row in merged["assessment_components"]},
                         {"EX": 60, "TP": 50})
        self.assertTrue(merged["assessment_manual_override"])

    def test_unchanged_input_preserves_prior_source_assessment_rows_after_candidate_added(self):
        prior_component = {
            "label": "Group project", "description": "Group project",
            "weight_percent": 100, "source_refs": ["host.html · Assessment"],
        }
        reviewed = {
            "assessment_components": [prior_component],
            "assessment_methods": ["Group project"],
        }
        fresh_profile = {
            "name": "International Marketing",
            "source_text": "International Marketing\nECTS: 6\nTopics: marketing strategy",
            "assessment_components": [],
        }

        # If the source input changed, an unmatched old parser row is stale and
        # must not be reintroduced merely because it was in an earlier profile.
        changed_source = reconcile_reviewed_course(fresh_profile, reviewed)
        self.assertEqual(changed_source["assessment_components"], [])

        # Adding a different candidate does not change this candidate's document.
        # Preserve its earlier source-backed assessment even if local re-extraction
        # temporarily fails to reproduce that row.
        unchanged_source = reconcile_reviewed_course(
            fresh_profile, reviewed, preserve_unmodified_assessment=True
        )
        self.assertEqual(len(unchanged_source["assessment_components"]), 1)
        self.assertEqual(
            _assessment_profile(unchanged_source)["dominant_format"], "Project"
        )

    def test_computer_networks_minimum_pass_rule_excludes_nearby_grade_weights(self):
        rules = self.hosts["Computer Networks"].get("minimum_pass_requirements") or []
        self.assertEqual(len(rules), 1)
        self.assertEqual(rules[0]["minimum_percent"], 60.0)
        self.assertEqual(rules[0]["label"], "Assessment blocks")
        self.assertIn("60% success rate required in each block", rules[0]["conditions"].casefold())

    def test_minimum_pass_requirements_preserve_exact_rule_excerpt_and_distinct_projects(self):
        network_rules = self.hosts["Computer Networks"].get("minimum_pass_requirements") or []
        self.assertEqual(len(network_rules), 1)
        self.assertEqual(network_rules[0]["minimum_percent"], 60.0)
        self.assertEqual(network_rules[0]["conditions"],
                         "The 60% success rate required in each block, which corresponds to the E mark")
        self.assertNotIn("Assessment criteria ratio", network_rules[0]["conditions"])
        self.assertNotIn("Recomended reading", network_rules[0]["conditions"])
        ai_rules = self.hosts["Artificial Intelligence"].get("minimum_pass_requirements") or []
        self.assertEqual(len(ai_rules), 2)
        self.assertTrue(all(rule["minimum_percent"] == 60.0 for rule in ai_rules))
        self.assertTrue(any("semestral project" in rule["conditions"] for rule in ai_rules))
        self.assertTrue(any("data mining project" in rule["conditions"] for rule in ai_rules))
        self.assertTrue(all(rule["source_refs"] for rule in ai_rules))

    def test_artificial_intelligence_assessment_distribution_is_complete_and_source_backed(self):
        profile = _assessment_profile(self.hosts["Artificial Intelligence"])
        self.assertTrue(profile["weights_documented"])
        self.assertEqual(profile["weight_total_percent"], 100.0)
        self.assertEqual({row["label"]: row["weight_percent"] for row in profile["components"]}, {
            "Active lecture/seminar/workshop/tutorial participation": 50.0,
            "Term paper": 20.0,
            "Presentation or defence": 5.0,
            "Mid-term test(s)": 5.0,
            "Final oral exam": 20.0,
        })
        self.assertTrue(all(row.get("source_refs") for row in profile["components"]))

    def test_score_uses_assessed_skills_proxy_and_overlap_stays_separate(self):
        from advisor import _academic_evaluation
        model = semantic_model(content_similarity=57, topic_coverage=57, outcomes_similarity=99,
            level_similarity=99, overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate")
        result = _academic_evaluation(self.home, self.hosts["Machine Learning"], model)
        self.assertEqual(result["academic_score"], 66)
        self.assertEqual(result["academic_relevance"], "Meaningful relationship")
        self.assertEqual(result["academic_components"]["outcomes"], 99)
        self.assertIsNone(result["academic_components"]["level"])
        self.assertTrue(result["academic_outcome_evidence_basis"]["is_proxy_comparison"])
        self.assertEqual(result["ects_overlap_status"], "Not reliably estimable")
        self.assertIsNone(result["overlapping_host_ects_estimate"])

    def test_partial_preference_score_discloses_one_of_three_evaluated_criteria(self):
        preferences = Preferences(assessment="Prefer final examinations",
            attendance="Prefer less mandatory attendance", workload="Moderate workload")
        score, notes, details = _preference_fit_details(
            self.hosts["Machine Learning"], preferences, academic_score=57, home_course=self.home)
        self.assertIsNotNone(score)
        self.assertEqual(details["status"], "Limited evidence")
        self.assertEqual(details["evaluated_count"], 1)
        self.assertEqual(details["requested_count"], 3)
        self.assertEqual(details["evaluated_criteria"], ["assessment"])
        self.assertEqual(set(details["not_evaluated_criteria"]), {"attendance", "workload"})

    def test_selected_udl_double_degree_enables_explicit_bachelor_level_comparison(self):
        from advisor import _academic_evaluation
        home = {**self.home, "degree_programme_selected": "Doble titulació: Grau en Enginyeria Informàtica i Grau en Administració i Direcció d'Empreses"}
        model = semantic_model(content_similarity=70, topic_coverage=70, outcomes_similarity=60, level_similarity=45,
            overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate")
        result = _academic_evaluation(home, self.hosts["Machine Learning"], model)
        self.assertEqual(result["academic_components"]["level"], 45)
        self.assertNotIn("level", result["academic_components_unavailable"])

    def test_assessment_and_exam_labels_are_not_used_as_course_descriptions(self):
        from advisor import _academic_evaluation, build_semantic_comparison_payload, _usable_academic_description
        home = {**self.home, "description": "Participació Classe", "assessment_methods": ["Participació Classe"],
                "description_source_refs": [], "manual_review_overrides": ["description"],
                "degree_programme_selected": "Doble titulació: Grau en Enginyeria Informàtica i Grau en Administració i Direcció d'Empreses"}
        host = {**self.hosts["Machine Learning"], "description": "Final oral exam",
                "assessment_methods": ["Final oral exam"], "description_source_refs": []}
        self.assertIsNone(_usable_academic_description(home))
        self.assertIsNone(_usable_academic_description(host))
        payload = build_semantic_comparison_payload(home, [host])
        self.assertNotIn("description", payload["home"])
        self.assertNotIn("description", payload["candidates"][0])
        self.assertIn("degree_programme_selected", payload["home"])
        model = semantic_model(content_similarity=70, topic_coverage=70, outcomes_similarity=None, level_similarity=None,
            overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate")
        result = _academic_evaluation(home, host, model)
        self.assertNotIn("Home: course description", result["academic_evidence_sources_used"])
        self.assertNotIn("Candidate: course description", result["academic_evidence_sources_used"])

    def test_ai_aim_level_matches_are_cited_to_the_aim_not_missing_topic_placeholder(self):
        from advisor import _build_local_semantic_evidence
        host = self.hosts["Artificial Intelligence"]
        item = {"overlap_topics": ["State space search"], "partial_overlap_topics": ["Intelligent agents"],
                "missing_topics": ["Supervised learning"], "unrelated_areas": []}
        evidence, _ = _build_local_semantic_evidence(item, self.home, host)
        conceptual = [point for point in evidence if "Conceptual relationship identified" in point["claim"]]
        partial = [point for point in evidence if "Partial conceptual relationship" in point["claim"]]
        gaps = [point for point in evidence if "not evidenced in the supplied MENDELU language version" in point["claim"]]
        self.assertEqual(len(conceptual), 1)
        self.assertEqual(len(partial), 1)
        self.assertIn(host["course_aim_source_refs"][0], conceptual[0]["source_refs"])
        self.assertIn(host["course_aim_source_refs"][0], partial[0]["source_refs"])
        self.assertNotIn(host["course_content_source_refs"][0], conceptual[0]["source_refs"])
        self.assertTrue(gaps)
        self.assertIn(host["course_content_source_refs"][0], gaps[0]["source_refs"])

    def test_evidence_completeness_uses_four_distinct_academic_dimensions(self):
        from advisor import _academic_evaluation
        home = {**self.home, "degree_programme_selected": "Doble titulació: Grau en Enginyeria Informàtica i Grau en Administració i Direcció d'Empreses"}
        model = semantic_model(content_similarity=70, topic_coverage=70, outcomes_similarity=70, level_similarity=50,
            overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate")
        result = _academic_evaluation(home, self.hosts["Machine Learning"], model)
        completeness = result["academic_evidence_completeness"]
        self.assertEqual(len(completeness["home"]), 4)
        self.assertNotIn("competencies_or_assessment_objectives", completeness["home"])
        self.assertEqual(completeness["score"], 88)

    def test_assessed_skill_evidence_is_cited_to_both_source_profiles(self):
        from advisor import _build_local_semantic_evidence
        home = {**self.home, "learning_outcomes": [], "assessment_objectives": [
            {"activity_code": "PE1", "objectives": ["Design and implement search algorithms"],
             "source_refs": [self.home["source_refs"][0]]}],
            "assessment_objectives_source_refs": [self.home["source_refs"][0]]}
        host = {**self.hosts["Machine Learning"], "learning_outcomes": []}
        item = {"overlap_topics": [], "partial_overlap_topics": [], "missing_topics": [], "unrelated_areas": []}
        evidence, component_evidence = _build_local_semantic_evidence(item, home, host)
        self.assertTrue(component_evidence["outcomes_similarity"])
        joined_refs = {ref for point in component_evidence["outcomes_similarity"] for ref in point["source_refs"]}
        self.assertIn(self.home["source_refs"][0], joined_refs)
        self.assertIn(host["course_aim_source_refs"][0], joined_refs)

    def test_scoring_uses_topics_across_different_structures_and_without_learning_outcomes(self):
        from advisor import _academic_evaluation
        home = {"name": "UdL AI", "topics": [], "topic_groups": [
            {"title": "Search algorithms", "subtopics": ["DFS", "BFS", "A*"]},
            {"title": "Machine learning", "subtopics": ["Bayesian learning", "decision trees"]}],
            "learning_outcomes": [], "source_refs": ["home.html · topics"]}
        host = {"name": "MENDELU candidate", "topics": ["DFS", "BFS", "Turing machines", "routing", "Bayesian learning"],
            "learning_outcomes": [], "source_refs": ["host.html · topics"], "ects": 5}
        model = semantic_model(content_similarity=28, topic_coverage=20, outcomes_similarity=99,
            overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate",
            confidence="High", evidence=[
                {"claim": "Search terms are documented", "source_refs": ["home.html · topics"]},
                {"claim": "Candidate topics are documented", "source_refs": ["host.html · topics"]}])
        result = _academic_evaluation(home, host, model)
        self.assertIsNotNone(result["academic_score"])
        self.assertGreaterEqual(result["academic_score"], 20)
        self.assertEqual(result["academic_status"], "Assessed")
        self.assertEqual(result["confidence"], "High")
        self.assertEqual(result["academic_components"]["outcomes"], None)
        self.assertEqual(result["academic_components"]["topics"], 20)
        self.assertEqual(result["ects_overlap_status"], "Not reliably estimable")
        self.assertIsNone(result["overlapping_host_ects_estimate"])
        self.assertIn("Home: topic groups", result["academic_evidence_sources_used"])
        self.assertIn("Candidate: structured topics", result["academic_evidence_sources_used"])

    def test_detailed_but_unrelated_topics_produce_assessed_negligible_score_not_insufficient(self):
        from advisor import _academic_evaluation
        home = {"topics": ["DFS", "BFS", "A*", "Bayesian learning"], "source_refs": ["home.html · topics"]}
        host = {"topics": ["Ethernet", "IP addressing", "TCP protocols", "network routing"], "source_refs": ["host.html · topics"]}
        model = semantic_model(content_similarity=8, topic_coverage=5, outcomes_similarity=None,
            overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate",
            confidence="High", evidence=[
                {"claim": "Home topics are detailed", "source_refs": ["home.html · topics"]},
                {"claim": "Host topics are detailed", "source_refs": ["host.html · topics"]}])
        result = _academic_evaluation(home, host, model)
        self.assertEqual(result["academic_status"], "Assessed")
        self.assertLess(result["academic_score"], 20)
        self.assertEqual(result["academic_relevance"], "No meaningful relationship")
        self.assertEqual(result["confidence"], "High")

    def test_course_aims_can_support_a_score_when_topic_list_is_missing(self):
        from advisor import _academic_evaluation
        home = {"course_aim": "Artificial intelligence search and learning methods", "topics": ["Search", "Machine learning"], "source_refs": ["home.html · aim"]}
        host = {"course_aim": "State-space search, non-deterministic methods, intelligent agents and cloud AI", "topics": [], "learning_outcomes": [], "source_refs": ["ai.html · aim"]}
        model = semantic_model(content_similarity=72, topic_coverage=99, outcomes_similarity=99,
            overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate", confidence="Medium")
        result = _academic_evaluation(home, host, model)
        self.assertEqual(result["academic_score"], 72)
        self.assertEqual(result["academic_status"], "Assessed")
        self.assertEqual(result["academic_components"]["topics"], None)
        self.assertEqual(result["academic_components"]["outcomes"], None)
        self.assertEqual(result["confidence"], "Medium")

    def test_semantic_prompt_receives_aim_competency_objective_and_topic_group_evidence(self):
        from advisor import _semantic_comparison
        home = {"name": "UdL AI", "description": None, "course_aim": "Home course aim", "topics": ["Search"],
            "topic_groups": [{"title": "Search", "subtopics": ["DFS"]}], "programme_competencies": ["General computing competency"],
            "assessment_objectives": [{"activity_code": "P1", "objectives": ["Implement search algorithms"], "source_refs": ["home.html · assessment"]}],
            "learning_outcomes": [], "source_refs": ["home.html · topics", "home.html · assessment"]}
        host = {"name": "Host AI", "course_aim": "Host course aim", "topics": ["State-space search"],
            "learning_outcomes": [], "mobility_status": "Available with conditions", "mobility_conditions": "Discuss with the lecturer.",
            "source_refs": ["host.html · aim", "host.html · topics"]}
        model = semantic_model(overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
            overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate",
            overlap_evidence=[], evidence=[{"claim": "Search aim evidence", "source_refs": ["host.html · aim"]}])
        with patch("advisor._gemini_generate", return_value=model) as generate:
            _semantic_comparison(home, [host])
        prompt = generate.call_args.args[0]
        self.assertIn("Home course aim", prompt)
        self.assertIn("General computing competency", prompt)
        self.assertIn("Implement search algorithms", prompt)
        self.assertIn("State-space search", prompt)
        self.assertIn("Discuss with the lecturer", prompt)

    def test_four_candidate_regression_pipeline_has_distinct_evidence_based_statuses(self):
        models = [
            semantic_model(0, content_similarity=88, topic_coverage=78, outcomes_similarity=None,
                level_similarity=None, overlapping_host_ects_estimate=None, overlapping_host_ects_min=None,
                overlapping_host_ects_max=None, overlap_estimate_method="Cannot reliably estimate", confidence="High",
                overlap_topics=["Classification", "Bayesian classifiers", "Decision trees", "Clustering", "k-means"],
                missing_topics=["DFS, BFS, IDS, UCS, BestH and A*"], explanation="Direct machine-learning overlap; search algorithms are not documented.",
                evidence=[{"claim": "ML topics listed", "source_refs": self.hosts["Machine Learning"]["source_refs"][:1]},
                          {"claim": "UdL search and ML sections listed", "source_refs": self.home["source_refs"][:1]}]),
            semantic_model(1, content_similarity=35, topic_coverage=25, outcomes_similarity=None,
                overlapping_host_ects_estimate=None, overlapping_host_ects_min=None, overlapping_host_ects_max=None,
                overlap_estimate_method="Cannot reliably estimate", confidence="High", explanation="Foundational relationship to algorithmic reasoning; no direct AI or ML topics.",
                evidence=[{"claim": "Formal computability topics listed", "source_refs": self.hosts["Computability and Complexity"]["source_refs"][:1]},
                          {"claim": "UdL search topics listed", "source_refs": self.home["source_refs"][:1]}]),
            semantic_model(2, content_similarity=8, topic_coverage=5, outcomes_similarity=None,
                overlapping_host_ects_estimate=None, overlapping_host_ects_min=None, overlapping_host_ects_max=None,
                overlap_estimate_method="Cannot reliably estimate", confidence="High", explanation="Detailed network syllabus has negligible direct AI overlap.",
                evidence=[{"claim": "Network architecture and protocol topics listed", "source_refs": self.hosts["Computer Networks"]["source_refs"][:1]},
                          {"claim": "UdL AI topics listed", "source_refs": self.home["source_refs"][:1]}]),
            semantic_model(3, content_similarity=72, topic_coverage=None, outcomes_similarity=None,
                overlapping_host_ects_estimate=None, overlapping_host_ects_min=None, overlapping_host_ects_max=None,
                overlap_estimate_method="Cannot reliably estimate", confidence="Medium", explanation="Course aim explicitly describes AI search and intelligent agents; detailed English topic list is unavailable.",
                evidence=[{"claim": "AI search and intelligent-agent aim stated", "source_refs": self.hosts["Artificial Intelligence"]["source_refs"][:1]},
                          {"claim": "UdL AI topics listed", "source_refs": self.home["source_refs"][:1]}]),
        ]
        with patch("advisor._semantic_comparison", return_value=models):
            results, _ = analyze_courses(self.home, list(self.hosts.values()), Preferences(workload="No preference"), use_gemini=True)
        by_name = {item["name"]: item for item in results}
        self.assertEqual(len(by_name), 4)
        self.assertGreaterEqual(by_name["Machine Learning"]["academic_score"], 70)
        self.assertEqual(by_name["Machine Learning"]["academic_status"], "Assessed")
        self.assertEqual(by_name["Computability and Complexity"]["academic_status"], "Assessed")
        self.assertGreaterEqual(by_name["Computability and Complexity"]["academic_score"], 20)
        self.assertLess(by_name["Computer Networks"]["academic_score"], 20)
        self.assertEqual(by_name["Computer Networks"]["academic_status"], "Assessed")
        self.assertEqual(by_name["Artificial Intelligence"]["academic_components"]["topics"], None)
        self.assertIsNotNone(by_name["Artificial Intelligence"]["academic_score"])
        self.assertEqual(by_name["Artificial Intelligence"]["confidence"], "Medium")
        self.assertIsNone(by_name["Artificial Intelligence"]["overlapping_host_ects_estimate"])


@unittest.skipUnless(importlib.util.find_spec("streamlit") is not None, "Streamlit is required for AppTest workflow tests")
class StreamlitWorkflowTests(unittest.TestCase):
    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_completed_extraction_can_be_reused_or_explicitly_rebuilt(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.run()
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        next(widget for widget in app.text_area if widget.key == "home_manual_input").set_value(
            "Artificial Intelligence\nECTS: 6\nTopics: search algorithms, machine learning\nLearning outcomes: design and evaluate search algorithms"
        )
        app.run()
        next(widget for widget in app.text_area if widget.key == "candidate_1_manual_input").set_value(
            "Machine Learning\nECTS: 5\nTopics: supervised learning, clustering\nLearning outcomes: implement learning algorithms"
        )
        app.run()
        next(button for button in app.button if button.label == "Prepare course review with local extraction").click()
        app.run()
        self.assertIsNotNone(app.session_state["completed_extraction_key"])
        fresh_messages = " ".join(item.value for item in app.success)
        self.assertIn("new extraction completed successfully", fresh_messages.lower())
        app.run()
        cached_messages = " ".join(item.value for item in app.info)
        self.assertIn("saved extraction reused", cached_messages.lower())
        self.assertIn("no new extraction request was sent", cached_messages.lower())
        refresh = next(button for button in app.button if button.label == "Re-run local extraction")
        self.assertFalse(refresh.disabled)
        previous_key = app.session_state["completed_extraction_key"]
        refresh.click()
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["completed_extraction_key"], previous_key)
        self.assertIsNotNone(app.session_state["review_home"])
        fresh_messages = " ".join(item.value for item in app.success)
        self.assertIn("new extraction completed successfully", fresh_messages.lower())
        self.assertEqual(app.session_state["last_extraction_attempt"]["trigger"], "manual refresh")
        self.assertFalse(any("saved extraction reused" in item.value.lower() for item in app.info))
        # A later page run is a cache-only render and must say so explicitly.
        app.run()
        cached_messages = " ".join(item.value for item in app.info)
        self.assertIn("saved extraction reused", cached_messages.lower())
        self.assertTrue(any(button.label == "Re-run local extraction" for button in app.button))

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False)
    def test_forced_gemini_reextraction_runs_new_request_and_reports_fresh_result(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.run()
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        next(widget for widget in app.text_area if widget.key == "home_manual_input").set_value(
            "Artificial Intelligence\nECTS: 6\nTopics: search algorithms and machine learning"
        )
        app.run()
        next(widget for widget in app.text_area if widget.key == "candidate_1_manual_input").set_value(
            "Machine Learning\nECTS: 5\nTopics: supervised learning and clustering"
        )
        app.run()

        first_review = (home_course(), [candidate()], "Live Gemini document extraction · first-test-model")
        refreshed_review = (home_course(), [candidate()], "Live Gemini document extraction · refreshed-test-model")
        with patch("advisor.prepare_courses", side_effect=[first_review, refreshed_review]) as prepare_mock:
            next(button for button in app.button if button.label == "Extract fields with Gemini").click()
            app.run()
            self.assertEqual(prepare_mock.call_count, 1)
            self.assertIn("new extraction completed successfully", " ".join(item.value for item in app.success).lower())

            next(button for button in app.button if button.label == "Re-extract with Gemini").click()
            app.run()
            self.assertEqual(prepare_mock.call_count, 2, "Re-extract with Gemini must call prepare_courses again")
            self.assertEqual(app.session_state["review_mode"], refreshed_review[2])
            self.assertEqual(app.session_state["last_extraction_attempt"]["trigger"], "manual refresh")
            self.assertEqual(app.session_state["last_extraction_attempt"]["source"], refreshed_review[2])
            fresh_messages = " ".join(item.value for item in app.success).lower()
            self.assertIn("new extraction completed successfully", fresh_messages)
            info_messages = " ".join(item.value for item in app.info).lower()
            self.assertNotIn("saved extraction reused", info_messages)

            # On the next render no provider call occurs; this is the only point
            # at which the UI should describe the profiles as reused.
            app.run()
            self.assertEqual(prepare_mock.call_count, 2)
            cached_messages = " ".join(item.value for item in app.info).lower()
            self.assertIn("saved extraction reused", cached_messages)
            self.assertIn("no new extraction request was sent", cached_messages)

    def test_multilingual_language_evidence_renders_in_course_review(self):
        from streamlit.testing.v1 import AppTest
        reviewed = candidate(teaching_language=None, teaching_language_distribution={
            "languages": [{"code": "ANG", "name": "English", "percentage": 67.0},
                          {"code": "CAS", "name": "Spanish / Castilian", "percentage": 33.0}],
            "known_percentage": 100.0, "unknown_percentage": 0.0, "is_complete": True,
            "aggregation_method": "explicit_percentages", "evidence": ["guide.html · section: Teaching staff"],
        }, teaching_staff=[{"teacher": "Example Lecturer", "credits_taught": "6", "language": "ANG: 67%",
                            "original_language": "ANG: 67%", "language_codes": ["ANG"],
                            "source_evidence": "guide.html · section: Teaching staff"}])
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        app.session_state["step"] = 2
        app.session_state["review_home"] = home_course()
        app.session_state["review_candidates"] = [reviewed]
        app.session_state["review_mode"] = "Deterministic test data"
        app.session_state["review_warnings"] = []
        app.run()
        self.assertEqual(len(app.exception), 0)
        captions = " ".join(item.value for item in app.caption)
        self.assertIn("Language codes ANG, CAS and CAT", captions)
        self.assertIn("English 67%", captions)

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_results_page_renders_dict_and_string_sources_and_json_download(self):
        from streamlit.testing.v1 import AppTest
        specific = candidate("Specific rule", attendance_mandatory="Yes", attendance_source_refs=["fixture.htm · section: Attendance"])
        general = candidate("General rule", attendance_mandatory="Not specified", attendance_max_absences=None, attendance_frequency=None, attendance_source_refs=[])
        results, mode = analyze_courses(home_course(), [specific, general], Preferences(), use_gemini=False)
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15).run()
        app.session_state["step"] = 3
        app.session_state["review_home"] = home_course()
        app.session_state["prefs"] = Preferences().__dict__
        app.session_state["results"] = results
        app.session_state["result_mode"] = mode
        app.run()
        self.assertEqual(len(app.exception), 0)
        rendered_text = " ".join(item.value for item in app.markdown) + " " + " ".join(item.value for item in app.subheader)
        self.assertIn("Practical course profile", rendered_text)
        self.assertIn("Attendance", " ".join(item.label for item in app.metric))
        downloads = app.get("download_button")
        self.assertTrue(any(button.label == "Download comparison (JSON)" for button in downloads))

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_results_render_with_incompatible_and_missing_workload_scopes(self):
        from streamlit.testing.v1 import AppTest
        home = {**home_course(), "expected_student_hours": 168, "workload_hours_scope": "timetabled contact and autonomous activity hours"}
        candidates = [
            candidate("Host total", expected_student_hours=224, workload_hours_scope="total student workload", ects=8),
            candidate("Host missing scope", expected_student_hours=100, workload_hours_scope=None, ects=None),
            candidate("Host same scope", expected_student_hours=150, workload_hours_scope="timetabled contact and autonomous activity hours", ects=6),
        ]
        results, mode = analyze_courses(home, candidates, Preferences(), use_gemini=False)
        incompatible = next(result for result in results if result["name"] == "Host total")
        self.assertFalse(incompatible["workload_comparison"]["scope_match"])
        self.assertIsNone(incompatible["workload_comparison"]["hours_difference"])
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.session_state["step"] = 3
        app.session_state["review_home"] = home
        app.session_state["prefs"] = Preferences().__dict__
        app.session_state["results"] = results
        app.session_state["result_mode"] = mode
        app.run()
        self.assertEqual(len(app.exception), 0)
        rendered = " ".join(item.value for item in app.info)
        self.assertIn("cannot be directly compared", rendered)

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_manual_assessment_editor_correction_drives_later_scoring(self):
        from streamlit.testing.v1 import AppTest
        reviewed_home = {**home_course(), "assessment_components": [{"label": "Final examination", "description": "Final examination",
            "weight_percent": 100, "source_refs": ["home.pdf · Assessment"]}]}
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.session_state["step"] = 2
        app.session_state["review_home"] = reviewed_home
        app.session_state["review_candidates"] = [candidate()]
        app.session_state["review_mode"] = "Deterministic test data"
        app.session_state["review_warnings"] = []
        app.run()
        self.assertEqual(len(app.exception), 0)
        app.session_state["review_home_assessment_components"] = {
            "edited_rows": {0: {"description": "Group project", "assessment_type": "Project", "weight_percent": 100.0}},
            "added_rows": [], "deleted_rows": [],
        }
        app.run()
        self.assertEqual(len(app.exception), 0)
        corrected = app.session_state["review_home"]
        profile = _assessment_profile(corrected)
        self.assertEqual(profile["dominant_format"], "Project")
        self.assertEqual(profile["components"][0]["source_refs"], ["home.pdf · Assessment", "Student-reviewed assessment details"])

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_ex4_conditional_status_survives_manual_review_results_and_json_export(self):
        from streamlit.testing.v1 import AppTest
        guide = UdlGuideRegressionTests().load_course("direccio_estrategica.htm")
        original_ex4 = next(row for row in guide["assessment_activities"] if row["activity_code"] == "EX4")
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.session_state["step"] = 2
        app.session_state["review_home"] = guide
        app.session_state["review_candidates"] = [candidate()]
        app.session_state["review_mode"] = "Deterministic test data"
        app.session_state["review_warnings"] = []
        app.run()
        self.assertEqual(len(app.exception), 0)
        reviewed_status = original_ex4["status"] + " (student checked)"
        app.session_state["review_home_assessment_components"] = {
            "edited_rows": {3: {"status": reviewed_status}}, "added_rows": [], "deleted_rows": [],
        }
        app.run()
        self.assertEqual(len(app.exception), 0)
        reviewed = app.session_state["review_home"]
        reviewed_ex4 = next(row for row in reviewed["assessment_components"] if row["activity_code"] == "EX4")
        self.assertEqual(reviewed_ex4["status"], reviewed_status)
        self.assertEqual(reviewed_ex4["date"], original_ex4["date"])
        self.assertTrue(reviewed_ex4["reviewed_by_student"])
        self.assertIn("direccio_estrategica.htm · section: Sistema d'avaluació", reviewed_ex4["source_refs"])
        self.assertIn("Student-reviewed assessment details", reviewed_ex4["source_refs"])
        # The source record remains intact alongside the edited review value.
        untouched_source_ex4 = next(row for row in reviewed["assessment_activities"] if row["activity_code"] == "EX4")
        self.assertEqual(untouched_source_ex4["status"], original_ex4["status"])

        results, mode = analyze_courses(home_course(), [reviewed], Preferences(), use_gemini=False)
        export = json.loads(build_comparison_json(home_course(), Preferences().__dict__, mode, results))
        saved = export["results"][0]
        saved_ex4 = next(row for row in saved["practical_profile"]["assessment"]["components"] if row["activity_code"] == "EX4")
        self.assertEqual(saved_ex4["status"], reviewed_status)
        self.assertEqual(saved_ex4["date"], original_ex4["date"])
        self.assertTrue(saved_ex4["reviewed_by_student"])
        self.assertIn("direccio_estrategica.htm · section: Sistema d'avaluació", saved_ex4["source_refs"])

        app.session_state["step"] = 3
        app.session_state["review_home"] = home_course()
        app.session_state["prefs"] = Preferences().__dict__
        app.session_state["results"] = results
        app.session_state["result_mode"] = mode
        app.run()
        self.assertEqual(len(app.exception), 0)
        visible = " ".join(item.value for item in app.markdown) + " " + " ".join(item.value for item in app.caption)
        self.assertIn("EX4", visible)
        self.assertIn("student checked", visible)
        self.assertIn("Student-reviewed assessment details", visible)
        self.assertIn("Data i horari", visible)
        self.assertIn("direccio_estrategica.htm · section: Sistema d'avaluació", visible)

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_reviewed_attendance_and_assessment_survive_adding_candidate(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=20)
        app.session_state["step"] = 2
        app.session_state["home_input"] = {"name": "", "ects_override": 0.0, "manual": "Marketing Strategy\nECTS: 6\nTopics: marketing strategy", "upload": None, "upload_rev": 0}
        app.session_state["candidate_inputs"] = {1: {"name": "", "ects_override": 0.0, "manual": "International Marketing\nECTS: 6\nTopics: marketing strategy", "upload": None, "upload_rev": 0}}
        reviewed_home = {**home_course(), "attendance_mandatory": "Yes", "minimum_presence_percent": 65,
                         "mandatory_practical_sessions": 3, "attendance_max_absences": 1}
        reviewed_host = {**candidate(), "attendance_mandatory": "Yes", "minimum_presence_percent": 80,
                         "mandatory_practical_sessions": 4, "attendance_max_absences": 1,
                         "assessment_components": [{"label": "Group project", "description": "Group project", "weight_percent": 100,
                                                     "source_refs": ["host.html · Assessment"]}]}
        app.session_state["review_home"] = reviewed_home
        app.session_state["review_candidates"] = [reviewed_host]
        app.session_state["review_mode"] = "Deterministic test data"
        app.session_state["review_warnings"] = []
        app.run()
        self.assertEqual(len(app.exception), 0)
        next(button for button in app.button if button.label == "＋ Add another candidate").click()
        app.run()
        self.assertIsNotNone(app.session_state["preserved_manual_review"])
        next(widget for widget in app.text_area if widget.key == "candidate_2_manual_input").set_value("Finance\nECTS: 6\nTopics: accounting")
        app.run()
        next(button for button in app.button if button.label == "Prepare course review with local extraction").click()
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state["review_home"]["minimum_presence_percent"], 65)
        self.assertEqual(app.session_state["review_home"]["mandatory_practical_sessions"], 3)
        self.assertEqual(app.session_state["review_candidates"][0]["minimum_presence_percent"], 80)
        self.assertEqual(app.session_state["review_candidates"][0]["mandatory_practical_sessions"], 4)
        self.assertEqual(_assessment_profile(app.session_state["review_candidates"][0])["dominant_format"], "Project")

    @patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False)
    def test_three_step_navigation_dynamic_candidates_and_demo_results(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        app.run()
        self.assertEqual(app.session_state["step"], 1)
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        self.assertEqual(app.session_state["step"], 2)
        app.session_state["prefs"]["workload"] = "Prefer low workload"
        next(button for button in app.button if button.label == "＋ Add another candidate").click()
        app.run()
        self.assertEqual(len(app.session_state["candidate_ids"]), 2)
        next(button for button in app.button if button.label == "← Back to Preferences").click()
        app.run()
        self.assertEqual(app.session_state["step"], 1)
        self.assertEqual(app.session_state["prefs"]["workload"], "Prefer low workload")
        self.assertEqual(len(app.session_state["candidate_ids"]), 2)
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        self.assertEqual(app.session_state["step"], 2)
        self.assertEqual(len(app.session_state["candidate_ids"]), 2)
        next(button for button in app.button if button.key == "remove_candidate_2").click()
        app.run()
        self.assertEqual(len(app.session_state["candidate_ids"]), 1)
        next(widget for widget in app.text_area if widget.key == "home_manual_input").set_value("Strategic management\nECTS: 6\nTopics: marketing strategy analytics\nLearning outcomes: evaluate marketing strategy")
        app.run()
        next(widget for widget in app.text_area if widget.key == "candidate_1_manual_input").set_value("International marketing\nECTS: 6\nTopics: marketing strategy analytics\nLearning outcomes: evaluate marketing strategy\nAssessment: final examination")
        app.run()
        extract_buttons = [button for button in app.button if button.label in {"Prepare course review with local extraction", "Extract fields with Gemini"}]
        self.assertTrue(extract_buttons, f"step={app.session_state['step']}; visible buttons={[button.label for button in app.button]}; errors={[item.value for item in app.exception]}")
        extract_buttons[0].click()
        app.run()
        self.assertIsNotNone(app.session_state["review_home"])
        self.assertEqual(len(app.session_state["review_candidates"]), 1)
        next(button for button in app.button if button.label == "Run deterministic demo comparison").click()
        app.run()
        self.assertEqual(app.session_state["step"], 3)
        self.assertIn("Deterministic demo mode", app.session_state["result_mode"])
        self.assertEqual(len(app.session_state["results"]), 1)

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False)
    def test_failed_gemini_extraction_keeps_fallback_visible_and_local_review_works(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        app.run()
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        next(widget for widget in app.text_area if widget.key == "home_manual_input").set_value("Strategic management\nECTS: 95\nWorkload: 224 hours\nTopics: market strategy")
        app.run()
        next(widget for widget in app.text_area if widget.key == "candidate_1_manual_input").set_value("International marketing\nECTS: 6\nTopics: market strategy")
        app.run()
        with patch("advisor.prepare_courses", side_effect=GeminiAnalysisError("invalid_request", "phase=api_request; http_status=400")):
            next(button for button in app.button if button.label == "Extract fields with Gemini").click()
            app.run()
            self.assertEqual(app.session_state["gemini_error"], "invalid_request")
            self.assertTrue(any(button.label == "Continue with deterministic local extraction" for button in app.button))
            next(button for button in app.button if button.label == "Continue with deterministic local extraction").click()
            app.run()
        self.assertIsNone(app.session_state["gemini_error"])
        self.assertEqual(app.session_state["review_home"]["ects"], None)
        self.assertEqual(app.session_state["review_home"]["source_ects_raw"], "95")
        self.assertTrue(any("outside the allowed 0–60 range" in item.value for item in app.warning))
        ects_widget = next(widget for widget in app.number_input if widget.key == "review_home_ects")
        self.assertEqual(ects_widget.value, 0.0)
        ects_widget.set_value(6.0)
        app.run()
        self.assertEqual(app.session_state["review_home"]["ects"], 6.0)
        self.assertNotIn("ects_warning", app.session_state["review_home"])

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False)
    def test_failed_forced_gemini_reextraction_does_not_leave_previous_review_active(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        app.run()
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        next(widget for widget in app.text_area if widget.key == "home_manual_input").set_value(
            "Artificial Intelligence\nECTS: 6\nTopics: search algorithms and machine learning"
        )
        app.run()
        next(widget for widget in app.text_area if widget.key == "candidate_1_manual_input").set_value(
            "Machine Learning\nECTS: 5\nTopics: supervised learning and clustering"
        )
        app.run()

        successful_review = (home_course(), [candidate()], "Live Gemini document extraction · test-model")
        with patch("advisor.prepare_courses", return_value=successful_review):
            next(button for button in app.button if button.label == "Extract fields with Gemini").click()
            app.run()
        self.assertIsNotNone(app.session_state["review_home"])
        self.assertIsNotNone(app.session_state["completed_extraction_key"])

        with patch("advisor.prepare_courses", side_effect=GeminiAnalysisError("invalid_response", "phase=prepare_courses; response incomplete")):
            next(button for button in app.button if button.label == "Re-extract with Gemini").click()
            app.run()

        self.assertEqual(app.session_state["gemini_error"], "invalid_response")
        # Canonical review keys must remain initialized after invalidation;
        # the page reads them later in the same Streamlit rerun.
        self.assertIsNone(app.session_state["review_home"])
        self.assertIsNone(app.session_state["review_candidates"])
        self.assertEqual(app.session_state["review_candidate_ids"], [])
        self.assertEqual(app.session_state["review_mode"], "")
        self.assertEqual(app.session_state["review_warnings"], [])
        self.assertIsNone(app.session_state["completed_extraction_key"])
        self.assertIsNotNone(app.session_state["preserved_manual_review"])
        self.assertTrue(any("Continue with deterministic local extraction" in button.label for button in app.button))
        self.assertFalse(any(button.label == "Run live Gemini comparison" for button in app.button))
        info_text = " ".join(item.value for item in app.info)
        self.assertNotIn("saved review is being reused", info_text.lower())

    @patch.dict(os.environ, {"GEMINI_API_KEY": "unit-test-key"}, clear=False)
    def test_successful_gemini_retry_clears_previous_error(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        app.run()
        next(button for button in app.button if button.label == "Continue to Course Selection →").click()
        app.run()
        next(widget for widget in app.text_area if widget.key == "home_manual_input").set_value("Strategic management\nECTS: 6\nTopics: market strategy")
        app.run()
        next(widget for widget in app.text_area if widget.key == "candidate_1_manual_input").set_value("International marketing\nECTS: 6\nTopics: market strategy")
        app.run()
        outcomes = [GeminiAnalysisError("invalid_request"), (home_course(), [candidate()], "Live Gemini document extraction · test-model")]
        with patch("advisor.prepare_courses", side_effect=outcomes):
            next(button for button in app.button if button.label == "Extract fields with Gemini").click()
            app.run()
            self.assertEqual(app.session_state["gemini_error"], "invalid_request")
            next(button for button in app.button if button.label == "Extract fields with Gemini").click()
            app.run()
        self.assertIsNone(app.session_state["gemini_error"])
        self.assertEqual(app.session_state["review_mode"], "Live Gemini document extraction · test-model")
        self.assertEqual(len(app.session_state["gemini_failure_history"]), 1)
        self.assertEqual(app.session_state["gemini_failure_history"][0]["phase"], "prepare_courses")
        self.assertEqual(app.session_state["gemini_failure_history"][0]["category"], "invalid_request")


if __name__ == "__main__":
    unittest.main()
