"""Course document extraction, Gemini analysis, and deterministic utility scoring."""
from __future__ import annotations

import json
import hashlib
from copy import deepcopy
import logging
import math
import os
import re
import sys
import time
import unicodedata
from email.utils import parsedate_to_datetime
from typing import Any, Literal, Union, get_args, get_origin
import types

import pymupdf as fitz
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field, ValidationError, conint, confloat, create_model

from models import Preferences

logger = logging.getLogger(__name__)


def _log_payload_diagnostics(phase: str, serialized: str, candidate_count: int) -> tuple[int, float]:
    size_kb = len(serialized.encode("utf-8")) / 1024
    logger.info("Gemini payload phase=%s model=%s chars=%d size_kb=%.1f candidates=%d timeout_seconds=%d",
                phase, _gemini_model(), len(serialized), size_kb, candidate_count, _gemini_timeout_seconds())
    return len(serialized), round(size_kb, 1)

# Retained legacy weights for transparent reporting of the previous composite.
# Academic similarity now uses only the source-supported academic dimensions;
# host-credit overlap and total ECTS volume are reported independently.
ACADEMIC_WEIGHTS = {
    "ects_content_overlap": .45,
    "content": .20,
    "topics": .15,
    "outcomes": .10,
    "level": .05,
    "ects_volume": .05,
}
ACADEMIC_SIMILARITY_WEIGHTS = {
    key: ACADEMIC_WEIGHTS[key] for key in ("content", "topics", "outcomes", "level")
}
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
STOP = set("the and for with from that this course study students will are can have into their about than also through using of to in on by an a or is as be how de del la el los las les une des para con por sobre en le learning all".split())
WORDS = re.compile(r"[\wáéíóúüñç]+", re.IGNORECASE)
PRACTICAL_TONE_INSTRUCTIONS = (
    "COMMUNICATION STYLE (applies only to explanation and reason text): write like a pragmatic, experienced Erasmus student: "
    "calm, direct, slightly informal, concise, and honest about workload and administrative hassle. No greetings, congratulations, "
    "marketing, moralising, or repeated facts. Do not judge a preference for a manageable exchange. State mandatory rules plainly. "
    "Never suggest falsifying absences, encourage missed classes, invent justifications, or guarantee recognition. "
    "Do not change facts, scores or evidence. Never imply undocumented flexibility."
)

ATTENDANCE_GUIDANCE = {
    "max_absences": 2,
    "text": "Course-specific attendance requirements are not stated. MENDELU's general exchange-student guidance traditionally allows a maximum of two absences per course. Please confirm the exact policy with the lecturer.",
    "sources": [
        {"label": "MENDELU exchange-student academic schedule", "url": "https://international.mendelu.cz/en/schedule/", "scope": "University-level exchange guidance"},
        {"label": "MENDELU exchange-student visa guidance", "url": "https://international.mendelu.cz/en/exchange-student/visa/", "scope": "University-level exchange guidance"},
    ],
    "justification": "MENDELU's general Study and Examination Regulations require students to excuse illness or other obstacles and provide evidence within seven days. PEF faculty guidance says illness-related absences require a doctor's note and gives university representation as an example of another ground. Accepted grounds and procedures can vary by faculty and course. Informing a lecturer alone does not establish that an absence is formally excused; ask the lecturer how to compensate for a longer absence.",
    "justification_sources": [
        {"label": "MENDELU Study and Examination Regulations summary", "url": "https://mendelu.cz/en/changes-of-study-requirements/", "scope": "University-level regulation"},
        {"label": "Faculty of Business and Economics (PEF) student guidance", "url": "https://pef.mendelu.cz/student/potrebuji-vyresit/", "scope": "Faculty-specific guidance"},
    ],
}


class GeminiAnalysisError(RuntimeError):
    """Safe user-facing provider failure without leaking request/key details."""

    MESSAGES = {
        "missing_key": "Gemini is not configured. Add GEMINI_API_KEY to your local .env file, or choose deterministic demo mode.",
        "auth": "Gemini rejected the API key or the key does not have permission for this model. Check GEMINI_API_KEY and GEMINI_MODEL.",
        "quota": "Gemini's available quota or rate limit was reached. Try again later, or choose deterministic demo mode.",
        "model": "The configured Gemini model is unavailable for this API key. Check GEMINI_MODEL in your .env file.",
        "invalid_request": "Gemini rejected the request or structured-output schema. Check the schema and configured model compatibility.",
        "schema_too_complex": "Gemini rejected the structured-output schema because its constraints are too complex for this model. The application validates returned JSON locally; simplify the response schema or use a compatible model.",
        "network": "Gemini could not be reached. Check the network connection and try again, or choose deterministic demo mode.",
        "timeout": "Gemini did not respond within the configured request timeout. The provider may be overloaded or the request may still be processing. A manual retry sends a new request and may consume additional quota.",
        "invalid_response": "Gemini returned an incomplete or invalid structured response. Try again, or choose deterministic demo mode.",
        "provider": "Gemini analysis could not be completed. Try again, or choose deterministic demo mode.",
        "temporary": "Gemini is temporarily unavailable. Please try again shortly.",
    }

    def __init__(self, category: str, diagnostic: str | None = None):
        self.category = category if category in self.MESSAGES else "provider"
        self.diagnostic = diagnostic
        message = self.MESSAGES[self.category]
        if diagnostic:
            message += f"\nDetails: {diagnostic}"
        super().__init__(message)


def _classify_provider_error(status: Any, description: str, exc: BaseException | None = None) -> str:
    status = getattr(status, "value", status)
    text = (description or "").lower()
    status_text = str(status).upper()
    if status in (429, "429") or "quota" in text or "rate limit" in text or "resource_exhausted" in text or "too many requests" in text:
        return "quota"
    if status in (401, 403, "401", "403") or "unauthenticated" in text or "unauthorized" in text or "api key" in text or "permission denied" in text or "forbidden" in text:
        return "auth"
    if status in (500, 502, 503, 504, "500", "502", "503", "504") or any(term in text for term in ("service_unavailable", "temporarily unavailable", "internal server error", "bad gateway", "gateway timeout")):
        return "temporary"
    if status in (404, "404") or "not_found" in status_text or ("model" in text and ("not found" in text or "not available" in text or "unsupported" in text)):
        return "model"
    if any(term in text for term in ("too many states", "constraint that has too many states", "schema complexity", "schema is too complex")):
        return "schema_too_complex"
    if status in (400, "400") or "invalid_argument" in status_text or any(term in text for term in ("invalid argument", "bad request", "invalid schema", "response schema", "json schema", "schema is not supported")):
        return "invalid_request"
    exc_name = type(exc).__name__.lower() if exc else ""
    if any(term in exc_name for term in ("apitimeout", "readtimeout", "deadlineexceeded")) or "request timed out" in text or "client-side timeout" in text or isinstance(exc, TimeoutError):
        return "timeout"
    if "timeout" in text or "connection" in text or "network" in text or "connecterror" in exc_name or isinstance(exc, ConnectionError):
        return "network"
    return "provider"


def _gemini_timeout_seconds() -> int:
    raw = os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS", "150").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 150
    return value if 15 <= value <= 600 else 150


def _safe_diagnostic_text(value: Any, key: str) -> str:
    text = str(value or "").replace(key, "[redacted]") if key else str(value or "")
    text = re.sub(r"(?i)(api[_ -]?key|authorization)(\s*[:=]\s*)([^\s,;]+)", r"\1\2[redacted]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:600]


def _log_gemini_failure(category: str, phase: str, exc: BaseException, key: str, status_code: Any = None, provider_code: Any = None, provider_status: Any = None, message: Any = None, request_info: dict[str, Any] | None = None) -> str:
    status_code = status_code or getattr(exc, "status_code", None)
    raw_code = getattr(exc, "code", None)
    if status_code is None and isinstance(raw_code, (int, str)) and str(raw_code).isdigit():
        status_code = raw_code
    provider_code = provider_code or (raw_code if raw_code is not None and raw_code != status_code else None)
    provider_status = provider_status or getattr(exc, "status", None)
    detail = _safe_diagnostic_text(message or getattr(exc, "message", None) or exc, key)
    request_info = request_info or {}
    diagnostic = f"model={_gemini_model()}; phase={phase}; exception={type(exc).__name__}; http_status={status_code or 'unknown'}; provider_code={_safe_diagnostic_text(provider_code, key) or 'unknown'}; provider_status={_safe_diagnostic_text(provider_status, key) or 'unknown'}; timeout_seconds={request_info.get('timeout_seconds', _gemini_timeout_seconds())}; attempt={request_info.get('attempt', 1)}; request_duration_seconds={request_info.get('duration_seconds', 'unknown')}; payload_chars={request_info.get('payload_chars', 'unknown')}; payload_kb={request_info.get('payload_kb', 'unknown')}; candidate_count={request_info.get('candidate_count', 'unknown')}; candidate_index={request_info.get('candidate_index', 'unknown')}; response_mode={request_info.get('response_mode', 'unknown')}; schema_chars={request_info.get('schema_chars', 'unknown')}; schema_properties={request_info.get('schema_properties', 'unknown')}; schema_max_depth={request_info.get('schema_max_depth', 'unknown')}; message={detail or 'no provider message'}"
    logger.error("Gemini failure category=%s %s", category, diagnostic)
    return diagnostic


class GeminiCourseFields(BaseModel):
    name: str | None = None
    university: str | None = None
    faculty: str | None = None
    degree_program: str | None = None
    ects: confloat(ge=0, le=60) | None = None
    description: str | None = None
    course_aim: str | None = None
    course_aim_source_refs: list[str] = Field(default_factory=list)
    learning_outcomes: list[str] = Field(default_factory=list)
    learning_outcomes_source_refs: list[str] = Field(default_factory=list)
    programme_competencies: list[str] = Field(default_factory=list)
    assessment_objectives: list[dict[str, Any]] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    topic_groups: list[dict[str, Any]] = Field(default_factory=list)
    academic_level: str | None = None
    qualification_level_evidence: list[dict[str, Any]] = Field(default_factory=list)
    prerequisites: str | None = None
    teaching_language: str | None = None
    teaching_language_evidence: list[str] = Field(default_factory=list)
    semester: str | None = None
    assessment_methods: list[str] = Field(default_factory=list)
    assessment_components: list[dict[str, Any]] = Field(default_factory=list)
    minimum_pass_requirements: list[dict[str, Any]] = Field(default_factory=list)
    examination_requirements: str | None = None
    practical_assignments: list[str] = Field(default_factory=list)
    group_projects: str | None = None
    attendance_mandatory: Literal["Yes", "No", "Not specified"] = "Not specified"
    attendance_max_absences: conint(ge=0, le=100) | None = None
    minimum_presence_percent: confloat(ge=0, le=100) | None = None
    mandatory_seminar_sessions: conint(ge=0, le=1000) | None = None
    mandatory_practical_sessions: conint(ge=0, le=1000) | None = None
    late_arrival_counts_as_absence: bool | None = None
    attendance_frequency: str | None = None
    seminar_attendance: str | None = None
    practical_attendance: str | None = None
    absence_justification_requirements: str | None = None
    medical_certificate_required: Literal["Yes", "No", "Not specified"] = "Not specified"
    absence_justification_deadline_days: conint(ge=0, le=365) | None = None
    workload_description: str | None = None
    expected_student_hours: confloat(ge=0, le=10000) | None = None
    workload_hours_scope: str | None = None
    mobility_conditions: str | None = None
    source_refs: list[str] = Field(default_factory=list)
    field_evidence: dict[str, list[str]] = Field(default_factory=dict)
    mobility_status: Literal["Available", "Available with conditions", "Not recommended", "Cannot be taken during mobility", "Unknown"] = "Unknown"


class CourseFields(GeminiCourseFields):
    degree_programme_selected: str | None = None
    course_code: str | None = None
    academic_year: str | None = None
    source_ects_raw: str | None = None
    ects_warning: str | None = None
    department: str | None = None
    coordinator: str | None = None
    degree_programmes: list[dict[str, Any]] = Field(default_factory=list)
    activity_distribution: list[dict[str, Any]] = Field(default_factory=list)
    teaching_staff: list[dict[str, Any]] = Field(default_factory=list)
    timetable_activities: list[dict[str, Any]] = Field(default_factory=list)
    course_sections: list[dict[str, Any]] = Field(default_factory=list)
    assessment_activities: list[dict[str, Any]] = Field(default_factory=list)


class EvidencePoint(BaseModel):
    claim: str
    source_refs: list[str] = Field(default_factory=list)


class CandidateAnalysis(BaseModel):
    candidate_index: conint(ge=0)
    content_similarity: confloat(ge=0, le=100) | None = None
    outcomes_similarity: confloat(ge=0, le=100) | None = None
    topic_coverage: confloat(ge=0, le=100) | None = None
    level_similarity: confloat(ge=0, le=100) | None = None
    ects_compatibility: confloat(ge=0, le=100) | None = None
    academic_relevance: Literal["Strong relationship", "Meaningful relationship", "Limited relationship", "No meaningful relationship", "Insufficient evidence"] = "Insufficient evidence"
    overlapping_host_ects_estimate: confloat(ge=0, le=60) | None = None
    overlapping_host_ects_min: confloat(ge=0, le=60) | None = None
    overlapping_host_ects_max: confloat(ge=0, le=60) | None = None
    overlap_estimate_method: Literal["Exact source allocation", "Calculated from documented hours", "Model-based estimate", "Cannot reliably estimate"] = "Cannot reliably estimate"
    overlap_evidence: list[EvidencePoint] = Field(default_factory=list)
    home_content_coverage_pct: confloat(ge=0, le=100) | None = None
    host_course_relevance_pct: confloat(ge=0, le=100) | None = None
    overlap_methodology: str | None = None
    overlap_topics: list[str] = Field(default_factory=list)
    partial_overlap_topics: list[str] = Field(default_factory=list)
    missing_topics: list[str] = Field(default_factory=list)
    unrelated_areas: list[str] = Field(default_factory=list)
    outcome_differences: list[str] = Field(default_factory=list)
    # Gemini occasionally omits narrative prose while returning its structured
    # comparison. The application creates an explicitly labelled deterministic
    # summary from the validated fields in that case.
    explanation: str | None = None
    difficulty: Literal["Low", "Medium", "High", "Unknown"] = "Unknown"
    difficulty_reasons: list[str] = Field(default_factory=list)
    workload: Literal["Low", "Medium", "High", "Unknown"] = "Unknown"
    workload_reasons: list[str] = Field(default_factory=list)
    challenges: list[str] = Field(default_factory=list)
    evidence: list[EvidencePoint] = Field(default_factory=list)
    component_evidence: dict[str, list[EvidencePoint]] = Field(default_factory=dict)
    confidence: Literal["High", "Medium", "Low"] = "Low"


class ComparisonEnvelope(BaseModel):
    candidates: list[CandidateAnalysis]


class SemanticCandidateJudgement(BaseModel):
    """Small model-facing contract; one host judgement per request, no provenance objects."""
    content_similarity: float | None = None
    outcomes_similarity: float | None = None
    topic_coverage: float | None = None
    level_similarity: float | None = None
    ects_compatibility: float | None = None
    home_content_coverage_pct: float | None = None
    host_course_relevance_pct: float | None = None
    overlap_topics: list[str] = Field(default_factory=list)
    partial_overlap_topics: list[str] = Field(default_factory=list)
    missing_topics: list[str] = Field(default_factory=list)
    unrelated_areas: list[str] = Field(default_factory=list)
    outcome_differences: list[str] = Field(default_factory=list)
    explanation: str | None = None
    difficulty: Literal["Low", "Medium", "High", "Unknown"] = "Unknown"
    difficulty_reasons: list[str] = Field(default_factory=list)
    workload: Literal["Low", "Medium", "High", "Unknown"] = "Unknown"
    workload_reasons: list[str] = Field(default_factory=list)
    challenges: list[str] = Field(default_factory=list)
    confidence: Literal["High", "Medium", "Low"] = "Low"


class GeminiSmokeResponse(BaseModel):
    status: Literal["ok"]


def gemini_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def _gemini_audit_enabled() -> bool:
    return os.getenv("ERASMUS_DEBUG_GEMINI_AUDIT", "").strip().casefold() in {"1", "true", "yes", "on"}


def _gemini_provider_schema(response_model: type[BaseModel]) -> dict[str, Any]:
    """Build a compact JSON Schema for Gemini, while keeping Pydantic authoritative locally.

    Pydantic's complete schema is useful for client-side validation but can be too
    branch-heavy for Gemini's constrained-decoding state machine. This projection
    removes provider-costly validation keywords (enums, numeric/array bounds,
    defaults and titles), retains compact local definitions/references, and
    represents optional scalar fields as nullable required keys. The original Pydantic model is still
    used unchanged to validate every response after generation.
    """
    raw_schema = response_model.model_json_schema()
    definitions = raw_schema.get("$defs", {})

    def simplify(node: Any, active_refs: frozenset[str] = frozenset()) -> Any:
        if isinstance(node, list):
            return [simplify(item, active_refs) for item in node]
        if not isinstance(node, dict):
            return node

        reference = node.get("$ref")
        if reference:
            prefix = "#/$defs/"
            if not reference.startswith(prefix):
                raise ValueError(f"Unsupported external JSON Schema reference: {reference}")
            ref_name = reference[len(prefix):].replace("~1", "/").replace("~0", "~")
            if not isinstance(definitions.get(ref_name), dict):
                raise ValueError(f"Unknown response schema reference: {reference}")
            # Keep compact local references rather than duplicating the same
            # large course model in both `home` and every candidates[] item.
            return {"$ref": reference}

        if "anyOf" in node:
            branches = node.get("anyOf") or []
            simplified_branches = [simplify(branch, active_refs) for branch in branches]
            if simplified_branches and all(
                isinstance(branch, dict) and set(branch) == {"type"}
                and isinstance(branch["type"], str)
                for branch in simplified_branches
            ):
                # JSON Schema type arrays express nullable constrained scalars
                # without an anyOf branch. Bounds/enums are enforced locally by
                # Pydantic after generation, not by Gemini's state machine.
                return {"type": list(dict.fromkeys(branch["type"] for branch in simplified_branches))}
            # Keep uncommon structured union types, but recursively simplify them.
            return {"anyOf": simplified_branches}

        schema_type = node.get("type")
        if schema_type == "object" or "properties" in node:
            properties = node.get("properties") or {}
            simplified_properties = {key: simplify(value, active_refs) for key, value in properties.items()}
            result: dict[str, Any] = {"type": "object", "properties": simplified_properties}
            if simplified_properties:
                # Gemini's guidance recommends required properties with nullable
                # values to reduce optional-property branching. Pydantic applies
                # defaults and validates the actual values after parsing.
                result["required"] = list(simplified_properties.keys())
            additional = node.get("additionalProperties")
            if additional is not None:
                result["additionalProperties"] = simplify(additional, active_refs) if isinstance(additional, dict) else additional
            return result

        if schema_type == "array":
            result = {"type": "array"}
            if "items" in node:
                result["items"] = simplify(node["items"], active_refs)
            # Deliberately omit minItems/maxItems: Gemini compiles each bounded
            # array position into additional decoding states. Validate in Python.
            return result

        if isinstance(schema_type, list):
            # Keep nullable scalar/array unions in the compact type-array form.
            result = {"type": list(dict.fromkeys(schema_type))}
            if "items" in node:
                result["items"] = simplify(node["items"], active_refs)
            return result

        if schema_type in {"string", "number", "integer", "boolean", "null"}:
            # Enums, consts, bounds, defaults and descriptive titles remain
            # enforced (where applicable) by the existing Pydantic model.
            return {"type": schema_type}

        # Preserve simple keywords on otherwise uncommon JSON Schema nodes but
        # strip metadata that does not constrain the output shape.
        return {key: simplify(value, active_refs) for key, value in node.items()
                if key not in {"$defs", "$ref", "title", "default", "description", "enum", "const",
                               "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                               "minItems", "maxItems", "minLength", "maxLength", "pattern", "format"}}

    schema = simplify({key: value for key, value in raw_schema.items() if key != "$defs"})
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("Gemini response schema must have an object root")
    if definitions:
        schema["$defs"] = {name: simplify(definition) for name, definition in definitions.items()}
    return schema


def _redact_gemini_audit_text(value: str) -> str:
    """Mask credential-like strings before optional request/response inspection."""
    value = re.sub(r"(?i)(api[_ -]?key\s*[:=]\s*)[^\s,;]+", r"\1[REDACTED]", value)
    value = re.sub(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+", r"\1[REDACTED]", value)
    value = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_API_KEY]", value)
    return value


def _normalise_gemini_json_shape(value: Any, annotation: Any, path: str = "response", changes: list[dict[str, str]] | None = None) -> Any:
    """Repair common JSON shape drift without weakening semantic validation.

    Gemini sometimes serializes a one-item list as a scalar string/object, or
    emits null for an empty collection. These are unambiguous representation
    differences for collection fields. We normalize only those cases; numeric,
    boolean, enum and arbitrary scalar mismatches remain untouched and are
    rejected by Pydantic.
    """
    if changes is None:
        changes = []

    origin = get_origin(annotation)
    args = get_args(annotation)

    # Unwrap Optional/PEP 604 unions while retaining null where it is allowed.
    if origin in (types.UnionType, Union):
        non_none = [arg for arg in args if arg is not type(None)]
        if value is None and len(non_none) != len(args):
            return None
        matching = next((arg for arg in non_none if get_origin(arg) is list), None)
        if matching is None:
            matching = next((arg for arg in non_none if isinstance(arg, type) and issubclass(arg, BaseModel) and isinstance(value, dict)), None)
        if matching is None and len(non_none) == 1:
            matching = non_none[0]
        if matching is not None:
            return _normalise_gemini_json_shape(value, matching, path, changes)
        return value

    if origin is list:
        item_annotation = args[0] if args else Any
        is_evidence_point = (
            isinstance(item_annotation, type)
            and issubclass(item_annotation, BaseModel)
            and {"claim", "source_refs"}.issubset(item_annotation.model_fields)
        )
        if value is None:
            changes.append({"path": path, "action": "null_to_empty_list", "from_type": "null"})
            return []
        if isinstance(value, str):
            if not value.strip():
                changes.append({"path": path, "action": "empty_string_to_empty_list", "from_type": "string"})
                return []
            if item_annotation is str:
                changes.append({"path": path, "action": "single_string_wrapped_as_list", "from_type": "string"})
                return [value]
            if is_evidence_point:
                changes.append({"path": path, "action": "single_evidence_claim_wrapped_as_list", "from_type": "string"})
                return [{"claim": value, "source_refs": []}]
        if isinstance(value, dict) and (item_annotation is dict or (isinstance(item_annotation, type) and issubclass(item_annotation, BaseModel)) or get_origin(item_annotation) is dict):
            changes.append({"path": path, "action": "single_object_wrapped_as_list", "from_type": "object"})
            value = [value]
        if not isinstance(value, list):
            return value
        normalized_items = []
        for index, item in enumerate(value):
            item_path = f"{path}[{index}]"
            if isinstance(item, str) and is_evidence_point:
                changes.append({"path": item_path, "action": "evidence_claim_string_to_object", "from_type": "string"})
                item = {"claim": item, "source_refs": []}
            normalized_items.append(_normalise_gemini_json_shape(item, item_annotation, item_path, changes))
        return normalized_items

    if origin is dict:
        if not isinstance(value, dict):
            return value
        value_annotation = args[1] if len(args) > 1 else Any
        return {key: _normalise_gemini_json_shape(item, value_annotation, f"{path}.{key}", changes) for key, item in value.items()}

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if not isinstance(value, dict):
            return value
        return _normalise_gemini_model_object(value, annotation, path, changes)

    return value


def _normalise_gemini_literal(value: Any, field_name: str, annotation: Any, path: str,
                              changes: list[dict[str, str]]) -> Any:
    """Map common natural-language enum aliases to the model's canonical literals.

    This is deliberately allow-listed. Unknown labels are left untouched so
    Pydantic rejects them instead of silently turning an arbitrary answer into
    a valid academic judgement.
    """
    if not isinstance(value, str) or get_origin(annotation) is not Literal:
        return value

    allowed = get_args(annotation)
    if value in allowed:
        return value
    # Case/whitespace-only variations are safe canonicalizations.
    canonical_casefold = {str(item).strip().casefold(): item for item in allowed}
    casefold_match = canonical_casefold.get(value.strip().casefold())
    if casefold_match is not None:
        changes.append({"path": path, "action": "literal_case_normalized",
                        "from_value": value, "to_value": str(casefold_match)})
        return casefold_match

    token = re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()
    token = re.sub(r"\s+", " ", token)

    aliases: dict[str, dict[str, str]] = {
        "academic_relevance": {
            "very strong compatibility": "Strong relationship",
            "very strong relationship": "Strong relationship",
            "strong compatibility": "Strong relationship",
            "strong academic compatibility": "Strong relationship",
            "strong academic relationship": "Strong relationship",
            "strong relationship": "Strong relationship",
            "very strong": "Strong relationship",
            "strong": "Strong relationship",
            "meaningful compatibility": "Meaningful relationship",
            "meaningful academic compatibility": "Meaningful relationship",
            "moderate compatibility": "Meaningful relationship",
            "meaningful": "Meaningful relationship",
            "moderate relationship": "Meaningful relationship",
            "meaningful relationship": "Meaningful relationship",
            "partial compatibility": "Limited relationship",
            "partial academic compatibility": "Limited relationship",
            "limited compatibility": "Limited relationship",
            "low compatibility": "Limited relationship",
            "low academic compatibility": "Limited relationship",
            "partial relationship": "Limited relationship",
            "low": "Limited relationship",
            "limited": "Limited relationship",
            "limited relationship": "Limited relationship",
            "partial": "Limited relationship",
            "negligible compatibility": "No meaningful relationship",
            "negligible relationship": "No meaningful relationship",
            "no meaningful compatibility": "No meaningful relationship",
            "no academic relationship": "No meaningful relationship",
            "no overlap": "No meaningful relationship",
            "negligible": "No meaningful relationship",
            "no meaningful": "No meaningful relationship",
            "no meaningful relationship": "No meaningful relationship",
            "insufficient information": "Insufficient evidence",
            "insufficient data": "Insufficient evidence",
            "not enough evidence": "Insufficient evidence",
            "unable to assess": "Insufficient evidence",
            "cannot assess": "Insufficient evidence",
            "insufficient": "Insufficient evidence",
            "insufficient evidence": "Insufficient evidence",
        },
        "difficulty": {
            "easy": "Low", "very easy": "Low", "low difficulty": "Low",
            "moderate": "Medium", "moderate difficulty": "Medium", "average": "Medium",
            "medium difficulty": "Medium", "difficult": "High", "hard": "High",
            "very difficult": "High", "high difficulty": "High",
            "low": "Low", "medium": "Medium", "high": "High", "unknown": "Unknown",
            "not specified": "Unknown", "not assessed": "Unknown",
            "insufficient evidence": "Unknown", "insufficient data": "Unknown", "not enough information": "Unknown",
            "not available": "Unknown", "unavailable": "Unknown", "n a": "Unknown",
        },
        "workload": {
            "light": "Low", "low workload": "Low", "light workload": "Low",
            "moderate": "Medium", "moderate workload": "Medium", "average": "Medium",
            "medium workload": "Medium", "heavy": "High", "high workload": "High",
            "heavy workload": "High", "very high": "High", "intensive": "High",
            "low": "Low", "medium": "Medium", "high": "High", "unknown": "Unknown",
            "not specified": "Unknown", "not assessed": "Unknown",
            "insufficient evidence": "Unknown", "insufficient data": "Unknown", "not enough information": "Unknown",
            "not available": "Unknown", "unavailable": "Unknown", "n a": "Unknown",
        },
        "confidence": {
            "high confidence": "High", "very high": "High", "strong confidence": "High", "high": "High",
            "moderate": "Medium", "moderate confidence": "Medium", "medium confidence": "Medium", "medium": "Medium",
            "medium to high": "Medium", "moderate to high": "Medium", "medium high confidence": "Medium",
            "low confidence": "Low", "weak confidence": "Low", "uncertain": "Low", "low": "Low",
            "insufficient evidence": "Low", "insufficient information": "Low", "unknown": "Low",
        },
    }

    mapped = aliases.get(field_name, {}).get(token)
    # Gemini may append a short parenthetical explanation to an otherwise
    # canonical label. Only accept that form when the leading phrase exactly
    # matches an allow-listed alias.
    if mapped is None:
        for alias, canonical in aliases.get(field_name, {}).items():
            if token.startswith(alias + " "):
                mapped = canonical
                break
    if mapped is not None and mapped in allowed:
        changes.append({"path": path, "action": "literal_alias_normalized",
                        "from_value": value, "to_value": mapped})
        return mapped
    changes.append({"path": path, "action": "unrecognized_literal_left_for_validation",
                    "from_value": value, "allowed_values": " | ".join(str(item) for item in allowed)})
    return value


def _normalise_gemini_model_object(value: dict[str, Any], model: type[BaseModel], path: str = "response", changes: list[dict[str, str]] | None = None) -> dict[str, Any]:
    """Normalize safe collection-shape drift and known enum aliases."""
    changes = changes if changes is not None else []
    normalized = dict(value)
    for field_name, field_info in model.model_fields.items():
        if field_name not in normalized:
            continue
        field_path = f"{path}.{field_name}"
        normalized[field_name] = _normalise_gemini_json_shape(
            normalized[field_name], field_info.annotation, field_path, changes
        )
        normalized[field_name] = _normalise_gemini_literal(
            normalized[field_name], field_name, field_info.annotation, field_path, changes
        )
    return normalized


def _skip_gemini_json_separators(text: str, position: int) -> int:
    """Skip harmless whitespace and Markdown fence separators between JSON roots."""
    length = len(text)
    while position < length:
        if text[position].isspace():
            position += 1
            continue
        if text.startswith("```json", position):
            position += len("```json")
            continue
        if text.startswith("```", position):
            position += 3
            continue
        if text.startswith("---", position):
            position += 3
            continue
        break
    return position


def _merge_gemini_json_roots(roots: list[Any], changes: list[dict[str, str]]) -> Any:
    """Merge only unambiguous JSON fragments; never silently discard a second root."""
    if len(roots) == 1:
        return roots[0]

    if all(isinstance(item, dict) and "candidate_index" in item for item in roots):
        candidate_items = roots
        base: dict[str, Any] = {}
    elif all(isinstance(item, list) for item in roots):
        combined: list[Any] = []
        for item in roots:
            combined.extend(item)
        changes.append({"path": "response", "action": "concatenated_json_arrays_merged",
                        "root_count": str(len(roots))})
        return combined
    elif all(isinstance(item, dict) for item in roots) and any("candidates" in item for item in roots):
        candidate_items = []
        base = {}
        for root_index, root in enumerate(roots):
            assert isinstance(root, dict)
            if "candidate_index" in root and "candidates" not in root:
                candidate_items.append(root)
                continue
            for key, value in root.items():
                if key == "candidates":
                    if not isinstance(value, list) or not all(isinstance(candidate, dict) for candidate in value):
                        raise ValueError("A concatenated response 'candidates' field was not an array of objects")
                    candidate_items.extend(value)
                elif key not in base:
                    base[key] = value
                elif base[key] != value:
                    if isinstance(base[key], dict) and isinstance(value, dict):
                        # Merge distinct course-profile fields, but reject conflicts.
                        merged = dict(base[key])
                        for nested_key, nested_value in value.items():
                            if nested_key in merged and merged[nested_key] != nested_value:
                                raise ValueError(f"Conflicting JSON fragments at {key}.{nested_key}")
                            merged[nested_key] = nested_value
                        base[key] = merged
                    else:
                        raise ValueError(f"Conflicting JSON fragments at {key}")
    elif all(isinstance(item, dict) for item in roots):
        # Permit disjoint top-level objects (for example independently emitted
        # `home` and `candidates` fragments), but reject conflicting values.
        base = {}
        candidate_items = []
        has_candidate_records = False
        for root in roots:
            assert isinstance(root, dict)
            for key, value in root.items():
                if key in base and base[key] != value:
                    raise ValueError(f"Conflicting JSON fragments at {key}")
                base[key] = value
            if "candidate_index" in root:
                has_candidate_records = True
                candidate_items.append(root)
        if has_candidate_records:
            base.pop("candidate_index", None)
    else:
        raise ValueError("Multiple JSON roots have incompatible top-level structures")

    if candidate_items:
        # A candidate may be repeated when a model emits both a full envelope
        # and a continuation fragment. Exact duplicates are harmless; two
        # different records for the same index are ambiguous and must fail.
        by_index: dict[int, dict[str, Any]] = {}
        unindexed: list[dict[str, Any]] = []
        duplicate_count = 0
        for item in candidate_items:
            index = item.get("candidate_index")
            if isinstance(index, int) and not isinstance(index, bool):
                previous = by_index.get(index)
                if previous is None:
                    by_index[index] = item
                elif previous == item:
                    duplicate_count += 1
                else:
                    raise ValueError(f"Conflicting candidate JSON fragments for candidate_index={index}")
            else:
                unindexed.append(item)
        if unindexed:
            # Do not silently add candidates without identity when other pieces
            # use indexed candidates; the caller must be able to prove ordering.
            raise ValueError("A concatenated candidate response contained an item without candidate_index")
        base["candidates"] = [by_index[index] for index in sorted(by_index)]
        changes.append({"path": "response.candidates", "action": "concatenated_candidate_fragments_merged",
                        "root_count": str(len(roots)), "candidate_count": str(len(base["candidates"]))})
        if duplicate_count:
            changes.append({"path": "response.candidates", "action": "identical_candidate_fragments_deduplicated",
                            "count": str(duplicate_count)})
        return base

    changes.append({"path": "response", "action": "disjoint_json_fragments_merged",
                    "root_count": str(len(roots))})
    return base


def _parse_gemini_json_output(output_text: str, changes: list[dict[str, str]] | None = None) -> Any:
    """Parse one JSON value, safely handle common concatenated fragments, and report repairs.

    Gemini JSON mode is a generation hint rather than a strict grammar guarantee.
    This parser tolerates a short preamble, Markdown fences, trailing prose, and
    concatenated JSON fragments. Multiple roots are merged only when their shape
    proves the merge unambiguous; conflicting or truncated data is rejected.
    """
    changes = changes if changes is not None else []
    if not isinstance(output_text, str) or not output_text.strip():
        raise json.JSONDecodeError("Gemini returned empty JSON text", str(output_text), 0)

    text = output_text.lstrip("\ufeff \t\r\n")
    start = _skip_gemini_json_separators(text, 0)
    if start < len(text) and text.startswith("```", start):
        start = _skip_gemini_json_separators(text, start)
    if start >= len(text) or text[start] not in "{[":
        first_json = min((pos for pos in (text.find("{"), text.find("[")) if pos >= 0), default=-1)
        if first_json < 0:
            raise json.JSONDecodeError("No JSON object or array found in Gemini output", text, 0)
        changes.append({"path": "response", "action": "leading_non_json_text_ignored",
                        "characters": str(first_json)})
        start = first_json

    decoder = json.JSONDecoder()
    roots: list[Any] = []
    cursor = start
    while cursor < len(text):
        cursor = _skip_gemini_json_separators(text, cursor)
        if cursor >= len(text):
            break
        if text[cursor] not in "{[":
            # Once a complete JSON root exists, prose after it is not part of
            # the data model. It is recorded, never interpreted as course data.
            if roots:
                changes.append({"path": "response", "action": "trailing_non_json_text_ignored",
                                "characters": str(len(text) - cursor)})
                break
            raise json.JSONDecodeError("Expected a JSON object or array", text, cursor)
        try:
            value, end = decoder.raw_decode(text, cursor)
        except json.JSONDecodeError:
            raise
        roots.append(value)
        cursor = end

    if not roots:
        raise json.JSONDecodeError("No JSON value found in Gemini output", text, start)
    merged = _merge_gemini_json_roots(roots, changes)
    return merged


def _gemini_generate(prompt: str, response_model: type[BaseModel], *, phase: str = "unspecified", candidate_count: int = 0, payload_chars: int | None = None, payload_kb: float | None = None, diagnostics: dict[str, Any] | None = None, use_response_schema: bool = True, _validation_repair_attempt: int = 0) -> dict[str, Any]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise GeminiAnalysisError("missing_key")
    try:
        from google import genai
    except ImportError as exc:
        diagnostic = _log_gemini_failure("provider", "sdk_import", exc, key)
        raise GeminiAnalysisError("provider", diagnostic) from exc
    schema: dict[str, Any] | None = None
    if use_response_schema:
        try:
            # Provider schemas are used only for deliberately compact response models
            # (the smoke test and one-candidate semantic judgement). Large extraction
            # profiles continue to use JSON MIME plus full local Pydantic validation.
            schema = _gemini_provider_schema(response_model)
        except Exception as exc:
            diagnostic = _log_gemini_failure("invalid_request", "schema_generation", exc, key)
            raise GeminiAnalysisError("invalid_request", diagnostic) from exc
    schema_chars = len(json.dumps(schema, ensure_ascii=False)) if schema is not None else 0
    schema_properties = 0
    schema_max_depth = 0
    def _measure_schema(node: Any, depth: int = 0) -> None:
        nonlocal schema_properties, schema_max_depth
        if isinstance(node, dict):
            schema_max_depth = max(schema_max_depth, depth)
            schema_properties += len(node.get("properties") or {})
            for value in node.values():
                _measure_schema(value, depth + 1)
        elif isinstance(node, list):
            for value in node:
                _measure_schema(value, depth + 1)
    if schema is not None:
        _measure_schema(schema)
    # When use_response_schema=False (currently the broad document-preparation
    # response), request JSON MIME without the provider schema. The original nested
    # extraction schema triggered Gemini's too-many-states rejection. Pydantic remains
    # the full client-side contract for that phase.
    response_format = ({"type": "text", "mime_type": "application/json", "schema": schema}
                       if schema is not None else {"type": "text", "mime_type": "application/json"})
    response_mode = "json_schema" if schema is not None else "json_mime_type_client_validated"
    logger.info("Gemini response mode phase=%s mode=%s schema_chars=%d properties=%d max_depth=%d",
                phase, response_mode, schema_chars, schema_properties, schema_max_depth)
    interaction = None
    phase_started = time.monotonic()
    timeout_seconds = _gemini_timeout_seconds()
    attempts_used = 0
    for attempt in range(3):
        attempts_used = attempt + 1
        attempt_started = time.monotonic()
        try:
            with genai.Client(api_key=key) as client:
                request_kwargs = {
                    "model": _gemini_model(),
                    "input": prompt,
                    "store": False,
                    "timeout": timeout_seconds,
                }
                if response_format is not None:
                    request_kwargs["response_format"] = response_format
                interaction = client.interactions.create(**request_kwargs)
            attempt_duration = round(time.monotonic() - attempt_started, 3)
            break
        except Exception as exc:  # Provider exception classes differ across SDK releases.
            attempt_duration = round(time.monotonic() - attempt_started, 3)
            status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
            category = _classify_provider_error(status, getattr(exc, "message", None) or str(exc), exc)
            logger.info("Gemini attempt phase=%s model=%s candidate_count=%d payload_chars=%s payload_kb=%s schema_chars=%d schema_properties=%d schema_max_depth=%d timeout_seconds=%d attempt=%d duration_seconds=%.3f category=%s",
                        phase, _gemini_model(), candidate_count, payload_chars, payload_kb, schema_chars, schema_properties, schema_max_depth, timeout_seconds, attempt + 1, attempt_duration, category)
            if category == "temporary" and attempt < 2:
                headers = getattr(exc, "headers", None) or getattr(getattr(exc, "response", None), "headers", {}) or {}
                retry_after = (headers.get("Retry-After") or headers.get("retry-after")) if hasattr(headers, "get") else None
                try:
                    delay = min(10.0, max(0.0, float(retry_after))) if retry_after is not None else float(2 ** attempt)
                except (TypeError, ValueError):
                    try:
                        delay = min(10.0, max(0.0, parsedate_to_datetime(str(retry_after)).timestamp() - time.time()))
                    except (TypeError, ValueError, OverflowError):
                        delay = float(2 ** attempt)
                time.sleep(delay)
                continue
            total_duration = round(time.monotonic() - phase_started, 3)
            request_info = {"timeout_seconds": timeout_seconds, "attempt": attempt + 1, "duration_seconds": total_duration,
                            "payload_chars": payload_chars, "payload_kb": payload_kb, "candidate_count": candidate_count,
                            "schema_chars": schema_chars, "schema_properties": schema_properties, "schema_max_depth": schema_max_depth, "response_mode": response_mode,
                            "candidate_index": (diagnostics or {}).get("candidate_index", "unknown")}
            logger.info("Gemini phase finished phase=%s model=%s status=failed category=%s candidates=%d payload_chars=%s payload_kb=%s timeout_seconds=%d attempts=%d duration_seconds=%.3f",
                        phase, _gemini_model(), category, candidate_count, payload_chars, payload_kb, timeout_seconds, attempt + 1, total_duration)
            diagnostic = _log_gemini_failure(category, phase if phase != "unspecified" else "api_request", exc, key, status_code=getattr(exc, "status_code", None), request_info=request_info)
            if diagnostics is not None:
                diagnostics.update({"phase": phase, "status": "failed", "failure_category": category,
                                    "attempts": attempt + 1, "duration_seconds": total_duration,
                                    "payload_chars": payload_chars, "payload_kb": payload_kb,
                                    "payload_token_estimate": int(math.ceil(payload_chars / 4)) if payload_chars is not None else None,
                                    "token_estimate_method": "approximate characters/4; not provider tokenization",
                                    "schema_chars": schema_chars, "schema_properties": schema_properties,
                                    "schema_max_depth": schema_max_depth, "response_mode": response_mode, "candidate_count": candidate_count})
                if _gemini_audit_enabled():
                    diagnostics["request_audit"] = {"model": _gemini_model(), "input": _redact_gemini_audit_text(prompt),
                        "response_format": response_format,
                        "store": False, "timeout_seconds": timeout_seconds,
                        "schema_chars": schema_chars, "schema_properties": schema_properties, "schema_max_depth": schema_max_depth, "response_mode": response_mode,
                            "candidate_index": (diagnostics or {}).get("candidate_index", "unknown")}
            raise GeminiAnalysisError(category, diagnostic) from exc
    output_text = getattr(interaction, "output_text", None)
    if not isinstance(output_text, str) or not output_text.strip():
        exc = ValueError("Interactions API returned no text output")
        total_duration = round(time.monotonic() - phase_started, 3)
        request_info = {"timeout_seconds": timeout_seconds, "attempt": attempts_used, "duration_seconds": total_duration,
                        "payload_chars": payload_chars, "payload_kb": payload_kb, "candidate_count": candidate_count,
                        "schema_chars": schema_chars, "schema_properties": schema_properties, "schema_max_depth": schema_max_depth, "response_mode": response_mode,
                            "candidate_index": (diagnostics or {}).get("candidate_index", "unknown")}
        logger.info("Gemini phase finished phase=%s model=%s status=failed category=invalid_response candidates=%d payload_chars=%s payload_kb=%s timeout_seconds=%d attempts=%d duration_seconds=%.3f",
                    phase, _gemini_model(), candidate_count, payload_chars, payload_kb, timeout_seconds, attempts_used, total_duration)
        diagnostic = _log_gemini_failure("invalid_response", phase if phase != "unspecified" else "structured_response", exc, key, request_info=request_info)
        if diagnostics is not None:
            diagnostics.update({"phase": phase, "status": "failed", "failure_category": "invalid_response",
                                "attempts": attempts_used, "duration_seconds": total_duration,
                                "payload_chars": payload_chars, "payload_kb": payload_kb,
                                "payload_token_estimate": int(math.ceil(payload_chars / 4)) if payload_chars is not None else None,
                                "token_estimate_method": "approximate characters/4; not provider tokenization",
                                "candidate_count": candidate_count, "schema_chars": schema_chars,
                                "schema_properties": schema_properties, "schema_max_depth": schema_max_depth,
                                "response_mode": response_mode})
            if _gemini_audit_enabled():
                diagnostics["request_audit"] = {"model": _gemini_model(), "input": _redact_gemini_audit_text(prompt),
                        "response_format": response_format,
                        "store": False, "timeout_seconds": timeout_seconds,
                        "schema_chars": schema_chars, "schema_properties": schema_properties, "schema_max_depth": schema_max_depth, "response_mode": response_mode,
                            "candidate_index": (diagnostics or {}).get("candidate_index", "unknown")}
        raise GeminiAnalysisError("invalid_response", diagnostic)
    response_normalizations: list[dict[str, str]] = []
    try:
        raw_response = _parse_gemini_json_output(output_text, changes=response_normalizations)
        normalized_response = _normalise_gemini_model_object(raw_response, response_model, changes=response_normalizations) if isinstance(raw_response, dict) else raw_response
        parsed = response_model.model_validate(normalized_response)
    except (json.JSONDecodeError, TypeError, ValueError, ValidationError) as exc:
        issues = exc.errors(include_input=False) if isinstance(exc, ValidationError) else []
        issue_summary = "; ".join(f"{'.'.join(str(part) for part in item.get('loc', ())) or 'response'}: {item.get('type', 'validation_error')}" for item in issues[:8])
        # JSON MIME is a hint, not a schema guarantee. Follow Google's documented
        # recommendation for client-side validation: issue one bounded repair request
        # containing the validation paths and previous response. Never accept the
        # malformed response, and never retry indefinitely.
        if not use_response_schema and _validation_repair_attempt == 0:
            raw_for_repair = output_text[:60000]
            repair_prompt = (
                prompt
                + "\n\nCORRECTION REQUIRED: Your previous JSON response failed local validation. "
                  "Return the complete corrected JSON object, not a patch. Preserve all factual content, "
                  "do not invent evidence, and correct only the response structure/types and missing required "
                  "narrative fields. Every array field must be a JSON array, including one-item arrays. "
                  "Every evidence item must be an object with 'claim' and 'source_refs' (an array). "
                  "Use exact enum values: academic_relevance is one of ['Strong relationship', 'Meaningful relationship', 'Limited relationship', 'No meaningful relationship', 'Insufficient evidence']; "
                  "difficulty and workload are each one of ['Low', 'Medium', 'High', 'Unknown']; confidence is one of ['High', 'Medium', 'Low']. "
                  "For an empty collection use []. For unknown scalar values use null only where permitted. "
                  "Do not omit the top-level envelope or candidates.\n"
                + "LOCAL VALIDATION ERRORS: " + (issue_summary or type(exc).__name__)
                + "\nPREVIOUS RESPONSE TO CORRECT:\n" + raw_for_repair
            )
            repair_diag: dict[str, Any] = {}
            try:
                repaired = _gemini_generate(
                    repair_prompt, response_model, phase=phase, candidate_count=candidate_count,
                    payload_chars=payload_chars, payload_kb=payload_kb, diagnostics=repair_diag,
                    use_response_schema=False, _validation_repair_attempt=1,
                )
                if diagnostics is not None:
                    diagnostics.update(repair_diag)
                    diagnostics["validation_repair_attempts"] = 1
                    diagnostics["initial_validation_issues"] = issue_summary
                    diagnostics["response_status"] = "pydantic_validated_after_repair"
                    if _gemini_audit_enabled():
                        diagnostics.setdefault("request_audit", {})["initial_validation_issues"] = issue_summary
                        diagnostics["request_audit"]["validation_repair_prompt_chars"] = len(repair_prompt)
                return repaired
            except GeminiAnalysisError as repair_exc:
                if diagnostics is not None:
                    diagnostics["validation_repair_attempts"] = 1
                    diagnostics["initial_validation_issues"] = issue_summary
                    diagnostics["validation_repair_failure"] = repair_exc.category
        total_duration = round(time.monotonic() - phase_started, 3)
        request_info = {"timeout_seconds": timeout_seconds, "attempt": attempts_used, "duration_seconds": total_duration,
                        "payload_chars": payload_chars, "payload_kb": payload_kb, "candidate_count": candidate_count,
                        "schema_chars": schema_chars, "schema_properties": schema_properties, "schema_max_depth": schema_max_depth, "response_mode": response_mode,
                            "candidate_index": (diagnostics or {}).get("candidate_index", "unknown")}
        logger.info("Gemini phase finished phase=%s model=%s status=failed category=invalid_response candidates=%d payload_chars=%s payload_kb=%s timeout_seconds=%d attempts=%d duration_seconds=%.3f",
                    phase, _gemini_model(), candidate_count, payload_chars, payload_kb, timeout_seconds, attempts_used, total_duration)
        diagnostic = _log_gemini_failure("invalid_response", phase if phase != "unspecified" else "pydantic_validation", exc, key, message=issue_summary, request_info=request_info)
        if diagnostics is not None:
            diagnostics.update({"phase": phase, "status": "failed", "failure_category": "invalid_response",
                                "validation_issues": issue_summary, "response_normalizations": response_normalizations, "attempts": attempts_used,
                                "duration_seconds": total_duration, "payload_chars": payload_chars,
                                "payload_kb": payload_kb, "candidate_count": candidate_count})
            if _gemini_audit_enabled():
                diagnostics["request_audit"] = {"model": _gemini_model(), "input": _redact_gemini_audit_text(prompt),
                        "response_format": response_format,
                        "store": False, "timeout_seconds": timeout_seconds, "validation_issues": issue_summary,
                        "response_normalizations": response_normalizations,
                        "schema_chars": schema_chars, "schema_properties": schema_properties, "schema_max_depth": schema_max_depth, "response_mode": response_mode,
                            "candidate_index": (diagnostics or {}).get("candidate_index", "unknown")}
        raise GeminiAnalysisError("invalid_response", diagnostic) from exc
    total_duration = round(time.monotonic() - phase_started, 3)
    request_diagnostic = {"phase": phase, "model": _gemini_model(), "candidate_count": candidate_count,
                          "payload_chars": payload_chars, "payload_kb": payload_kb,
                          "payload_token_estimate": int(math.ceil(payload_chars / 4)) if payload_chars is not None else None,
                          "token_estimate_method": "approximate characters/4; not provider tokenization",
                          "timeout_seconds": timeout_seconds,
                          "attempts": attempts_used, "duration_seconds": total_duration, "status": "success",
                          "schema_chars": schema_chars, "schema_properties": schema_properties,
                          "schema_max_depth": schema_max_depth, "response_mode": response_mode}
    logger.info("Gemini phase finished phase=%s model=%s status=success candidates=%d payload_chars=%s payload_kb=%s timeout_seconds=%d attempts=%d duration_seconds=%.3f",
                phase, _gemini_model(), candidate_count, payload_chars, payload_kb, timeout_seconds, attempts_used, total_duration)
    if diagnostics is not None:
        parsed_data = parsed.model_dump(mode="json")
        diagnostics.update(request_diagnostic)
        diagnostics["response_fields"] = sorted(parsed_data.keys()) if isinstance(parsed_data, dict) else []
        diagnostics["response_status"] = "pydantic_validated_with_normalization" if response_normalizations else "pydantic_validated"
        diagnostics["response_normalizations"] = response_normalizations
        if _gemini_audit_enabled():
            diagnostics["request_audit"] = {
                "model": _gemini_model(),
                "input": _redact_gemini_audit_text(prompt),
                "response_format": response_format,
                "store": False, "timeout_seconds": timeout_seconds,
                "structured_response": json.loads(_redact_gemini_audit_text(json.dumps(parsed_data, ensure_ascii=False))),
                "response_normalizations": response_normalizations,
            }
    return parsed.model_dump(mode="json")


def run_gemini_smoke_test() -> dict[str, Any]:
    """Make a quota-consuming, minimal Interactions request and validate its JSON."""
    if not gemini_configured():
        raise GeminiAnalysisError("missing_key")
    result = _gemini_generate(
        'Return a JSON object with exactly one field, status, set to the string "ok".',
        GeminiSmokeResponse,
    )
    if result.get("status") != "ok":
        diagnostic = f"model={_gemini_model()}; phase=smoke_assertion; expected status=ok"
        logger.error("Gemini failure category=invalid_response %s", diagnostic)
        raise GeminiAnalysisError("invalid_response", diagnostic)
    return result


def _main() -> int:
    if sys.argv[1:] != ["--gemini-smoke-test"]:
        print("Usage: python advisor.py --gemini-smoke-test", file=sys.stderr)
        return 2
    from dotenv import load_dotenv
    load_dotenv()
    try:
        result = run_gemini_smoke_test()
    except GeminiAnalysisError as exc:
        print(f"Gemini smoke test failed ({exc.category}): {exc}", file=sys.stderr)
        return 1
    print(f"Gemini smoke test succeeded for {_gemini_model()}: Pydantic validated {result!r}.")
    return 0


def _norm_label(value: str) -> str:
    # Normalize typographic apostrophes before accent folding: UdL uses
    # Activitats d’avaluació, while extraction labels are compared as ASCII.
    value = (value or "").translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "´": "'", "`": "'", "–": "-", "—": "-", "‑": "-"}))
    value = unicodedata.normalize("NFKD", value)
    return re.sub(r"\s+", " ", "".join(ch for ch in value if not unicodedata.combining(ch))).strip().casefold().rstrip(":")


def _normalize_semester(value: Any) -> str | None:
    """Map common source terms to preference seasons without inferring exact dates."""
    normalized = _norm_label(str(value or ""))
    if not normalized:
        return None
    autumn = bool(re.search(r"\b(?:autumn|fall|winter|ws|1st semester|first semester|semester 1)\b", normalized))
    spring = bool(re.search(r"\b(?:spring|summer|ss|2nd semester|second semester|semester 2)\b", normalized))
    if autumn == spring:
        return None
    return "Autumn" if autumn else "Spring"


LANGUAGE_NAMES = {"ANG": "English", "CAS": "Spanish / Castilian", "CAT": "Catalan"}
LANGUAGE_ALIASES = {
    "ang": ("ANG", "English"), "english": ("ANG", "English"), "angles": ("ANG", "English"),
    "cas": ("CAS", "Spanish / Castilian"), "spanish": ("CAS", "Spanish / Castilian"),
    "castilian": ("CAS", "Spanish / Castilian"), "castellano": ("CAS", "Spanish / Castilian"), "espanol": ("CAS", "Spanish / Castilian"), "castella": ("CAS", "Spanish / Castilian"),
    "cat": ("CAT", "Catalan"), "catalan": ("CAT", "Catalan"), "catala": ("CAT", "Catalan"),
    "cze": ("CZE", "Czech"), "czech": ("CZE", "Czech"), "cesky": ("CZE", "Czech"), "cestina": ("CZE", "Czech"),
}
LANGUAGE_NAMES["CZE"] = "Czech"


def _parse_language_cell(raw: str | None) -> list[dict[str, Any]]:
    """Parse canonical UdL codes and explicit language names, preserving source wording."""
    text = re.sub(r"\s+", " ", str(raw or "")).strip()
    if not text:
        return []
    result: list[dict[str, Any]] = []
    # Codes are invariant across guide languages. Never infer them from headings or prose language.
    for part in re.split(r"\s*(?:;|,|\||\n)\s*", text):
        match = re.match(r"\s*([A-Za-zÀ-ÿ /-]+?)\s*(?::|=)?\s*(\d+(?:[.,]\d+)?)\s*%\s*$", part)
        label = match.group(1).strip(" :") if match else part.strip()
        pct = float(match.group(2).replace(",", ".")) if match else None
        normalized = _norm_label(label)
        tokens = re.findall(r"[A-Za-zÀ-ÿ]+", label)
        recognized = LANGUAGE_ALIASES.get(normalized)
        if not recognized:
            recognized = next((LANGUAGE_ALIASES.get(_norm_label(token)) for token in tokens if LANGUAGE_ALIASES.get(_norm_label(token))), None)
        if recognized:
            code, name = recognized
            record = {"code": code, "name": name, "original": label}
        else:
            # Keep short code-like values unknown; don't turn surrounding labels into guessed languages.
            code_match = re.fullmatch(r"[A-Za-z]{2,5}", label)
            record = {"code": label.upper() if code_match else None, "name": None, "original": label, "unknown": True}
        if pct is not None:
            if 0 <= pct <= 100:
                record["percentage"] = pct
            else:
                record["unknown"] = True
                record["invalid_percentage"] = True
        result.append(record)
    return result


def _teaching_language_distribution(staff: list[dict[str, Any]], evidence_ref: str) -> dict[str, Any]:
    known: dict[str, float] = {}
    raw_values = []
    has_percent = False
    all_rows_known = bool(staff)
    unknown_explicit_pct = 0.0
    all_rows_percent = bool(staff)
    for person in staff:
        languages = person.get("languages", [])
        if not languages or any(item.get("unknown") for item in languages):
            all_rows_known = False
        if not languages or any("percentage" not in item for item in languages):
            all_rows_percent = False
        raw_values.append({"teacher": person.get("teacher"), "credits_taught": person.get("credits_taught"), "language": person.get("language")})
        for language in languages:
            code = language.get("code")
            pct = language.get("percentage")
            if code in LANGUAGE_NAMES and pct is not None:
                known[code] = known.get(code, 0.0) + float(pct)
                has_percent = True
            elif language.get("unknown") and pct is not None:
                unknown_explicit_pct += float(pct)
    total = sum(known.values())
    if has_percent:
        # Course-level proportions are accepted only when the explicit rows describe a near-complete distribution.
        method = "explicit_percentages"
        complete = all_rows_known and abs(total - 100) <= 2
        if all_rows_known and all_rows_percent and not complete and total > 0:
            credits = []
            for person in staff:
                try:
                    credits.append(float(str(person.get("credits_taught", "")).replace(",", ".")))
                except ValueError:
                    credits.append(0.0)
            if sum(credits) > 0:
                weighted: dict[str, float] = {}
                for person, credit in zip(staff, credits):
                    for item in person.get("languages", []):
                        if item.get("code") in LANGUAGE_NAMES:
                            weighted[item["code"]] = weighted.get(item["code"], 0.0) + credit * float(item.get("percentage", 0)) / 100
                weighted_total = sum(weighted.values())
                if weighted_total:
                    known = {code: value * 100 / weighted_total for code, value in weighted.items()}
                    total, complete, method = 100.0, True, "credit_weighted_teacher_percentages"
        if complete and total and total != 100:
            known = {code: value * 100 / total for code, value in known.items()}
        elif not complete and all_rows_known and total > 0 and method != "credit_weighted_teacher_percentages":
            # Rows do not add up to a supported course share and cannot be safely combined.
            known = {}
            total = 0.0
            method = "incomplete"
        known_pct = min(total, 100.0)
    elif all_rows_known and all(len(person.get("languages", [])) == 1 for person in staff):
        credit_values = []
        for person in staff:
            try:
                credit_values.append(float(str(person.get("credits_taught", "")).replace(",", ".")))
            except ValueError:
                credit_values.append(0.0)
        if sum(credit_values) > 0:
            for person, credits in zip(staff, credit_values):
                # Credit-weighted aggregation is supported by explicit teacher-to-credit table rows.
                for language in person["languages"]:
                    if language.get("code") in LANGUAGE_NAMES:
                        known[language["code"]] = known.get(language["code"], 0.0) + credits * 100 / sum(credit_values) / len(person["languages"])
            known_pct, complete, method = 100.0, True, "credit_weighted_teacher_allocations"
        else:
            known_pct, complete, method = 0.0, False, "incomplete"
    else:
        known_pct = min(total, 100.0)
        complete, method = False, "incomplete"
    languages = [{"code": code, "name": LANGUAGE_NAMES[code], "percentage": round(value, 1)} for code, value in sorted(known.items())]
    remainder = max(0.0, 100.0 - known_pct)
    unknown_pct = round(max(unknown_explicit_pct, remainder), 1) if remainder > 0 or unknown_explicit_pct else None
    return {"languages": languages, "known_percentage": round(known_pct, 1), "unknown_percentage": unknown_pct,
            "is_complete": bool(complete), "aggregation_method": method,
            "evidence": [evidence_ref] if staff else [], "raw_values": raw_values}


def _table_rows(table: Any) -> tuple[list[str], list[list[str]]]:
    rows = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
    if not rows:
        return [], []
    def cells(row: Any) -> list[str]:
        return [re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)]
    headers = cells(rows[0])
    first_values = cells(rows[0])
    header_like = bool(first_values) and (len(first_values) > 1 or rows[0].find("th", recursive=False))
    data_rows = rows[1:] if header_like else rows
    return headers, [cells(row) for row in data_rows]


def _metadata_match(metadata: dict[str, Any], *terms: str) -> Any:
    normalized_terms = [_norm_label(term) for term in terms]
    return next((value for key, value in metadata.items() if any(term in key for term in normalized_terms)), None)


def _staff_column(label: str) -> str | None:
    value = _norm_label(label).replace("/", " ")
    if any(term in value for term in ("professor", "profesor", "teacher", "lecturer", "instructor", "docent")):
        return "teacher"
    if any(term in value for term in ("credit", "crèdit", "creditos", "credits impart", "creditos impart")):
        return "credits"
    if any(term in value for term in ("idioma", "language", "llengua")):
        return "language"
    return None


def _is_staff_section(name: str) -> bool:
    value = _norm_label(name)
    staff = any(term in value for term in ("professorat", "profesorado", "teaching staff", "staff and", "teachers"))
    lang = any(term in value for term in ("idioma", "language", "llengua"))
    credit = any(term in value for term in ("credit", "crèdit", "creditos"))
    return staff and (lang or credit)


def _extract_udl_staff(sections: list[dict[str, Any]], filename: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    teaching_staff: list[dict[str, Any]] = []
    staff_section = None
    for section in sections:
        for block in section.get("blocks", []):
            if block.get("type") != "table":
                continue
            semantics = [_staff_column(header) for header in block.get("headers", [])]
            if "teacher" not in semantics or "language" not in semantics:
                continue
            if not (_is_staff_section(section["name"]) or "credits" in semantics):
                continue
            staff_section = section
            for row in block.get("rows", []):
                values = {kind: row[i] for i, kind in enumerate(semantics) if kind and i < len(row)}
                name = values.get("teacher", "").strip()
                if not name or _norm_label(name) in {"teacher", "professor a", "professor", "profesor a"}:
                    continue
                raw_language = values.get("language", "").strip()
                languages = _parse_language_cell(raw_language)
                source_ref = f"{filename} · section: {section['name']}"
                teaching_staff.append({"teacher": name, "credits_taught": values.get("credits") or None,
                    "language": raw_language or None, "original_language": raw_language or None,
                    "languages": languages, "language_codes": [item.get("code") for item in languages if item.get("code")],
                    "explicit_percentages": [item["percentage"] for item in languages if "percentage" in item],
                    "source_evidence": source_ref})
            if teaching_staff:
                break
        if teaching_staff:
            break
    ref = f"{filename} · section: {staff_section['name']}" if staff_section else ""
    return teaching_staff, _teaching_language_distribution(teaching_staff, ref)


def _udl_programmes(table: Any) -> list[dict[str, Any]]:
    headers, rows = _table_rows(table)
    normalized = [_norm_label(header) for header in headers]
    result = []
    for row in rows:
        record = {normalized[i]: (value or None) for i, value in enumerate(row) if i < len(normalized)}
        program = next((value for key, value in record.items() if any(term in key for term in ("grau/master", "degree", "titulacion", "programa", "program"))), None)
        if not program:
            continue
        year = next((value for key, value in record.items() if any(term in key for term in ("curs", "year", "curso"))), None)
        result.append({
            "programme": program,
            "academic_year": year,
            "status": next((value for key, value in record.items() if any(term in key for term in ("caracter", "type", "status"))), None),
            "modality": next((value for key, value in record.items() if any(term in key for term in ("modalitat", "modality", "modalidad"))), None),
            "state": next((value for key, value in record.items() if any(term in key for term in ("estat", "state", "estado"))), None),
        })
    return result


def _udl_activity_allocations(table: Any) -> list[dict[str, Any]]:
    headers, rows = _table_rows(table)
    normalized = [_norm_label(header) for header in headers]
    result = []
    for row in rows:
        record = {normalized[i]: (value or None) for i, value in enumerate(row) if i < len(normalized)}
        activity = next((value for key, value in record.items() if any(term in key for term in ("tipus d'activitat", "tipo de actividad", "activity type", "actividad"))), None)
        if not activity or _norm_label(activity) == "tipus d'activitat":
            continue
        credits = next((value for key, value in record.items() if "credit" in key and "group" not in key and "grup" not in key), None)
        groups = next((value for key, value in record.items() if any(term in key for term in ("grup", "group", "grupo"))), None)
        result.append({"activity": activity, "credits": credits, "groups": groups})
    return result


def _udl_timetable_block(block: dict[str, Any]) -> list[dict[str, Any]]:
    labels = [_norm_label(header).replace(":", "") for header in block.get("headers", [])]
    result = []
    for row in block.get("rows", []):
        values = {labels[i]: (value or None) for i, value in enumerate(row) if i < len(labels)}
        if not any(values.values()):
            continue
        def find(*names: str) -> str | None:
            return next((values[name] for name in names if values.get(name)), None)
        def find_matching(*terms: str) -> str | None:
            return next((value for label, value in values.items() if value and any(term in label for term in terms)), None)
        label_values = [value for label, value in values.items() if value and (
            any(term in label for term in ("dates", "setmanes", "semana", "week", "period", "fecha")) or
            any(term in label for term in ("descrip", "descripcion", "description", "activitat", "actividad")))]
        normalized_row_text = _norm_label(" ".join(label_values))
        summary_label = bool(re.search(r"\b(total|totals|totales|summary|resum|sumatori(?:a)?)\b", normalized_row_text))
        subtotal_label = bool(re.search(r"\b(sub[- ]?totals?|subtotales)\b", normalized_row_text))
        contact_activity = find("activitat presencial") or find_matching("contact activity", "presencial", "presencial activity")
        contact_hours = find("thp", "htp (2) (hores)", "htp hores") or find_matching("contact hours", "hours on-site", "horas presenciales", "horas de contacto")
        autonomous_activity = find("activitat treball autònom", "activitat treball autonom") or find_matching("autonomous activity", "independent work", "trabajo autonomo")
        autonomous_hours = find("thnp", "htnp (3) (hores)", "htnp hores") or find_matching("autonomous hours", "independent hours", "horas autonomas")
        group_value = find("grup") or find_matching("group", "grupo")
        group_hour_allocations: list[dict[str, Any]] = []
        group_names = {"GG": "Grup Gran", "GM": "Grup Mitjà", "GP": "Grup Petit"}
        group_hour_pattern = re.compile(r"(?<!\w)(GG|GM|GP)\s*(?:[:\-]\s*)?(\d+(?:[.,]\d+)?)\s*(?:h(?:ours?|ores?|oras?)?)?\.?(?!\w)", re.I)
        raw_hour_cells = (("contact_hours", contact_hours), ("autonomous_hours", autonomous_hours))
        for field, raw_hours in raw_hour_cells:
            if not raw_hours:
                continue
            inline_allocations = list(group_hour_pattern.finditer(raw_hours))
            if inline_allocations:
                for match in inline_allocations:
                    code = match.group(1).upper()
                    group_hour_allocations.append({"group_code": code, "group_name": group_names[code],
                        "activity_type": field, "hours": float(match.group(2).replace(",", ".")),
                        "raw_hours": match.group(0).strip(), "raw_cell": raw_hours})
        result.append({
            "period": find("dates (setmanes)", "dates setmanes") or find_matching("week", "setmana", "semana", "date"),
            "description": find("descripció", "descripcio", "descripció activitat", "descripcio activitat") or find_matching("description", "descripci", "descripcion"),
            "contact_activity": contact_activity,
            "contact_hours": contact_hours,
            "autonomous_activity": autonomous_activity,
            "autonomous_hours": autonomous_hours,
            "group": group_value,
            "group_hour_allocations": group_hour_allocations,
            "row_role": "subtotal" if subtotal_label else "total" if summary_label else "activity",
            "source_values": values,
        })
    return result


_UDL_COMPLEMENTARY_SECTION_NAMES = {
    "informacio complementaria de l'assignatura", "informacio complementaria de la assignatura",
    "informacion complementaria de la asignatura", "informacion complementaria del curso",
    "informacion adicional de la asignatura", "informacion adicional del curso",
    "additional course information", "course additional information",
    "complementary course information", "complementary information about the course",
}
_ABSENCE_CONTEXT = re.compile(r"\b(?:absence|absent|absenc\w*|inassist\w*|falta\w*|nonattendance)\b")
_ABSENCE_REASON = re.compile(
    r"\b(?:malalt\w*|enfermedad\w*|ill\w*|sick\w*|medical|medic\w*|certificat\w*|certificate\w*|"
    r"justific\w*|acredit\w*|circumstanc\w*|exceptional|extraordinar\w*|forca major|force majeure|"
    r"defuncio\w*|mort|bereavement|death|representacio\w*|mobilitat|movilidad|mobility|accident\w*|hospital\w*)\b")
_ALTERNATIVE_EXAM = re.compile(
    r"\b(?:avaluacio alternativa|evaluacion alternativa|alternative (?:exam(?:ination)?|assessment)|"
    r"examen alternativo|prueba alternativa)\b")


def _udl_complementary_section(sections: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((section for section in sections
                 if _norm_label(section.get("name", "")) in _UDL_COMPLEMENTARY_SECTION_NAMES), None)


def _udl_absence_justification(section: dict[str, Any] | None, source_ref: str | None,
                               max_chars: int = 1500) -> tuple[str | None, list[str]]:
    if not section:
        return None, []
    relevant_sentences: list[str] = []
    for block in section.get("blocks", []):
        if block.get("type") == "table":
            continue
        content = [block.get("text", ""), *(block.get("items") or [])]
        for paragraph in content:
            text = re.sub(r"\s+", " ", str(paragraph or "")).strip()
            if not text:
                continue
            for sentence in re.split(r"(?<=[.!?])\s+|\s*\n\s*", text):
                sentence = sentence.strip(" \t\r\n•-–")
                normalized_sentence = _norm_label(sentence)
                relevant = bool(_ALTERNATIVE_EXAM.search(normalized_sentence) or (
                    _ABSENCE_CONTEXT.search(normalized_sentence) and _ABSENCE_REASON.search(normalized_sentence)) or (
                    _ABSENCE_REASON.search(normalized_sentence) and re.search(r"\b(?:certificate|certificat|certificado|medical|medic)\b", normalized_sentence)))
                if sentence and relevant:
                    relevant_sentences.append(sentence)
    unique: list[str] = []
    seen: set[str] = set()
    for sentence in relevant_sentences:
        key = _norm_label(sentence)
        if key not in seen:
            seen.add(key)
            unique.append(sentence)
    bounded = " ".join(unique)[:max_chars].strip() or None
    return bounded, ([source_ref] if bounded and source_ref else [])


def _udl_section_blocks(content: Any) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for child in content.find_all(["p", "ul", "ol", "table"], recursive=True):
        if child.find_parent(["table", "ul", "ol"]) and child.name in {"p", "table", "ul", "ol"}:
            continue
        if child.name == "table":
            headers, rows = _table_rows(child)
            blocks.append({"type": "table", "headers": headers, "rows": rows})
        elif child.name in {"ul", "ol"}:
            items = [re.sub(r"\s+", " ", li.get_text(" ", strip=True)) for li in child.find_all("li", recursive=True) if not li.find("li")]
            if items:
                blocks.append({"type": "list", "ordered": child.name == "ol", "items": items})
        else:
            value = re.sub(r"\s+", " ", child.get_text(" ", strip=True))
            if value:
                blocks.append({"type": "paragraph", "text": value})
    if not blocks:
        value = re.sub(r"\s+", " ", content.get_text(" ", strip=True))
        if value:
            blocks.append({"type": "text", "text": value})
    return blocks


def _assessment_rows(section: dict[str, Any], source_ref: str | None = None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for block in section.get("blocks", []):
        if block.get("type") != "table":
            continue
        labels = [_norm_label(label) for label in block.get("headers", [])]
        for row in block.get("rows", []):
            values = {labels[i]: value for i, value in enumerate(row) if i < len(labels) and value}
            if not values or len(row) < 2:
                continue
            canonical = json.dumps({k: _norm_label(v) for k, v in values.items()}, ensure_ascii=False, sort_keys=True)
            if canonical in seen:
                continue
            seen.add(canonical)
            code = (values.get("acr.") or values.get("acr") or values.get("examen") or values.get("prova")
                    or next((value for key, value in values.items() if re.search(r"numero.*activitat|activity number", key)), None))
            assessment_type = values.get("tipus") or values.get("tipologia") or values.get("tipus activitat") or values.get("tipus d'activitat")
            description = (values.get("activitats d'avaluacio criteris") or values.get("activitats d'avaluacio")
                           or values.get("tipus activitat") or assessment_type or values.get("activitat") or code)
            if description and "=" in description and not code:
                continue
            raw_weighting = (values.get("%") or values.get("pes") or values.get("ponderacio")
                             or values.get("puntuacio") or values.get("puntuacio max") or values.get("puntuacio maxima"))
            explicit_weight = raw_weighting if raw_weighting and re.fullmatch(r"\s*\d+(?:[.,]\d+)?\s*%\s*", raw_weighting) else None
            points_match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(?:points?|punts?|pts?)\s*", str(raw_weighting or ""), re.I)
            items.append({
                # Keep the legacy activity field as the source's row identifier;
                # the human-readable label is preserved separately for scoring.
                "activity": code or description,
                "activity_code": code,
                "assessment_name": description,
                "assessment_type": assessment_type,
                "weighting": explicit_weight,
                "weighting_raw": raw_weighting,
                "weighting_unit": "percent" if explicit_weight else "points" if points_match else None,
                "points_value": float(points_match.group(1).replace(",", ".")) if points_match else None,
                "weight_source_label": next((key for key in ("%", "pes", "ponderacio", "puntuacio") if values.get(key) == raw_weighting), None),
                "status": values.get("o/v (1)") or values.get("caràcter") or values.get("caracter"),
                "individual_or_group": values.get("i/g (2)") or next((value for key, value in values.items() if re.search(r"i\s*/\s*g", key)), None),
                "date": values.get("dates") or values.get("data / període (orientatiu)") or values.get("data / periode (orientatiu)"),
                "minimum_score": values.get("nota mínima") or values.get("nota minima"),
                "conditions": values.get("observacions") or values.get("criteris") or values.get("criteris d'avaluació") or values.get("criteris d'avaluacio"),
                "source_values": values,
                "source_refs": [source_ref] if source_ref else [],
            })
    return items


def parse_udl_html(data: bytes | str, filename: str = "course.html") -> dict[str, Any] | None:
    """Parse the shared UdL guide structure into normalized, auditable course fields."""
    soup = BeautifulSoup(data if isinstance(data, bytes) else (data or ""), "html.parser")
    main = soup.select_one("main#main")
    if main is None or not main.select_one(".guia-info"):
        return None
    for tag in main.find_all(["script", "style", "noscript", "nav", "footer", "svg", "form"]):
        tag.decompose()

    metadata: dict[str, str] = {}
    meta_rows: dict[str, Any] = {}
    for row in main.select(".guia-info__row"):
        label, value = row.find("dt"), row.find("dd")
        if not label or not value:
            continue
        key = _norm_label(label.get_text(" ", strip=True))
        meta_rows[key] = value
        if key not in {"caràcter", "tipus d'activitat, crèdits i grups"}:
            metadata[key] = re.sub(r"\s+", " ", value.get_text(" ", strip=True))

    programme_table = next((value.find("table") for key, value in meta_rows.items() if any(term in key for term in ("caracter", "character", "course type")) and value.find("table")), None)
    activity_table = next((value.find("table") for key, value in meta_rows.items() if any(term in key for term in ("activitat", "actividad", "activity")) and "credit" in key and value.find("table")), None)
    degree_programmes = _udl_programmes(programme_table) if programme_table else []
    activity_distribution = _udl_activity_allocations(activity_table) if activity_table else []

    sequence = main.find_all(class_=["section-title", "section-content"])
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for item in sequence:
        classes = item.get("class", [])
        if "section-title" in classes:
            if current:
                sections.append(current)
            current = {"name": re.sub(r"\s+", " ", item.get_text(" ", strip=True)), "blocks": []}
        elif "section-content" in classes and current is not None:
            current["blocks"] = _udl_section_blocks(item)
            current["text"] = re.sub(r"\s+", " ", item.get_text(" ", strip=True))
            sections.append(current)
            current = None
    if current:
        sections.append(current)

    teaching_staff, teaching_language_distribution = _extract_udl_staff(sections, filename)

    timetable_section = next((s for s in sections if any(term in _norm_label(s["name"]) for term in ("pla de desenvolupament de l'assignatura", "plan de desarrollo de la asignatura", "course development plan", "course programme"))), None)
    timetable_activities = []
    if timetable_section:
        # The structured blocks already preserve all cells. Normalize the supported schedule variants.
        for block in timetable_section["blocks"]:
            if block.get("type") == "table":
                timetable_activities.extend(_udl_timetable_block(block))
    # Keep the source rows intact, but calculate from deduplicated rows. A
    # documented TOTAL/SUMMARY row is authoritative and must not be added to
    # its detailed rows. Subtotals and repeated rows are excluded from fallback.
    timetable_section_ref = (f"{filename} · section: {timetable_section['name']}"
                              if timetable_section else None)
    def numeric_hours(value: Any) -> float | None:
        match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(?:h(?:ours?|ores?|oras?)?\.?\s*)?", str(value or ""), re.I)
        return float(match.group(1).replace(",", ".")) if match else None
    unique_timetable_rows: list[dict[str, Any]] = []
    timetable_seen: set[str] = set()
    for row in timetable_activities:
        key = json.dumps(row.get("source_values", row), ensure_ascii=False, sort_keys=True)
        if key not in timetable_seen:
            timetable_seen.add(key)
            unique_timetable_rows.append(row)
    total_rows = [row for row in unique_timetable_rows if row.get("row_role") == "total"]
    workload_evidence: list[dict[str, Any]] = []
    expected_student_hours = None
    non_applicable_markers = {"n/a", "na", "not applicable", "no aplica", "no aplicable", "no corresponde",
                              "no procede", "not required", "not applicable to this course", "—", "–", "-"}
    def explicitly_not_applicable(value: Any) -> bool:
        return _norm_label(str(value or "")) in non_applicable_markers

    if len(total_rows) > 1:
        workload_evidence.append({"method": "ambiguous multiple timetable total rows; no total calculated",
                                  "source_ref": timetable_section_ref,
                                  "candidate_total_rows": [row.get("source_values") for row in total_rows],
                                  "subtotal_rows_excluded": [row.get("source_values") for row in unique_timetable_rows
                                                             if row.get("row_role") == "subtotal"]})
    elif len(total_rows) == 1:
        selected_total = total_rows[0]
        hour_pairs = (("contact_hours", "contact_activity"), ("autonomous_hours", "autonomous_activity"))
        total_values: list[float] = []
        invalid_total_cells: list[dict[str, Any]] = []
        missing_total_cells: list[dict[str, Any]] = []
        for hour_field, activity_field in hour_pairs:
            raw = selected_total.get(hour_field)
            parsed = numeric_hours(raw)
            activity_value = selected_total.get(activity_field)
            if parsed is not None:
                total_values.append(parsed)
            elif raw not in (None, "") and not explicitly_not_applicable(raw):
                invalid_total_cells.append({"field": hour_field, "value": raw})
            elif explicitly_not_applicable(raw):
                continue
            elif explicitly_not_applicable(activity_value):
                # An explicit N/A in the paired activity cell establishes that
                # the blank hour cell is inapplicable, rather than zero.
                continue
            else:
                missing_total_cells.append({"field": hour_field, "activity": activity_value})
        if total_values and not invalid_total_cells and not missing_total_cells:
            expected_student_hours = sum(total_values)
            workload_evidence.append({"method": "explicit timetable total row", "source_ref": timetable_section_ref,
                                      "source_row": selected_total.get("source_values"),
                                      "hours": expected_student_hours})
        else:
            workload_evidence.append({"method": "incomplete explicit timetable total row; no total calculated",
                                      "source_ref": timetable_section_ref,
                                      "source_row": selected_total.get("source_values"),
                                      "invalid_hour_cells": invalid_total_cells,
                                      "missing_hour_cells": missing_total_cells,
                                      "reason": "Every workload category in the explicit total row must be numeric or explicitly marked not applicable."})
    else:
        hour_values = []
        invalid_hour_cells = []
        missing_hour_cells = []
        group_specific_rows = []
        for activity in unique_timetable_rows:
            if activity.get("row_role") != "activity":
                continue
            if activity.get("group_hour_allocations"):
                group_specific_rows.append({"source_row": activity.get("source_values"),
                                           "allocations": activity["group_hour_allocations"]})
            row_hours = [numeric_hours(activity.get(field)) for field in ("contact_hours", "autonomous_hours")]
            for activity_field, field, parsed in zip(
                    ("contact_activity", "autonomous_activity"),
                    ("contact_hours", "autonomous_hours"), row_hours):
                raw = activity.get(field)
                if parsed is None and explicitly_not_applicable(raw):
                    continue
                elif raw not in (None, "") and parsed is None:
                    invalid_hour_cells.append({"field": field, "value": raw,
                                               "activity": activity.get(activity_field),
                                               "source_row": activity.get("source_values")})
                elif parsed is None and explicitly_not_applicable(activity.get(activity_field)):
                    continue
                elif parsed is None and activity.get(activity_field) not in (None, "") and not explicitly_not_applicable(activity.get(activity_field)):
                    missing_hour_cells.append({"field": field, "activity": activity.get(activity_field),
                                               "source_row": activity.get("source_values")})
            hour_values.extend(value for value in row_hours if value is not None)
        if group_specific_rows:
            workload_evidence.append({"method": "group-specific hour allocations; individual total cannot be established",
                                      "source_ref": timetable_section_ref,
                                      "group_specific_rows": group_specific_rows,
                                      "reason": "GG, GM and GP hour values describe differently sized student groups; the guide does not establish which groups one student must attend."})
        elif hour_values and not invalid_hour_cells and not missing_hour_cells:
            expected_student_hours = sum(hour_values)
            workload_evidence.append({"method": "sum of explicit activity-row hour cells",
                                      "source_ref": timetable_section_ref,
                                      "source_rows": [row.get("source_values") for row in unique_timetable_rows
                                                      if row.get("row_role") == "activity"],
                                      "hours": expected_student_hours})
        elif invalid_hour_cells or missing_hour_cells:
            workload_evidence.append({"method": "incomplete activity-row hour cells; no total calculated",
                                      "source_ref": timetable_section_ref,
                                      "invalid_hour_cells": invalid_hour_cells,
                                      "missing_hour_cells": missing_hour_cells,
                                      "reason": "Every documented activity category must have numeric hours or be explicitly marked not applicable."})

    assessment_section = next((s for s in sections if any(term in _norm_label(s["name"]) for term in ("sistema d'avaluacio", "sistema de evaluacion", "assessment system", "assessment"))), None)
    assessment_ref = f"{filename} · section: {assessment_section['name']}" if assessment_section else None
    assessment_activities = _assessment_rows(assessment_section, assessment_ref) if assessment_section else []
    # UdL pages sometimes repeat an exam in parallel assessment tables. Keep one
    # course-level activity, and retain every distinct representation as evidence.
    unique_assessments: dict[str, dict[str, Any]] = {}
    for activity in assessment_activities:
        label = activity.get("activity_code") or activity.get("activity")
        if not label:
            continue
        code = re.fullmatch(r"(?:EX|PROVA|EXAMEN)\s*\d+", label.strip(), re.I)
        # Only consolidate repeated coded examinations. Descriptive rows with the
        # same title may be separate assessment parts with different pass conditions.
        key = _norm_label(label) if code else json.dumps(activity.get("source_values", {}), ensure_ascii=False, sort_keys=True)
        if key not in unique_assessments:
            unique_assessments[key] = {**activity, "representations": [activity["source_values"]]}
            continue
        saved = unique_assessments[key]
        saved["representations"].append(activity["source_values"])
        if len(str(activity.get("assessment_name") or "")) > len(str(saved.get("assessment_name") or "")):
            saved["assessment_name"] = activity["assessment_name"]
        for field in ("activity_code", "assessment_name", "assessment_type", "weighting", "weighting_raw", "status", "individual_or_group", "date", "minimum_score", "conditions"):
            if not saved.get(field) and activity.get(field):
                saved[field] = activity[field]
        saved["source_refs"] = list(dict.fromkeys(saved.get("source_refs", []) + activity.get("source_refs", [])))
    assessment_activities = list(unique_assessments.values())
    # Expose the UdL assessment rows in the same normalized shape used by
    # MENDELU, while retaining the original activity records and their points.
    assessment_components = []
    for activity in assessment_activities:
        raw_weight = activity.get("weighting")
        match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*%\s*", str(raw_weight or ""))
        points_value = activity.get("points_value")
        assessment_components.append({
            "activity_code": activity.get("activity_code"),
            "label": activity.get("assessment_name") or activity.get("activity") or activity.get("activity_code"),
            "description": activity.get("assessment_name") or activity.get("activity") or None,
            "assessment_type": activity.get("assessment_type"),
            "weight_percent": float(match.group(1).replace(",", ".")) if match else None,
            "points_value": points_value,
            "weighting_unit": activity.get("weighting_unit"),
            "weight_source_label": activity.get("weight_source_label"),
            "minimum_score": activity.get("minimum_score"),
            "individual_or_group": activity.get("individual_or_group"),
            "status": activity.get("status"),
            "date": activity.get("date"),
            "conditions": activity.get("conditions"),
            "source_refs": list(activity.get("source_refs") or ([assessment_ref] if assessment_ref else [])),
            "source_values": activity.get("source_values"),
            "reviewed_by_student": False,
        })
    topics_section = next((s for s in sections if any(term in _norm_label(s["name"]) for term in ("continguts fonamentals", "contenidos fundamentales", "fundamental contents", "course contents", "course content", "course topics", "subject contents", "contenido de la asignatura", "contents of the course"))), None)
    subject_topics: list[str] = []
    topic_groups: list[dict[str, Any]] = []
    if topics_section:
        topic_ref = f"{filename} · section: {topics_section['name']}"
        current_group: dict[str, Any] | None = None
        for block in topics_section.get("blocks", []):
            values = []
            if block.get("type") in {"paragraph", "text"} and block.get("text"):
                values = [block["text"]]
            elif block.get("type") == "list":
                values = list(block.get("items", []))
            elif block.get("type") == "table":
                values = ["; ".join(row) for row in block.get("rows", []) if any(row)]
            for raw_value in values:
                value = re.sub(r"\s+", " ", str(raw_value)).strip()
                if not value or _norm_label(value).startswith(("el contingut del curs es el seguent", "the course content is", "course contents:")):
                    continue
                heading = re.match(r"^\s*\d+[.)]\s*(.+?)\s*$", value)
                if heading:
                    title = heading.group(1).strip()
                    current_group = {"title": title, "subtopics": [], "source_ref": topic_ref}
                    topic_groups.append(current_group)
                    if title not in subject_topics:
                        subject_topics.append(title)
                elif current_group is not None:
                    if value not in current_group["subtopics"]:
                        current_group["subtopics"].append(value)
                    if value not in subject_topics:
                        subject_topics.append(value)
                else:
                    # Retain unnumbered content as a course topic, without manufacturing a parent.
                    if value not in subject_topics:
                        subject_topics.append(value)

    # Objectives attached to assessment activities are source-grounded skills,
    # not formal course learning outcomes. Keep their activity association.
    assessment_objectives: list[dict[str, Any]] = []
    if assessment_section:
        active_activity: dict[str, Any] | None = None
        collecting_objectives = False
        for block in assessment_section.get("blocks", []):
            value = str(block.get("text") or "").strip() if block.get("type") in {"paragraph", "text"} else ""
            activity_match = re.match(r"^Activitat\s+(.+?)\s+([A-Z]{1,5}\d*)$", value, re.I)
            if activity_match:
                if active_activity and active_activity.get("objectives"):
                    assessment_objectives.append(active_activity)
                active_activity = {"activity_label": activity_match.group(1).strip(),
                                   "activity_code": activity_match.group(2).upper(), "objectives": [],
                                   "source_refs": [assessment_ref] if assessment_ref else []}
                collecting_objectives = False
                continue
            if active_activity is None:
                continue
            if value and _norm_label(value) in {"objectius", "objectives", "objectives of the activity"}:
                collecting_objectives = True
                continue
            if value and collecting_objectives:
                # Stop when a new detail field begins; activity headings are handled above.
                if re.match(r"^(avaluacio|assessment|setmana|week|percentatge|percentage|realitzacio|realisation|caracter)", _norm_label(value)):
                    continue
                if value not in active_activity["objectives"]:
                    active_activity["objectives"].append(value)
            elif block.get("type") == "list" and collecting_objectives:
                for objective in block.get("items", []):
                    objective = str(objective).strip()
                    if objective and objective not in active_activity["objectives"]:
                        active_activity["objectives"].append(objective)
                # Activity objectives are documented as a single list after
                # their label; following policy text belongs to other sections.
                collecting_objectives = False
        if active_activity and active_activity.get("objectives"):
            assessment_objectives.append(active_activity)

    overview_section = next((s for s in sections if any(term in _norm_label(s["name"]) for term in (
        "informacio general de l'assignatura", "course overview", "general course information", "course description", "descripcio de l'assignatura"))), None)
    description_parts: list[str] = []
    if overview_section:
        for block in overview_section.get("blocks", []):
            if block.get("type") in {"paragraph", "text"} and block.get("text"):
                description_parts.append(str(block["text"]).strip())
            elif block.get("type") == "list":
                description_parts.extend(str(item).strip() for item in block.get("items", []) if str(item).strip())
    course_description = " ".join(description_parts).strip() or None
    competencies_section = next((s for s in sections if any(term in _norm_label(s["name"]) for term in ("competencies", "competencias", "competencia"))), None)
    programme_competencies = []
    if competencies_section:
        for block in competencies_section.get("blocks", []):
            if block.get("type") in {"paragraph", "text"} and block.get("text"):
                programme_competencies.append(block["text"])
            elif block.get("type") == "list":
                programme_competencies.extend(block.get("items", []))
    course_name = _metadata_match(metadata, "denominació", "denominacion", "course title", "course name", "nombre de la asignatura", "nombre asignatura", "nom de l'assignatura")
    code = _metadata_match(metadata, "codi", "course code", "código", "codigo", "code")
    ects_value = _metadata_match(metadata, "crèdits ects", "créditos ects", "credits ects", "ects credits")
    ects_warning = None
    try:
        authoritative_ects = float(ects_value.replace(",", ".")) if ects_value else None
    except ValueError:
        authoritative_ects = None
    if authoritative_ects is not None and not 0 <= authoritative_ects <= 60:
        ects_warning = f"The source explicitly labels {ects_value} as ECTS, but it is outside the allowed 0–60 range. Confirm the value before using it."
        authoritative_ects = None

    # Keep actual section names, structured blocks, and citations. No CSS/JS is passed on to Gemini.
    refs = [f"{filename} · UdL metadata: {k}" for k in metadata]
    for section in sections:
        refs.append(f"{filename} · section: {section['name']}")
    rendered = [f"UdL course guide: {course_name or filename}"]
    rendered.extend(f"Metadata — {k}: {v}" for k, v in metadata.items())
    for programme in degree_programmes:
        rendered.append("Degree programme — " + "; ".join(f"{k}: {v}" for k, v in programme.items() if v))
    for allocation in activity_distribution:
        rendered.append("Activity allocation — " + "; ".join(f"{k}: {v}" for k, v in allocation.items() if v))
    for section in sections:
        rendered.append(f"\n## {section['name']}")
        for block in section["blocks"]:
            if block["type"] == "table":
                rendered.append("Table columns: " + " | ".join(block.get("headers", [])))
                for row in block.get("rows", []):
                    rendered.append("Table row: " + " | ".join(row))
            elif block["type"] == "list":
                rendered.extend("- " + value for value in block["items"])
            else:
                rendered.append(block.get("text", ""))
    detail = main.select_one(".guia-detail")
    academic_year = re.sub(r"\s+", " ", detail.get_text(" ", strip=True)) if detail else None
    complementary = _udl_complementary_section(sections)
    complementary_ref = (f"{filename} · section: {complementary['name']}" if complementary else None)
    absence_justification, absence_justification_refs = _udl_absence_justification(complementary, complementary_ref)

    return {
        "course_code": code,
        "academic_year": academic_year,
        "name": course_name,
        "semester": _metadata_match(metadata, "semestre d'impartició", "semestre", "semester", "term"),
        "ects": authoritative_ects,
        "source_ects_raw": ects_value if ects_warning else None,
        "ects_warning": ects_warning,
        "department": _metadata_match(metadata, "departament", "department", "departamento"),
        "coordinator": _metadata_match(metadata, "coordinació", "coordinacion", "coordinator"),
        "degree_programmes": degree_programmes,
        "activity_distribution": activity_distribution,
        "teaching_staff": teaching_staff,
        "teaching_language_distribution": teaching_language_distribution,
        "teaching_language": (teaching_language_distribution["languages"][0]["name"] if teaching_language_distribution["is_complete"] and len(teaching_language_distribution["languages"]) == 1 else None),
        "timetable_activities": timetable_activities,
        "course_sections": sections,
        "description": course_description,
        "assessment_activities": assessment_activities,
        "assessment_components": assessment_components,
        "assessment_objectives": assessment_objectives,
        "assessment_objectives_source_refs": list(dict.fromkeys(ref for group in assessment_objectives for ref in (group.get("source_refs") or []))),
        "topics": list(dict.fromkeys(subject_topics)),
        "topics_source_refs": ([f"{filename} · section: {topics_section['name']}"] if topics_section else []),
        "topic_groups": topic_groups,
        "programme_competencies": programme_competencies,
        "programme_competencies_source_refs": ([f"{filename} · section: {competencies_section['name']}"] if competencies_section else []),
        "learning_outcomes": [],
        "expected_student_hours": expected_student_hours,
        "expected_student_hours_evidence": workload_evidence,
        "workload_hours_scope": "timetabled contact and autonomous activity hours" if expected_student_hours is not None else None,
        "workload_description": f"{expected_student_hours:g} hours from the UdL timetable" if expected_student_hours is not None else None,
        "absence_justification_requirements": absence_justification,
        "absence_justification_source_refs": absence_justification_refs,
        "source_refs": list(dict.fromkeys(refs)),
        "extraction_text": "\n".join(part for part in rendered if part),
        "source_specific_parser": "UdL teaching guide",
    }


def _clean_html(html: str, filename: str = "pasted.html") -> tuple[str, list[str]]:
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup.find_all(["script", "style", "noscript", "nav", "footer", "svg", "form"]):
        tag.decompose()
    for tag in soup.find_all(True):
        role = str(tag.get("role", "")).lower()
        ident = " ".join([str(tag.get("id", "")), " ".join(tag.get("class", []))]).lower()
        if role in {"navigation", "contentinfo"} or re.search(r"\b(cookie|breadcrumb|navigation|site-footer|menu)\b", ident):
            tag.decompose()
    body = soup.body or soup
    items: list[str] = []
    refs: list[str] = []
    heading = "Document"
    table_index = 0
    for tag in body.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table"]):
        if tag.find_parent(["script", "style", "nav", "footer"]):
            continue
        if tag.name and re.fullmatch(r"h[1-6]", tag.name):
            heading = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)) or heading
            ref = f"{filename} · heading: {heading}"
            items.append(f"[Source: {ref}]\n{heading}")
            refs.append(ref)
        elif tag.name == "table":
            table_index += 1
            caption = tag.find("caption")
            table_name = re.sub(r"\s+", " ", caption.get_text(" ", strip=True)) if caption else f"Table {table_index}"
            rows = tag.find_all("tr")
            if not rows:
                continue
            own_rows = [row for row in rows if row.find_parent("table") is tag]
            if not own_rows:
                continue
            first = own_rows[0]
            headers = [re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in first.find_all(["th", "td"], recursive=False)]
            if not any(headers):
                continue
            rendered = [f"[{filename} · section: {heading} · {table_name}]"]
            # MENDELU metadata tables are pairs of td cells (label/value), not
            # header tables. Render them as label:value and retain nested table
            # contents only at their outermost table to avoid repeated topics.
            pair_table = len(headers) == 2 and not first.find("th", recursive=False) and (
                any(len([c for c in row.find_all(["th", "td"], recursive=False)]) == 2 and
                    _norm_label(row.find(["th", "td"], recursive=False).get_text(" ", strip=True).rstrip(":")) in {"course code", "course title in english", "semester", "mode of completion and number of credits", "mode of delivery for our mobility students abroad", "type of teaching method", "total"}
                    for row in own_rows)
            )
            if pair_table:
                for row in own_rows:
                    cells = [re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)]
                    if len(cells) >= 2 and any(cells):
                        rendered.append(f"{cells[0].rstrip(':')}: {cells[1]}")
                items.append("\n".join(rendered))
                refs.append(f"{filename} · section: {heading} · {table_name}")
                continue
            data_rows = own_rows[1:] if first.find("th", recursive=False) else own_rows
            for row_i, row in enumerate(data_rows, 1):
                cells = [re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)]
                if cells and any(cells):
                    pairs = [f"{headers[i] if i < len(headers) and headers[i] else f'Column {i+1}'}: {value}" for i, value in enumerate(cells) if value]
                    rendered.append(f"Row {row_i}: " + "; ".join(pairs))
            items.append("\n".join(rendered))
            refs.append(f"{filename} · section: {heading} · {table_name}")
        elif tag.name == "li":
            if tag.find("li"):
                continue
            value = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
            if value:
                ref = f"{filename} · section: {heading} · list item {len(refs)+1}"
                items.append(f"[Source: {ref}]\n- {value}")
                refs.append(ref)
        elif tag.name == "p":
            if tag.find_parent(["table", "li"]):
                continue
            value = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
            if value:
                ref = f"{filename} · section: {heading} · paragraph {len(refs)+1}"
                items.append(f"[Source: {ref}]\n{value}")
                refs.append(ref)
    if not items:
        text = soup.get_text("\n", strip=True)
        if text:
            refs.append(f"{filename} · document text")
            items.append(f"[Source: {refs[-1]}]\n{text}")
    # Nested MENDELU tables can surface the same row at multiple levels. Remove
    # only exact repeated content lines, retaining each unique topic/subtopic and
    # all source-reference headings.
    seen_content: set[str] = set()
    deduped_items: list[str] = []
    for item in items:
        kept_lines = []
        for line in item.splitlines():
            if line.startswith("[") and " · " in line:
                kept_lines.append(line)
                continue
            canonical = re.sub(r"^Row \d+:\s*", "", line.strip(), flags=re.I)
            canonical = re.sub(r"\s+", " ", canonical).casefold()
            if canonical and canonical in seen_content:
                continue
            if canonical:
                seen_content.add(canonical)
            kept_lines.append(line)
        if kept_lines:
            deduped_items.append("\n".join(kept_lines))
    return "\n\n".join(deduped_items), refs


def parse_mendelu_html(data: bytes | str, filename: str = "course.html") -> dict[str, Any] | None:
    """Extract MENDELU mobility-syllabus fields without confusing credits and hours."""
    soup = BeautifulSoup(data if isinstance(data, bytes) else (data or ""), "html.parser")
    for tag in soup.find_all(["script", "style", "noscript", "nav", "footer", "svg", "form"]):
        tag.decompose()
    metadata: dict[str, str] = {}
    metadata_refs: dict[str, str] = {}
    workload_rows: list[list[str]] = []
    for table in soup.find_all("table"):
        rows = [tr for tr in table.find_all("tr") if tr.find_parent("table") is table]
        values = [[re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)] for row in rows]
        for row in values:
            if len(row) >= 2:
                label = _norm_label(row[0].rstrip(":"))
                if label in {"course code", "course title in english", "semester", "mode of completion and number of credits", "mode of delivery for our mobility students abroad", "level of course"}:
                    metadata[label] = row[1]
                    metadata_refs[label] = f"{filename} · MENDELU course information"
        if values and len(values[0]) >= 2 and _norm_label(values[0][0]) == "type of teaching method" and _norm_label(values[0][1]) == "daily attendance":
            workload_rows = values[1:]
    if "course title in english" not in metadata or "mode of completion and number of credits" not in metadata:
        return None

    credits_text = metadata["mode of completion and number of credits"]
    credit_match = re.search(r"(\d+(?:[.,]\d+)?)\s*credits?\b", credits_text, re.I)
    raw_ects = credit_match.group(1) if credit_match else None
    ects = float(raw_ects.replace(",", ".")) if raw_ects else None
    ects_warning = None
    if ects is not None and not 0 <= ects <= 60:
        ects_warning = f"The source's course-credit field contains {raw_ects}, outside the allowed 0–60 range. Confirm the value before using it."
        ects = None

    total_hours = None
    for row in workload_rows:
        if len(row) >= 2 and _norm_label(row[0]) == "total":
            hour_match = re.search(r"(\d+(?:[.,]\d+)?)\s*h\b", row[1], re.I)
            if hour_match:
                total_hours = float(hour_match.group(1).replace(",", "."))
            break

    mobility_text = metadata.get("mode of delivery for our mobility students abroad", "").strip()
    mobility_norm = _norm_label(mobility_text)
    conditional_mobility = bool(re.search(
        r"\bonly if\b|\bin advance\b|\bdiscuss(?:ed|ion)\b|\bask (?:the )?(?:course )?(?:supervisor|teacher|lecturer)\b|\baccording to (?:the )?lecturer\b|\bin this case\b|\bconditions? of study\b",
        mobility_norm, re.I))
    if "cannot be taken" in mobility_norm or "not possible" in mobility_norm or "cannot enroll" in mobility_norm:
        mobility_status = "Cannot be taken during mobility"
    elif "not recommended" in mobility_norm:
        mobility_status = "Not recommended"
    elif mobility_norm and mobility_norm not in {"-- item not defined --", "item not defined"} and any(
            term in mobility_norm for term in ("available", "can be taken", "can be studied", "can enroll", "may enroll", "can enrol")):
        mobility_status = "Available with conditions" if conditional_mobility else "Available"
    else:
        mobility_status = "Unknown"

    def labelled_row_content(label_patterns: tuple[str, ...]) -> tuple[str | None, str | None]:
        for row in soup.find_all("tr"):
            cells = row.find_all(["th", "td"], recursive=False)
            if not cells:
                continue
            label_text = re.sub(r"\s+", " ", cells[0].get_text(" ", strip=True)).rstrip(":")
            label_norm = _norm_label(label_text)
            if not any(re.fullmatch(pattern, label_norm) for pattern in label_patterns):
                continue
            following = row.find_next_sibling("tr")
            if following is None:
                continue
            value_cells = following.find_all(["th", "td"], recursive=False)
            if not value_cells:
                continue
            value_text = re.sub(r"\s+", " ", " ".join(cell.get_text(" ", strip=True) for cell in value_cells)).strip()
            if value_text:
                return value_text, f"{filename} · {label_text}"
        return None, None

    course_aim, course_aim_ref = labelled_row_content((
        r"aim of the course and learning outcomes", r"aim of the course", r"course aim", r"objectives of the course"))
    explicit_description, description_ref = labelled_row_content((
        r"course description", r"course annotation", r"description of the course"))
    course_content_text, course_content_ref = labelled_row_content((r"course content", r"course contents", r"content of the course"))
    content_absent_in_language = bool(course_content_text and re.search(
        r"content of the course has not been saved in this language version|not available in this language version",
        course_content_text, re.I))
    # Only a separately labelled outcomes field is formal outcome evidence.
    outcomes_text, outcomes_ref = labelled_row_content((
        r"learning outcomes", r"course learning outcomes", r"expected learning outcomes"))
    explicit_learning_outcomes: list[str] = []
    if outcomes_text:
        # A labelled list is a safe structure; a plain paragraph is retained as
        # an outcome statement only when its source label explicitly says so.
        explicit_learning_outcomes = [item.strip() for item in re.split(r"\s*(?:;|\n)\s*", outcomes_text) if item.strip()]

    text, refs = _clean_html(str(soup), filename)
    for source_ref in (course_aim_ref, description_ref, course_content_ref, outcomes_ref):
        if source_ref and source_ref not in refs:
            refs.append(source_ref)
    # These conditions live in nested syllabus tables which the generic table
    # renderer cannot represent reliably. Read the readable document text and
    # retain the source wording alongside the normalized fields.
    plain_text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    assessment_components: list[dict[str, Any]] = []
    assessment_ref = f"{filename} · Assessment criteria ratio"
    for table in soup.find_all("table"):
        rows = [[re.sub(r"\s+", " ", cell.get_text(" ", strip=True))
                 for cell in row.find_all(["th", "td"], recursive=False)]
                for row in table.find_all("tr") if row.find_parent("table") is table]
        if not rows or len(rows[0]) < 2 or _norm_label(rows[0][0].rstrip(":")) != "requirement type":
            continue
        for row in rows[1:]:
            nonempty = [cell.strip() for cell in row if cell and cell.strip()]
            if len(nonempty) < 2 or _norm_label(nonempty[0]) == "total":
                continue
            # Some MENDELU versions use a two-column header but the body has
            # a colspan label plus the percentage in the final cell. Do not
            # assume the percentage always lives at row[1].
            percentage_index = next((idx for idx in range(len(row) - 1, -1, -1)
                                     if re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*%\s*", row[idx].replace("\u00a0", " "))), None)
            if percentage_index is None:
                continue
            percentage = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*%\s*", row[percentage_index].replace("\u00a0", " "))
            label = " ".join(cell.strip() for cell in row[:percentage_index] if cell and cell.strip())
            if not label or _norm_label(label) == "total":
                continue
            label_norm = _norm_label(label)
            assessment_type = ("Project" if re.search(r"project|submission|paper", label_norm) else
                               "Participation" if "participation" in label_norm else
                               "Examination" if re.search(r"test|exam", label_norm) else "Assessment")
            assessment_components.append({
                "activity_code": None, "label": label, "description": label,
                "assessment_type": assessment_type,
                "weight_percent": float(percentage.group(1).replace(",", ".")),
                "weight_raw": row[percentage_index], "weight_source_label": "Assessment criteria ratio",
                "source_refs": [assessment_ref],
            })
        if assessment_components:
            break
    if assessment_components and assessment_ref not in refs:
        refs.append(assessment_ref)
    # Extract minimum-pass rules only when the percentage/point value is
    # syntactically tied to a pass requirement. First remove the dedicated grade
    # weighting table: its 20/40/100% values are final-grade shares, not minimums.
    pass_text = re.sub(r"Assessment criteria ratio\s*:.*?(?=Recomended reading|Recommended reading|$)",
                       " ", plain_text, flags=re.I)
    minimum_pass_requirements: list[dict[str, Any]] = []
    seen_pass_requirements: set[tuple[Any, ...]] = set()

    def requirement_excerpt(text: str, start: int, end: int) -> str:
        """Keep the precise source sentence/list item supporting a pass threshold."""
        left_candidates = [match.end() for pattern in (r"[.!?;]\s*", r"\s[-–]\s")
                           for match in re.finditer(pattern, text[:start])]
        left = max(left_candidates, default=0)
        right_candidates = [match.start() + (0 if match.group(0).lstrip().startswith(("-", "–")) else 0)
                            for pattern in (r"[.!?;]", r"\s[-–]\s", r"\s+Other rated activities\s*:")
                            for match in re.finditer(pattern, text[end:], re.I)]
        right = end + min(right_candidates) if right_candidates else len(text)
        excerpt = re.sub(r"\s+", " ", text[left:right]).strip(" -–:;")
        return excerpt or re.sub(r"\s+", " ", text[max(0, start - 60):min(len(text), end + 60)]).strip()

    def add_pass_requirement(label: str, percent: float | None, points: float | None,
                             available: float | None, context: str) -> None:
        clean_context = re.sub(r"\s+", " ", context).strip()
        # Distinct project/block requirements may share the same percentage.
        # Include the source excerpt in the identity rather than collapsing them.
        signature = (label, percent, points, available, _norm_label(clean_context))
        if signature in seen_pass_requirements:
            return
        minimum_pass_requirements.append({"label": label, "minimum_percent": percent,
            "minimum_points": points, "points_available": available,
            "conditions": clean_context,
            "source_refs": [f"{filename} · assessment requirements"]})
        seen_pass_requirements.add(signature)

    def pass_label(context: str) -> str:
        matches = [(match.start(), label) for pattern, label in (
            (r"mid[- ]?term", "Midterm test"), (r"seminar", "Seminar tests"),
            (r"final", "Final examination"), (r"\bblocks?\b", "Assessment blocks"),
            (r"project", "Project")) for match in re.finditer(pattern, context, re.I)]
        return max(matches, default=(0, "Assessment requirement"), key=lambda item: item[0])[1]

    academic_requirement_context = r"\b(?:exam|examination|test|tests|seminar|midterm|mid-term|credit|course|block|blocks|project|assessment)\b"
    # Percentage is accepted only when immediately connected to language such
    # as "at least 60%", "minimum 60%", "60% required" or "60% success rate required".
    percent_patterns = (
        r"(?:at least|minimum(?: of)?|must be at least)\s*(\d+(?:[.,]\d+)?)\s*%",
        r"(\d+(?:[.,]\d+)?)\s*%\s*(?:correct|success rate)?\s*(?:is\s+)?(?:required|needed|mandatory|as the minimum)",
        r"(\d+(?:[.,]\d+)?)\s*%\s*(?:success rate)\s+(?:is\s+)?required",
    )
    percent_positions: list[tuple[int, float]] = []
    for pattern in percent_patterns:
        for match in re.finditer(pattern, pass_text, re.I):
            number_group = next((group for group in match.groups() if group is not None), None)
            if number_group is None:
                continue
            value = float(number_group.replace(",", "."))
            start_at, end_at = match.span()
            context = pass_text[max(0, start_at - 100):min(len(pass_text), end_at + 120)]
            if re.search(r"\b(?:attendance|presence|arriv(?:al|ing))\b", context, re.I):
                continue
            if not re.search(academic_requirement_context, context, re.I):
                continue
            points_match = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:points?|pts?)\s*(?:out of|/)\s*(\d+(?:[.,]\d+)?)", context, re.I)
            points = float(points_match.group(1).replace(",", ".")) if points_match else None
            available = float(points_match.group(2).replace(",", ".")) if points_match else None
            label = pass_label(context)
            excerpt = requirement_excerpt(pass_text, start_at, end_at)
            add_pass_requirement(label, value, points, available, excerpt)
            percent_positions.append((start_at, value))

    # Point-only requirements also count (e.g. "at least 10 points out of 20
    # are required"). Nearby percentage evidence is linked only to the same
    # explicit threshold sentence, not to table weighting percentages.
    for match in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(?:points?|pts?)\s*(?:out of|/)\s*(\d+(?:[.,]\d+)?)", pass_text, re.I):
        context = pass_text[max(0, match.start() - 115):min(len(pass_text), match.end() + 90)]
        if not re.search(r"\b(?:at least|minimum|required|must|to pass|passing|needed)\b", context, re.I):
            continue
        if re.search(r"\b(?:attendance|presence|arriv(?:al|ing))\b", context, re.I):
            continue
        if not re.search(academic_requirement_context, context, re.I):
            continue
        points = float(match.group(1).replace(",", "."))
        available = float(match.group(2).replace(",", "."))
        percent = round(points / available * 100, 2) if available else None
        label = pass_label(context)
        excerpt = requirement_excerpt(pass_text, match.start(), match.end())
        add_pass_requirement(label, percent, points, available, excerpt)
    seminar_point_rules = [item for item in minimum_pass_requirements
                           if item.get("label") == "Seminar tests" and item.get("minimum_points") is not None]
    if seminar_point_rules:
        for item in minimum_pass_requirements:
            if item.get("label") == "Seminar tests" and item.get("minimum_points") is None and re.search(r"according to the above conditions|all possibly obtainable points from seminars", item.get("conditions", ""), re.I):
                item["minimum_points"] = seminar_point_rules[0]["minimum_points"]
                item["points_available"] = seminar_point_rules[0]["points_available"]
    attendance_requirement = None
    presence_match = re.search(r"(?:presence|attendance)[^.;]{0,100}?(?:at least|minimum of|minimum|required to attend)\s*(\d{1,3})\s*%", plain_text, re.I)
    minimum_presence_percent = float(presence_match.group(1)) if presence_match and float(presence_match.group(1)) <= 100 else None
    if minimum_presence_percent is not None:
        attendance_requirement = attendance_requirement or f"At least {minimum_presence_percent:g}% attendance is required."
    active_match = re.search(r"(?:at least|minimum of)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+active participations?", plain_text, re.I)
    number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    active_participations = number_words.get(active_match.group(1).lower(), int(active_match.group(1)) if active_match and active_match.group(1).isdigit() else None) if active_match else None
    if active_participations is not None and attendance_requirement is None:
        number_word = next((word for word, number in number_words.items() if number == active_participations), str(active_participations))
        attendance_requirement = f"At least {number_word} active participations are required."
    late_match = re.search(r"(?:arriving|arrival|students?\s+(?:coming|comming|arriving)\s+late)[^.;]{0,100}(?:>|more than\s+)?(\d+)\s+minutes?[^.]{0,100}(?:treated as absent|counts? as an? absence)", plain_text, re.I)
    late_rule = re.sub(r"\s*>\s*", " more than ", late_match.group(0)).strip() if late_match else None
    def mandatory_session_count(activity: str) -> int | None:
        match = re.search(r"(?:mandatory|required|compulsory|attendance at least)\s+(\d+)\s+(?:mandatory\s+)?(?:seminar|practical|laboratory|lab)\s+(?:class(?:es)?|sessions?|meetings?)", plain_text, re.I)
        if match and re.search(activity, match.group(0), re.I):
            return int(match.group(1))
        match = re.search(r"(?:seminar|practical|laboratory|lab)\s+(?:class(?:es)?|sessions?|meetings?)[^.;]{0,60}(?:mandatory|required|compulsory)[^.;]{0,20}(\d+)", plain_text, re.I)
        return int(match.group(1)) if match and re.search(activity, match.group(0), re.I) else None
    mandatory_seminar_sessions = mandatory_session_count(r"seminar")
    mandatory_practical_sessions = mandatory_session_count(r"practical|laboratory|lab")
    medical_certificate_required = ("No" if re.search(r"no (?:medical )?certificate required", plain_text, re.I)
                                    else "Yes" if re.search(r"(?:medical certificate|doctor.?s (?:note|certificate))[^.;]{0,80}(?:required|must be provided|is necessary)", plain_text, re.I)
                                    else "Not specified")
    absence_justification_requirements = next((re.sub(r"\s+", " ", sentence).strip() for sentence in re.split(r"(?<=[.!?])\s+", plain_text)
                                               if re.search(r"absence|absent", sentence, re.I) and re.search(r"justify|justification|certificate|evidence", sentence, re.I)), None)
    deadline_match = re.search(r"(?:absence|absent)[^.;]{0,100}(?:within|in)\s+(\d+)\s+(?:calendar\s+)?days?|(?:within|in)\s+(\d+)\s+(?:calendar\s+)?days?[^.;]{0,100}(?:absence|absent)", plain_text, re.I)
    absence_deadline_days = int(next(value for value in deadline_match.groups() if value)) if deadline_match else None
    condition_text = [item["conditions"] for item in minimum_pass_requirements]
    if condition_text:
        text += "\n\n[Minimum assessment pass requirements — separate from grade weights]\n" + "\n".join(condition_text)
        refs.append(f"{filename} · assessment requirements")
    # Explicit labels make these already-structured values unambiguous in the model input.
    normalized_header = [
        f"MENDELU course code: {metadata.get('course code')}",
        f"Course title: {metadata.get('course title in english')}",
        f"Semester: {metadata.get('semester')}",
        f"Course credits: {raw_ects if raw_ects is not None else 'unknown'}",
        f"Total student workload: {total_hours if total_hours is not None else 'unknown'} hours",
        f"Mobility status: {mobility_status} ({mobility_text or 'not stated'})",
    ]
    level_raw = metadata.get("level of course", "").strip()
    level_norm = _norm_label(level_raw)
    qualification = "Master's" if any(term in level_norm for term in ("master", "magister", "postgraduate")) else "Bachelor's" if any(term in level_norm for term in ("bachelor", "undergraduate", "baccalaureate")) else None
    if qualification:
        normalized_header.append(f"Explicit qualification level: {qualification} ({level_raw})")
    topic_groups: list[dict[str, Any]] = []
    for table_index, table in enumerate(soup.find_all("table"), 1):
        rows = [[re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"], recursive=False)] for row in table.find_all("tr") if row.find_parent("table") is table]
        if not any("allowance" in " ".join(row).lower() for row in rows):
            continue
        current = None
        for row in rows:
            row_text = " | ".join(row)
            if not row_text:
                continue
            if row and re.match(r"^\d+\.?$", row[0].strip()) and len(row) > 1 and re.search(r"allowance\s+[^)]*", row[1], re.I):
                topic_match = re.search(r"^(.+?)\s*\(\s*allowance\s+([^)]*)\)", row[1], re.I)
                if topic_match and not re.match(r"^[a-z][.)]\s", topic_match.group(1).strip(), re.I):
                    title = topic_match.group(1).strip(" .:;-")
                    if title and len(title) > 3:
                        current = {"title": title, "raw_allowance": topic_match.group(2).strip(), "subtopics": [],
                                   "source_ref": f"{filename} · Table {table_index}"}
                        topic_groups.append(current)
                        continue
            if current and len(row) > 1 and not row[0].strip() and re.match(r"^a[.)]\s", row[1], re.I):
                subs = [re.sub(r"^\s*[a-z][.)]\s*", "", item).strip() for item in re.split(r"\s+(?=[a-z][.)]\s)", row[1]) if item.strip()]
                current["subtopics"].extend(item for item in subs if item and item not in current["subtopics"])
                continue
            current = None
    topic_refs = list(dict.fromkeys(group["source_ref"] for group in topic_groups))
    topic_detail_status = ("Unavailable in supplied language version" if content_absent_in_language else
                           "Available" if topic_groups else "Not extracted or not stated")
    return {
        "course_code": metadata.get("course code"),
        "name": metadata.get("course title in english"),
        "description": explicit_description,
        "description_source_refs": [description_ref] if description_ref else [],
        "course_aim": course_aim,
        "course_aim_source_refs": [course_aim_ref] if course_aim_ref else [],
        "course_content_source_text": course_content_text,
        "course_content_source_refs": [course_content_ref] if course_content_ref else [],
        "topic_detail_status": topic_detail_status,
        "learning_outcomes": explicit_learning_outcomes,
        "learning_outcomes_source_refs": [outcomes_ref] if outcomes_ref else [],
        "semester": metadata.get("semester"),
        "semester_normalized": _normalize_semester(metadata.get("semester")),
        "ects": ects,
        "source_ects_raw": raw_ects if ects_warning else None,
        "ects_warning": ects_warning,
        "workload_description": f"Total student workload: {total_hours:g} hours" if total_hours is not None else None,
        "expected_student_hours": total_hours,
        "workload_hours_scope": "total student workload" if total_hours is not None else None,
        "attendance_mandatory": "Yes" if attendance_requirement else "Not specified",
        "minimum_presence_percent": minimum_presence_percent,
        "attendance_requirement": attendance_requirement,
        "attendance_max_absences": None,
        "mandatory_seminar_sessions": mandatory_seminar_sessions,
        "mandatory_practical_sessions": mandatory_practical_sessions,
        "required_active_participations": active_participations,
        "late_arrival_counts_as_absence": bool(late_match) if late_rule else None,
        "late_arrival_absence_rule": late_rule,
        "medical_certificate_required": medical_certificate_required,
        "absence_justification_requirements": absence_justification_requirements,
        "absence_justification_deadline_days": absence_deadline_days,
        "examination_requirements": re.sub(r"(\d+)\s+points\s+out of\s+(\d+)", r"\1 out of \2", " ".join(condition_text)) or None,
        "assessment_methods": list(dict.fromkeys(component["label"] for component in assessment_components)),
        "assessment_components": assessment_components,
        "minimum_pass_requirements": minimum_pass_requirements,
        "minimum_pass_requirements_source_refs": list(dict.fromkeys(ref for item in minimum_pass_requirements for ref in (item.get("source_refs") or []))),
        "mobility_status": mobility_status,
        "mobility_source_text": mobility_text or None,
        "mobility_source_refs": [f"{filename} · Mode of delivery for our mobility students abroad"] if mobility_text else [],
        "mobility_conditions": mobility_text if mobility_status == "Available with conditions" else None,
        "academic_level": qualification,
        "qualification_level_evidence": ([{"claim": f"Explicit course level: {level_raw}", "source_ref": metadata_refs.get("level of course")} ] if qualification else []),
        "topic_groups": topic_groups,
        "topics": [group["title"] for group in topic_groups],
        "topics_source_refs": topic_refs,
        "source_specific_parser": "MENDELU course syllabus",
        "source_refs": list(dict.fromkeys(refs + [f"{filename} · MENDELU course information", f"{filename} · MENDELU teaching methods and workload"] + topic_refs)),
        "extraction_text": "\n".join(normalized_header) + "\n\n" + text,
        "course_sections": [],
    }


def extract_html_text(data: bytes | str, filename: str = "course.html") -> tuple[str, list[str]]:
    udl = parse_udl_html(data, filename)
    if udl:
        return udl["extraction_text"], udl["source_refs"]
    mendelu = parse_mendelu_html(data, filename)
    if mendelu:
        return mendelu["extraction_text"], mendelu["source_refs"]
    html = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    text, refs = _clean_html(html, filename)
    if not text.strip():
        raise ValueError("The HTML document is empty or contains no readable course information.")
    return text, refs


def extract_pdf_document(data: bytes, filename: str = "course.pdf") -> dict[str, Any]:
    if not data:
        raise ValueError("The PDF is empty.")
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError("The uploaded file is not a readable PDF.") from exc
    pages, refs = [], []
    try:
        for i, page in enumerate(doc, 1):
            page_text = page.get_text("text").strip()
            if page_text:
                ref = f"{filename} · PDF page {i}"
                refs.append(ref)
                pages.append(f"[Source: {ref}]\n{page_text}")
    finally:
        doc.close()
    if not pages:
        raise ValueError("No selectable text was found in this PDF. It may be scanned; paste the course text manually.")
    return {"filename": filename, "file_type": "pdf", "original_text": "\n\n".join(pages), "source_refs": refs}


def extract_uploaded_document(data: bytes, filename: str) -> dict[str, Any]:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        return extract_pdf_document(data, filename)
    if ext in {".html", ".htm"}:
        udl = parse_udl_html(data, filename)
        mendelu = None if udl else parse_mendelu_html(data, filename)
        text, refs = extract_html_text(data, filename)
        result = {"filename": filename, "file_type": "html", "original_text": text, "source_refs": refs}
        if udl:
            result["udl_data"] = udl
        elif mendelu:
            result["mendelu_data"] = mendelu
        return result
    raise ValueError("Upload a PDF, HTML, or HTM course document.")


def prepare_bulk_candidate_records(files: list[tuple[str, bytes]], existing_hashes: set[str], first_id: int) -> tuple[list[tuple[int, dict[str, Any]]], list[str], list[str], set[str], int]:
    """Validate uploads locally and produce stable candidate records; never calls Gemini."""
    records, errors, duplicates, accepted_hashes = [], [], [], set(existing_hashes)
    next_id = first_id
    for filename, content in files:
        digest = hashlib.sha256(content).hexdigest()
        if digest in accepted_hashes:
            duplicates.append(filename)
            continue
        try:
            document = extract_uploaded_document(content, filename)
        except ValueError as exc:
            errors.append(f"{filename}: {exc}")
            continue
        records.append((next_id, {"name": "", "ects_override": 0.0, "manual": "",
                                  "upload": {"name": filename, "data": content},
                                  "preparsed_document": document, "upload_rev": 0,
                                  "content_sha256": digest}))
        accepted_hashes.add(digest)
        next_id += 1
    return records, errors, duplicates, accepted_hashes, next_id


def looks_like_html(text: str) -> bool:
    return bool(re.search(r"<(?:!doctype\s+html|html|body|h[1-6]|p|table|ul|ol)\b", text or "", re.I))


def _normalise_for_dedupe(text: str) -> str:
    without_markers = re.sub(r"\[[^\]]+\]", " ", text.lower())
    return re.sub(r"\W+", " ", without_markers, flags=re.UNICODE).strip()


def combine_course_sources(document: dict[str, Any] | None, manual_text: str, university: str) -> dict[str, Any]:
    parts: list[str] = []
    refs: list[str] = []
    documents: list[dict[str, str]] = []
    manual_document: dict[str, Any] | None = None
    if document:
        parts.append(document["original_text"])
        refs.extend(document.get("source_refs", []))
        documents.append({"filename": document["filename"], "file_type": document["file_type"]})
    notes = manual_text.strip()
    if notes:
        if looks_like_html(notes):
            manual_document = extract_uploaded_document(notes.encode("utf-8"), "Pasted HTML.html")
            notes, manual_refs = manual_document["original_text"], manual_document["source_refs"]
        else:
            manual_refs = ["Manually added information"]
        existing, incoming = _normalise_for_dedupe(" ".join(parts)), _normalise_for_dedupe(notes)
        existing_terms = set(existing.split())
        incoming_terms = set(incoming.split())
        already_present = bool(incoming and (incoming in existing or len(incoming_terms) >= 3 and incoming_terms <= existing_terms))
        if incoming and not already_present:
            parts.append(f"[Source: Manually added information]\n{notes}")
            refs.extend(manual_refs)
            documents.append({"filename": "Manually added information", "file_type": "html" if "Pasted HTML" in " ".join(manual_refs) else "text"})
    text = "\n\n".join(part for part in parts if part.strip())
    if not text.strip():
        raise ValueError(f"Provide a PDF, HTML file, or pasted text for the {university} course.")
    course = extract_course(text, document["filename"] if document else f"Pasted {university} course", university)
    course.update({"source_documents": documents, "source_refs": list(dict.fromkeys(refs)), "original_text": text, "source_text": text})
    source_data = ((document or {}).get("udl_data") or (document or {}).get("mendelu_data")
                   or (manual_document or {}).get("udl_data") or (manual_document or {}).get("mendelu_data"))
    if source_data:
        # Structural UdL fields are authoritative; activity credits and staff allocations
        # must never overwrite the guide's Crèdits ECTS value.
        for key in ("course_code", "academic_year", "name", "description", "description_source_refs", "course_aim", "course_aim_source_refs", "course_content_source_text", "course_content_source_refs", "topic_detail_status", "topics_source_refs", "programme_competencies_source_refs", "assessment_objectives_source_refs", "minimum_pass_requirements_source_refs", "mobility_source_refs", "learning_outcomes", "learning_outcomes_source_refs", "programme_competencies", "programme_competencies_source_refs", "assessment_objectives", "semester", "semester_normalized", "ects", "source_ects_raw", "ects_warning", "department", "coordinator", "degree_programmes", "activity_distribution", "teaching_staff", "teaching_language_distribution", "timetable_activities", "course_sections", "assessment_activities", "assessment_methods", "assessment_components", "minimum_pass_requirements", "workload_description", "expected_student_hours", "expected_student_hours_evidence", "workload_hours_scope", "mobility_status", "mobility_source_text", "mobility_conditions", "topics", "topic_groups", "academic_level", "qualification_level_evidence", "attendance_mandatory", "attendance_max_absences", "minimum_presence_percent", "mandatory_seminar_sessions", "mandatory_practical_sessions", "required_active_participations", "late_arrival_absence_rule", "late_arrival_counts_as_absence", "medical_certificate_required", "absence_justification_requirements", "absence_justification_source_refs", "absence_justification_deadline_days"):
            if key in source_data:
                course[key] = source_data[key]
        course["source_specific_parser"] = source_data["source_specific_parser"]
        course["extraction_text"] = source_data.get("extraction_text")
        if source_data["source_specific_parser"] == "UdL teaching guide":
            # The extracted text contains all programme rows; generic text parsing
            # must not silently promote the first row to the student's programme.
            if source_data.get("degree_programmes"):
                course["degree_program"] = None
                course["degree_programme_selected"] = None
            distribution = source_data.get("teaching_language_distribution", {})
            if distribution.get("is_complete") and len(distribution.get("languages", [])) == 1:
                course["teaching_language"] = distribution["languages"][0]["name"]
            else:
                course["teaching_language"] = None
            named_attendance = [s for s in source_data.get("course_sections", []) if re.search(r"attendance|assist[eè]ncia|asistencia", s.get("name", ""), re.I)]
            policy_text = " ".join(str(b.get("text", "")) + " " + " ".join(b.get("items", [])) for s in named_attendance for b in s.get("blocks", []))
            explicit_rule = bool(re.search(r"(?:attendance|assist[eè]ncia).{0,80}(?:mandatory|required|compulsory|at least|minimum|%|percent)", policy_text, re.I))
            course["attendance_mandatory"] = "Yes" if explicit_rule and re.search(r"mandatory|required|compulsory", policy_text, re.I) else "Not specified"
            course["attendance_max_absences"] = None
            course["attendance_scope"] = "course-specific" if explicit_rule else "general-guideline"
            course["description"] = source_data.get("description")
            course["topics"] = source_data.get("topics", [])
            course["topic_groups"] = source_data.get("topic_groups", [])
            course["learning_outcomes"] = source_data.get("learning_outcomes", [])
            course["programme_competencies"] = source_data.get("programme_competencies", [])
            course["assessment_objectives"] = source_data.get("assessment_objectives", [])
        elif source_data["source_specific_parser"] == "MENDELU course syllabus":
            course["description"] = source_data.get("description")
            course["course_aim"] = source_data.get("course_aim")
            course["course_aim_source_refs"] = source_data.get("course_aim_source_refs", [])
            course["learning_outcomes"] = source_data.get("learning_outcomes", [])
            course["learning_outcomes_source_refs"] = source_data.get("learning_outcomes_source_refs", [])
            course["topics"] = source_data.get("topics", [])
            course["topic_groups"] = source_data.get("topic_groups", [])
            for key in ("course_content_source_text", "course_content_source_refs", "topic_detail_status", "topics_source_refs", "mobility_source_refs", "minimum_pass_requirements_source_refs"):
                course[key] = source_data.get(key)
            for key in ("attendance_mandatory", "attendance_requirement", "attendance_max_absences", "minimum_presence_percent", "mandatory_seminar_sessions", "mandatory_practical_sessions", "required_active_participations", "late_arrival_absence_rule", "late_arrival_counts_as_absence", "medical_certificate_required", "absence_justification_requirements", "absence_justification_deadline_days", "examination_requirements", "minimum_pass_requirements"):
                course[key] = source_data.get(key)
    if course.get("attendance_scope") == "course-specific" or course.get("attendance_mandatory") not in (None, "Not specified") or course.get("attendance_requirement") or course.get("minimum_presence_percent") is not None or course.get("required_active_participations") is not None or course.get("late_arrival_absence_rule"):
        course["attendance_source_refs"] = list(dict.fromkeys(refs))
    return course


def _first_section(text: str, labels: str) -> str | None:
    pattern = rf"(?:{labels})\s*[:\-]\s*(.+?)(?=\n\s*(?:[A-Z][^\n]{{0,50}}[:\-])|\Z)"
    match = re.search(pattern, text, re.I | re.S)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else None


def extract_course(text: str, source: str, university: str) -> dict[str, Any]:
    """Conservative heuristic extraction. Unknown characteristics remain null."""
    clean = (text or "").strip()
    lines = [ln.strip(" -*\t") for ln in clean.splitlines() if ln.strip()]
    title = next((ln for ln in lines if not ln.startswith("[Source:") and not ln.startswith("[Page") and len(ln) < 120), source)
    ects = None
    raw_ects = None
    ects_warning = None
    # Only an explicitly named ECTS value is authoritative. Generic "credits",
    # hours, and numbers in assessment or workload tables are not ECTS signals.
    match = re.search(r"\bECTS\b(?:\s*(?:credits?|crèdits?))?\s*[:=]?\s*(\d+(?:[.,]\d+)?)|(\d+(?:[.,]\d+)?)\s*\bECTS\b", clean, re.I)
    if match:
        raw_ects = next((g for g in match.groups() if g), None)
        value = float(raw_ects.replace(",", ".")) if raw_ects else None
        if value is not None and 0 <= value <= 60:
            ects = value
        elif value is not None:
            ects_warning = f"The source explicitly labels {raw_ects} as ECTS, but it is outside the allowed 0–60 range. Confirm the value before using it."
    outcomes = _first_section(clean, r"learning outcomes|outcomes|resultados de aprendizaje|objectius|learning objectives")
    topics = _first_section(clean, r"topics|contents|syllabus|temario|continguts|course programme")
    # Only an explicitly labelled attendance line/section can support a course
    # policy. Incidental mentions in assessment or absence guidance do not.
    attendance_match = re.search(r"^\s*(?:attendance|presence|assist[eè]ncia|asistencia)\s*[:\-]\s*(.+?)(?=\n\s*(?:[A-Z][^\n]{0,50}[:\-])|\Z)", clean, re.I | re.S | re.M)
    attendance = re.sub(r"\s+", " ", attendance_match.group(1)).strip() if attendance_match else None
    max_absences = None
    number_words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    absence_match = re.search(r"(?:maximum|max\.?)(?:\s+of)?\s+(\d+|one|two|three|four|five)\s+absences?|(?:up to|only)\s+(\d+|one|two|three|four|five)\s+absences?", clean, re.I)
    if absence_match:
        value = next(g for g in absence_match.groups() if g).lower()
        max_absences = number_words.get(value, int(value) if value.isdigit() else None)
    if attendance is None:
        mandatory: Literal["Yes", "No", "Not specified"] = "Not specified"
    elif re.search(r"not mandatory|optional|attendance is not compulsory", attendance, re.I):
        mandatory = "No"
    elif re.search(r"mandatory|required|compulsory", attendance, re.I):
        mandatory = "Yes"
    else:
        mandatory = "Not specified"
    certificate = "Not specified"
    if re.search(r"medical certificate|doctor.?s note|doctor.?s certificate", clean, re.I):
        certificate = "Yes"
    elif re.search(r"no (?:medical )?certificate required", clean, re.I):
        certificate = "No"
    deadline = re.search(r"(?:within|in)\s+(\d+)\s+(?:calendar\s+)?days?", clean, re.I)
    assessment = _first_section(clean, r"assessment|evaluation|examination|evaluaci[oó]n|avaluaci[oó]")
    workload_description = _first_section(clean, r"workload|student workload|carga de trabajo")
    total_hours_match = re.search(r"(?:total student workload|total workload|expected student hours)\s*[:=]\s*(\d+(?:[.,]\d+)?)\s*(?:h|hours?|hores?)?\b", clean, re.I)
    documented_hours = float(total_hours_match.group(1).replace(",", ".")) if total_hours_match else None
    return {
        "name": title, "university": university, "ects": ects,
        "source_ects_raw": raw_ects if ects_warning else None, "ects_warning": ects_warning,
        "description": _first_section(clean, r"description|course overview|descripci[oó]n"),
        "course_aim": _first_section(clean, r"aim of the course|course aim|course objectives"),
        "assessment_objectives": [],
        "learning_outcomes": [outcomes] if outcomes else [], "topics": [topics] if topics else [], "academic_level": None,
        "faculty": _first_section(clean, r"faculty|faculty of|facultad|facultat"),
        "degree_program": _first_section(clean, r"degree programme|degree program|programme|programa|titulaci[oó]n"),
        "prerequisites": _first_section(clean, r"prerequisites|requirements|requisitos|prerequisits"),
        "teaching_language": _first_section(clean, r"teaching language|language of instruction|idioma|language"),
        "semester": _first_section(clean, r"semester|term|semestre"), "assessment_methods": [assessment] if assessment else [],
        "examination_requirements": _first_section(clean, r"examination requirements|exam requirements|examen"),
        "practical_assignments": [_first_section(clean, r"practical assignments|practical work|lab assignments")] if _first_section(clean, r"practical assignments|practical work|lab assignments") else [],
        "group_projects": _first_section(clean, r"group projects|team project|group work"),
        "attendance_mandatory": mandatory, "attendance_max_absences": max_absences,
        "attendance_frequency": _first_section(clean, r"attendance frequency|how often|class frequency"),
        "seminar_attendance": _first_section(clean, r"seminar attendance|attendance at seminars"),
        "practical_attendance": _first_section(clean, r"practical attendance|laboratory attendance|lab attendance"),
        "absence_justification_requirements": _first_section(clean, r"absence justification|justification of absence|excusing absences|medical certificate"),
        "medical_certificate_required": certificate, "absence_justification_deadline_days": int(deadline.group(1)) if deadline else None,
        "workload_description": workload_description, "expected_student_hours": documented_hours,
        "workload_hours_scope": "total student workload" if documented_hours is not None else None,
        "source": source, "source_documents": [], "source_refs": [], "original_text": clean, "source_text": clean,
        "attendance_scope": "course-specific" if attendance or max_absences is not None else "general-guideline",
    }


def _description_is_assessment_or_workload(course: dict[str, Any], description: str) -> bool:
    normalized = _norm_label(description)
    if not normalized:
        return False
    if re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:h|hours?|hores?|horas)", normalized):
        return True
    assessment_text = " ".join(str(course.get(key) or "") for key in (
        "examination_requirements", "assessment_methods"))
    assessment_rows = list(course.get("assessment_activities") or []) + list(course.get("assessment_components") or [])
    for row in assessment_rows:
        if isinstance(row, dict):
            assessment_text += " " + " ".join(str(row.get(key) or "") for key in (
                "label", "description", "activity", "assessment_name", "activity_code"))
    assessment_norm = _norm_label(assessment_text)
    return len(normalized) >= 8 and normalized in assessment_norm


def _merge_extracted_fields(original: dict[str, Any], extracted: dict[str, Any]) -> dict[str, Any]:
    allowed_refs = set(original.get("source_refs") or [])
    field_evidence = extracted.get("field_evidence") or {}
    evidence_refs = {
        key: list(dict.fromkeys(ref for ref in refs if ref in allowed_refs))
        for key, refs in field_evidence.items() if isinstance(refs, list)
    }
    gated_fields = {
        "assessment_methods", "assessment_components", "examination_requirements", "practical_assignments", "group_projects", "ects", "mobility_status",
        "attendance_mandatory", "attendance_requirement", "attendance_max_absences", "minimum_presence_percent",
        "mandatory_seminar_sessions", "mandatory_practical_sessions", "required_active_participations",
        "late_arrival_absence_rule", "late_arrival_counts_as_absence", "attendance_frequency", "seminar_attendance",
        "practical_attendance", "medical_certificate_required", "absence_justification_requirements",
        "absence_justification_deadline_days", "expected_student_hours", "workload_hours_scope", "workload_description",
    }
    filtered_extracted = dict(extracted)
    if _description_is_assessment_or_workload(original, str(extracted.get("description") or "")):
        filtered_extracted.pop("description", None)
    for key in gated_fields:
        if key not in extracted:
            continue
        local_value = original.get(key)
        local_authoritative = local_value not in (None, "", [], "Not specified")
        if local_authoritative:
            # Keep deterministic source values; a Gemini value for an already
            # populated field must not overwrite them during the later merge.
            filtered_extracted.pop(key, None)
            continue
        if key == "assessment_components":
            valid_rows = []
            source_text_norm = _norm_label(str(original.get("source_text") or original.get("original_text") or ""))
            for row in extracted.get(key) or []:
                if not isinstance(row, dict):
                    continue
                refs = row.get("source_refs") or ([row.get("source_ref")] if row.get("source_ref") else [])
                if isinstance(refs, str):
                    refs = [refs]
                description = str(row.get("description") or row.get("label") or row.get("activity") or "").strip()
                code = str(row.get("activity_code") or row.get("code") or "").strip()
                grounded = any(_norm_label(claim) and _norm_label(claim) in source_text_norm for claim in (description, code))
                if not refs or not all(ref in allowed_refs for ref in refs) or not grounded:
                    continue
                accepted = dict(row)
                weight = accepted.get("weight_percent", accepted.get("percentage", accepted.get("weighting")))
                if weight is not None:
                    weight_label = _norm_label(str(accepted.get("weight_source_label") or ""))
                    raw_text = str(original.get("source_text") or original.get("original_text") or "")
                    explicit_weight_label = bool(re.search(r"weight|ponderaci|ponderation|final grade", weight_label))
                    weight_number = float(weight) if isinstance(weight, (int, float)) else None
                    if weight_number is None:
                        match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*%\s*", str(weight))
                        weight_number = float(match.group(1).replace(",", ".")) if match else None
                    weight_present = bool(weight_number is not None and re.search(rf"(?<!\d){weight_number:g}(?:[.,]0+)?\s*%", raw_text))
                    if not explicit_weight_label or not weight_present:
                        for weight_key in ("weight_percent", "percentage", "weighting"):
                            accepted.pop(weight_key, None)
                valid_rows.append(accepted)
            if valid_rows:
                filtered_extracted[key] = valid_rows
            else:
                filtered_extracted.pop(key, None)
        elif not evidence_refs.get(key):
            filtered_extracted.pop(key, None)

    merged = dict(original)
    if _description_is_assessment_or_workload(merged, str(merged.get("description") or "")):
        merged["description"] = None
    for key, value in filtered_extracted.items():
        if value is not None and value != [] and value != "":
            merged[key] = value
    if "assessment_components" in extracted and "assessment_components" not in merged:
        # Keep the normalized shape explicit when all unsupported model rows were
        # rejected, while still allowing the text-based fallback where applicable.
        merged["assessment_components"] = []
    for key in ("original_text", "source_text", "source", "source_documents", "source_refs", "university"):
        if key in original:
            merged[key] = original[key]
    if original.get("source_specific_parser") == "UdL teaching guide":
        authoritative_fields = ("course_code", "academic_year", "name", "description", "description_source_refs", "course_aim", "course_aim_source_refs", "learning_outcomes", "learning_outcomes_source_refs", "programme_competencies", "programme_competencies_source_refs", "assessment_objectives", "assessment_objectives_source_refs", "topics", "topics_source_refs", "topic_groups", "semester", "ects", "source_ects_raw", "ects_warning", "department", "coordinator", "degree_programmes", "activity_distribution", "teaching_staff", "teaching_language_distribution", "timetable_activities", "course_sections", "assessment_activities", "expected_student_hours", "expected_student_hours_evidence", "workload_hours_scope", "workload_description", "absence_justification_requirements", "absence_justification_source_refs", "source_specific_parser")
        for key in authoritative_fields:
            if key in original:
                merged[key] = original[key]
        # A local UdL parse is authoritative for these values, including an
        # explicitly unknown result. Gemini must not invent a total or widen
        # absence-justification evidence beyond the complementary section.
        for key in ("expected_student_hours", "expected_student_hours_evidence", "workload_hours_scope",
                    "workload_description", "absence_justification_requirements",
                    "absence_justification_source_refs"):
            if key in original:
                merged[key] = original[key]
        if original.get("teaching_language_user_override"):
            merged["teaching_language"] = original.get("teaching_language")
        elif original.get("teaching_language_distribution", {}).get("is_complete"):
            languages = original["teaching_language_distribution"].get("languages", [])
            merged["teaching_language"] = languages[0]["name"] if len(languages) == 1 else None
        elif not any(person.get("original_language") or person.get("language") for person in original.get("teaching_staff", [])):
            evidence = extracted.get("teaching_language_evidence") or []
            refs = set(original.get("source_refs", []))
            if extracted.get("teaching_language") and any(ref in refs for ref in evidence):
                merged["teaching_language"] = extracted["teaching_language"]
                merged["teaching_language_origin"] = "Gemini extraction with explicit source citation"
            else:
                merged["teaching_language"] = None
        else:
            # A partial deterministic table stays partial; Gemini may not fill gaps by guessing.
            merged["teaching_language"] = None
        if original.get("degree_programmes"):
            # Keep every degree association from the guide; no source-order pick is authoritative.
            merged["degree_program"] = None
        for key in ("attendance_mandatory", "attendance_max_absences", "minimum_presence_percent", "mandatory_seminar_sessions", "mandatory_practical_sessions", "required_active_participations", "late_arrival_absence_rule", "late_arrival_counts_as_absence", "medical_certificate_required", "absence_justification_deadline_days", "absence_justification_requirements", "attendance_scope", "topics", "learning_outcomes", "programme_competencies", "assessment_objectives", "assessment_components", "assessment_activities"):
            if original.get(key) not in (None, "", []):
                merged[key] = original[key]
    elif original.get("source_specific_parser") == "MENDELU course syllabus":
        # Empty local parser values remain authoritative for fields where the
        # parser can distinguish explicit absence from a populated source field
        # (course aims, formal outcomes, topics, mobility and ECTS). A missing
        # attendance count or assessment row may still be filled by a separately
        # source-cited extraction; non-empty local values remain protected by
        # the merge gate above.
        authoritative_fields = ("course_code", "name", "description", "description_source_refs", "course_aim", "course_aim_source_refs", "course_content_source_text", "course_content_source_refs", "topic_detail_status", "topics_source_refs", "programme_competencies_source_refs", "assessment_objectives_source_refs", "minimum_pass_requirements_source_refs", "mobility_source_refs", "learning_outcomes", "learning_outcomes_source_refs", "assessment_objectives", "assessment_objectives_source_refs", "minimum_pass_requirements_source_refs", "mobility_source_refs", "semester", "semester_normalized", "ects", "source_ects_raw", "ects_warning", "workload_description", "expected_student_hours", "workload_hours_scope", "mobility_status", "mobility_source_text", "mobility_conditions", "examination_requirements", "assessment_methods", "minimum_pass_requirements", "assessment_activities", "extraction_text", "source_specific_parser", "topics", "topic_groups", "academic_level", "qualification_level_evidence")
        for key in authoritative_fields:
            if key in original:
                merged[key] = original[key]
    merged.pop("field_evidence", None)
    if evidence_refs:
        merged["extraction_evidence"] = evidence_refs
    if any(merged.get(key) not in (None, "Not specified", []) for key in ("attendance_mandatory", "attendance_max_absences", "minimum_presence_percent", "mandatory_seminar_sessions", "mandatory_practical_sessions", "attendance_frequency", "seminar_attendance", "practical_attendance", "attendance_requirement", "required_active_participations", "late_arrival_absence_rule", "late_arrival_counts_as_absence", "medical_certificate_required", "absence_justification_deadline_days")):
        merged["attendance_source_refs"] = list(original.get("source_refs", []))
        merged["attendance_scope"] = "course-specific"
    return merged


_AUDITED_ACADEMIC_FIELDS = (
    "name", "university", "course_code", "source_refs",
    "description", "description_source_refs", "course_aim", "course_aim_source_refs",
    "course_content_source_text", "course_content_source_refs", "topic_detail_status",
    "learning_outcomes", "learning_outcomes_source_refs", "programme_competencies", "programme_competencies_source_refs",
    "assessment_objectives", "assessment_objectives_source_refs", "topics", "topics_source_refs", "topic_groups", "course_sections",
    "academic_level", "degree_programmes", "ects", "expected_student_hours", "workload_hours_scope",
    "assessment_methods", "assessment_components", "assessment_activities", "minimum_pass_requirements", "minimum_pass_requirements_source_refs",
    "mobility_status", "mobility_source_text", "mobility_conditions", "mobility_source_refs",
)


def _field_availability(course: dict[str, Any], fields: tuple[str, ...] = _AUDITED_ACADEMIC_FIELDS) -> dict[str, dict[str, Any]]:
    """Describe whether a field is present in the submitted profile, with provenance."""
    audit: dict[str, dict[str, Any]] = {}
    for key in fields:
        value = course.get(key)
        available = value not in (None, "", [])
        refs: list[str] = []
        if key == "description" and available and _description_is_assessment_or_workload(course, str(value)):
            available = False
        evidence_key = f"{key}_source_refs"
        evidence_key = {
            "course_content_source_text": "course_content_source_refs",
            "topic_detail_status": "course_content_source_refs",
            "mobility_status": "mobility_source_refs",
            "mobility_source_text": "mobility_source_refs",
        }.get(key, evidence_key)
        if isinstance(course.get(evidence_key), list):
            refs.extend(str(ref) for ref in course[evidence_key] if ref)
        if key == "source_refs":
            refs.extend(str(ref) for ref in course.get("source_refs") or [] if ref)
        if key in {"topics", "topic_groups"}:
            for group in course.get("topic_groups") or []:
                if isinstance(group, dict) and group.get("source_ref"):
                    refs.append(str(group["source_ref"]))
            if not refs:
                refs.extend(str(ref) for ref in course.get("course_content_source_refs") or [] if ref)
            if not refs:
                refs.extend(ref for ref in course.get("source_refs") or [] if re.search(r"topic|content|contingut|syllabus|table", str(ref), re.I))
        if key == "course_sections":
            refs.extend(ref for ref in course.get("source_refs") or [] if "section:" in str(ref))
        if key in {"ects", "degree_programmes", "academic_level", "name", "course_code", "university"}:
            patterns = {
                "ects": r"credits?\s*ects|ects|credits?", 
                "degree_programmes": r"degree programme|programa|caracter|grau|master|doble titulacio",
                "academic_level": r"degree programme|programa|caracter|grau|master|doble titulacio",
                "name": r"denominacio|course information|course name",
                "course_code": r"codi|course code",
                "university": r"metadata|course information",
            }
            refs.extend(ref for ref in course.get("source_refs") or [] if re.search(patterns[key], str(ref), re.I))
        if key in {"assessment_methods", "assessment_components", "assessment_activities"}:
            refs.extend(ref for ref in course.get("source_refs") or [] if re.search(r"assessment|avaluacio|exam", str(ref), re.I))
        if key in {"assessment_components", "assessment_activities", "assessment_objectives", "minimum_pass_requirements"}:
            for row in course.get(key) or []:
                if isinstance(row, dict):
                    row_refs = row.get("source_refs") or []
                    refs.extend([row_refs] if isinstance(row_refs, str) else row_refs)
        if key == "topics" and not refs:
            refs.extend(ref for ref in course.get("source_refs") or [] if re.search(r"topic|content|contingut|table", str(ref), re.I))
        # Make known absence distinguishable from parser uncertainty. This is
        # included in the exact Gemini payload so the model cannot mistake a
        # language-version gap for an accidental empty list.
        state = "present" if available else "not_provided_or_not_extracted"
        parser = course.get("source_specific_parser")
        detail_status = str(course.get("topic_detail_status") or "")
        programmes = course.get("degree_programmes") or []
        if not available and key == "description" and value not in (None, "", []) and _description_is_assessment_or_workload(course, str(value)):
            state = "assessment_or_workload_text_not_a_course_description"
        elif not available and key in {"topics", "topic_groups"} and re.search(r"unavailable|not saved|not available", detail_status, re.I):
            state = "source_explicitly_unavailable"
        elif not available and key == "academic_level" and len(programmes) > 1:
            state = "ambiguous_multiple_degree_programmes"
        elif not available and key == "description" and parser:
            state = "no_labelled_general_description_in_source"
        elif not available and key == "course_aim" and parser == "UdL teaching guide":
            state = "no_separate_course_aim_in_source"
        elif not available and key == "learning_outcomes" and parser:
            state = "no_separate_formal_learning_outcomes_in_source"
        elif not available and key == "expected_student_hours" and parser == "UdL teaching guide":
            state = "total_student_workload_not_stated_in_source"
        elif not available and parser:
            state = "not_found_in_source_by_deterministic_parser"
        audit[key] = {
            "available": bool(available),
            "state": state,
            "value_type": type(value).__name__ if value is not None else None,
            "item_count": len(value) if isinstance(value, (list, tuple, dict)) else None,
            "source_refs": list(dict.fromkeys(str(ref) for ref in refs if ref)),
        }
    return audit


def _extraction_payload_course(course: dict[str, Any]) -> dict[str, Any]:
    if course.get("source_specific_parser") == "UdL teaching guide":
        relevant = re.compile(r"contingut|content|contenido|competenc|outcome|objectiu|objective|resultat|course description|complement|avaluaci|assessment|attend|assist|carga de treball|workload", re.I)
        sections = []
        for section in course.get("course_sections", []):
            if relevant.search(section.get("name", "")):
                blocks = []
                for block in section.get("blocks", []):
                    if block.get("type") != "table":
                        blocks.append(block)
                    elif re.search(r"topic|contingut|content|credit|crèdit|ects|hour|hora", " ".join(block.get("headers", [])), re.I):
                        blocks.append(block)
                if blocks:
                    sections.append({"name": section["name"], "blocks": blocks,
                                     "source_ref": next((ref for ref in course.get("source_refs", []) if section["name"] in ref), None)})
        staff = [{key: person.get(key) for key in ("teacher", "credits_taught", "language", "languages", "source_evidence") if person.get(key) not in (None, [], "")}
                 for person in course.get("teaching_staff", [])]
        fields = (
            "source_specific_parser", "name", "university", "course_code", "academic_year", "semester", "ects", "department",
            "degree_programmes", "description", "description_source_refs", "course_aim", "course_aim_source_refs",
            "topics", "topics_source_refs", "topic_groups", "programme_competencies", "programme_competencies_source_refs",
            "learning_outcomes", "learning_outcomes_source_refs", "assessment_objectives_source_refs",
            "assessment_objectives", "assessment_objectives_source_refs", "assessment_activities", "assessment_components", "minimum_pass_requirements", "minimum_pass_requirements_source_refs",
            "expected_student_hours", "expected_student_hours_evidence", "workload_hours_scope", "workload_description",
            "mobility_status", "mobility_source_text", "mobility_conditions", "mobility_source_refs", "source_refs",
        )
        source = {key: course.get(key) for key in fields if key in course}
        source.update({"course_sections": sections, "teaching_staff": staff,
                       "teaching_language_distribution": course.get("teaching_language_distribution")})
    elif course.get("source_specific_parser") == "MENDELU course syllabus":
        fields = (
            "source_specific_parser", "name", "university", "course_code", "semester", "ects", "description", "description_source_refs",
            "course_aim", "course_aim_source_refs", "course_content_source_text", "course_content_source_refs", "topic_detail_status",
            "learning_outcomes", "learning_outcomes_source_refs", "assessment_objectives",
            "academic_level", "qualification_level_evidence", "topics", "topics_source_refs", "topic_groups", "programme_competencies", "course_sections",
            "workload_description", "expected_student_hours", "workload_hours_scope", "mobility_status", "mobility_source_text",
            "mobility_conditions", "mobility_source_refs", "minimum_pass_requirements_source_refs", "attendance_mandatory", "attendance_requirement", "attendance_max_absences",
            "minimum_presence_percent", "mandatory_seminar_sessions", "mandatory_practical_sessions", "required_active_participations",
            "late_arrival_absence_rule", "late_arrival_counts_as_absence", "medical_certificate_required",
            "absence_justification_requirements", "absence_justification_deadline_days", "examination_requirements",
            "assessment_components", "minimum_pass_requirements", "source_refs",
        )
        source = {key: course.get(key) for key in fields if key in course}
    else:
        fields = ("name", "university", "source_text", "source_refs", "name_user_override", "ects_user_override")
        source = {key: course.get(key) for key in fields if key in course}
    source["field_availability"] = _field_availability(course)
    return source


def build_course_extraction_payload(home: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the exact normalized profile object serialized into prepare_courses."""
    return {"home": _extraction_payload_course(home),
            "candidates": [_extraction_payload_course(candidate) for candidate in candidates]}


def assessment_component_identity(row: dict[str, Any]) -> str:
    """Stable key for reconciling parser assessment rows with student edits."""
    explicit = str(row.get("component_key") or row.get("assessment_component_id") or "").strip()
    if explicit:
        return explicit
    code = str(row.get("activity_code") or row.get("code") or "").strip()
    if code:
        return "code:" + _norm_label(code)
    label = str(row.get("description") or row.get("label") or row.get("assessment_name") or row.get("activity") or "").strip()
    refs = row.get("source_refs") or []
    if isinstance(refs, str):
        refs = [refs]
    ref = str(refs[0]) if refs else ""
    return "row:" + hashlib.sha256(( _norm_label(label) + "|" + _norm_label(str(row.get("assessment_type") or "")) + "|" + ref).encode("utf-8")).hexdigest()[:20]


def reconcile_assessment_components(source_rows: list[dict[str, Any]] | None,
                                    reviewed_rows: list[dict[str, Any]] | None,
                                    removed_source_keys: list[str] | None = None,
                                    *, preserve_unmodified_reviewed: bool = False) -> list[dict[str, Any]]:
    """Merge fresh parser rows with reviewed data without hiding new source rows.

    ``preserve_unmodified_reviewed`` is reserved for an unchanged input document
    that is being reprocessed because the user added another candidate. In that
    case, an older parser-derived component must survive even if the new local
    extraction did not reproduce it. Callers must verify the input signature
    before enabling this option.
    """
    source = [dict(row) for row in (source_rows or []) if isinstance(row, dict)]
    reviewed = [dict(row) for row in (reviewed_rows or []) if isinstance(row, dict)]
    removed = set(removed_source_keys or [])
    output: list[dict[str, Any]] = []
    used_reviewed: set[int] = set()
    for source_row in source:
        key = assessment_component_identity(source_row)
        if key in removed:
            continue
        match_index = next((index for index, row in enumerate(reviewed)
                            if index not in used_reviewed and assessment_component_identity(row) == key), None)
        # Legacy reviewed rows may not yet have a stable key. A unique source
        # reference + assessment type is a safe fallback when it identifies one row.
        if match_index is None:
            source_refs = set(source_row.get("source_refs") or [])
            source_type = _norm_label(str(source_row.get("assessment_type") or ""))
            candidates = []
            for index, row in enumerate(reviewed):
                if index in used_reviewed or not row.get("reviewed_by_student"):
                    continue
                refs = row.get("source_refs") or []
                if isinstance(refs, str):
                    refs = [refs]
                if source_refs.intersection(refs) and source_type == _norm_label(str(row.get("assessment_type") or "")):
                    candidates.append(index)
            if len(candidates) == 1:
                match_index = candidates[0]
        if match_index is not None:
            used_reviewed.add(match_index)
            reviewed_row = reviewed[match_index]
            if reviewed_row.get("reviewed_by_student") or reviewed_row.get("manual_review_provenance"):
                merged = {**source_row, **reviewed_row}
                merged["component_key"] = key
                merged["source_refs"] = list(dict.fromkeys((source_row.get("source_refs") or []) + (reviewed_row.get("source_refs") or [])))
                output.append(merged)
            else:
                merged = {**source_row}
                merged["component_key"] = key
                output.append(merged)
        else:
            source_row["component_key"] = key
            output.append(source_row)
    # Retain manual-only components; do not silently reintroduce explicitly
    # removed source rows on future extraction runs.
    for index, row in enumerate(reviewed):
        if index in used_reviewed:
            continue
        is_manual = bool(row.get("reviewed_by_student") or row.get("manual_review_provenance"))
        if not is_manual and not preserve_unmodified_reviewed:
            continue
        key = assessment_component_identity(row)
        if key not in removed:
            row["component_key"] = key
            output.append(row)
    return output



def reconcile_reviewed_course(source_course: dict[str, Any], reviewed_course: dict[str, Any],
                              *, preserve_fields: tuple[str, ...] = (),
                              preserve_unmodified_assessment: bool = False) -> dict[str, Any]:
    """Apply explicit student edits to a fresh parser profile without restoring stale source data.

    Parser-owned academic evidence is refreshed by default. Only fields listed in
    manual_review_overrides are restored. Non-parser UI fields can be passed via
    preserve_fields for compatibility with an active review session.
    """
    merged = deepcopy(source_course)
    overrides = set(reviewed_course.get("manual_review_overrides") or [])
    parser_owned = {
        "description", "course_aim", "course_content_source_text", "topic_detail_status",
        "topics", "topic_groups", "course_sections", "learning_outcomes",
        "programme_competencies", "assessment_objectives", "minimum_pass_requirements",
        "mobility_status", "mobility_source_text", "mobility_conditions",
        "assessment_methods",
    }
    for key in set(preserve_fields) | overrides:
        if key in {"assessment_components", "assessment_manual_override", "assessment_removed_source_keys"}:
            continue
        if key in reviewed_course and (key not in parser_owned or key in overrides):
            merged[key] = deepcopy(reviewed_course[key])
    source_rows = merged.get("assessment_components") or merged.get("assessment_activities") or []
    reviewed_rows = reviewed_course.get("assessment_components") or []
    removed = list(dict.fromkeys((reviewed_course.get("assessment_removed_source_keys") or [])))
    merged["assessment_components"] = reconcile_assessment_components(
        source_rows, reviewed_rows, removed,
        preserve_unmodified_reviewed=preserve_unmodified_assessment,
    )
    merged["assessment_removed_source_keys"] = removed
    has_component_edits = bool(removed or any(row.get("reviewed_by_student") or row.get("manual_review_provenance")
                                                for row in merged["assessment_components"]))
    merged["assessment_manual_override"] = has_component_edits or "assessment_components" in overrides
    merged["manual_review_overrides"] = sorted(overrides)
    return merged


def _merge_audit(original: dict[str, Any], extracted: dict[str, Any], merged: dict[str, Any]) -> dict[str, Any]:
    parser_authoritative_udl = {"description", "description_source_refs", "course_aim", "course_aim_source_refs", "learning_outcomes", "learning_outcomes_source_refs", "programme_competencies", "programme_competencies_source_refs", "assessment_objectives", "assessment_objectives_source_refs", "topics", "topics_source_refs", "topic_groups", "assessment_activities", "assessment_components", "expected_student_hours", "workload_hours_scope"}
    parser_authoritative_mendelu = {"description", "description_source_refs", "course_aim", "course_aim_source_refs", "course_content_source_text", "course_content_source_refs", "topic_detail_status", "learning_outcomes", "learning_outcomes_source_refs", "topics", "topics_source_refs", "topic_groups", "assessment_components", "minimum_pass_requirements", "mobility_status", "mobility_source_text", "mobility_conditions", "expected_student_hours", "workload_hours_scope"}
    authoritative = parser_authoritative_udl if original.get("source_specific_parser") == "UdL teaching guide" else parser_authoritative_mendelu if original.get("source_specific_parser") == "MENDELU course syllabus" else set()
    fields = set(_AUDITED_ACADEMIC_FIELDS) | set(extracted) | set(original)
    decisions = {}
    evidence = extracted.get("field_evidence") or {}
    for key in sorted(fields.intersection(_AUDITED_ACADEMIC_FIELDS)):
        parser_value = original.get(key)
        gemini_value = extracted.get(key)
        final_value = merged.get(key)
        if key in authoritative and key in original:
            decision = "parser_authoritative" if parser_value not in (None, "", []) else "parser_authoritative_absent"
        elif key not in extracted:
            decision = "not_returned_by_gemini"
        elif gemini_value in (None, "", []):
            decision = "gemini_returned_empty"
        elif final_value == gemini_value:
            decision = "accepted_gemini"
        elif not evidence.get(key):
            decision = "rejected_missing_field_evidence"
        else:
            decision = "preserved_or_rejected_by_merge_guard"
        decisions[key] = {
            "parser_available": parser_value not in (None, "", []),
            "gemini_returned": key in extracted,
            "gemini_available": gemini_value not in (None, "", []),
            "final_available": final_value not in (None, "", []),
            "decision": decision,
            "parser_source_refs": _field_availability(original).get(key, {}).get("source_refs", []),
            "gemini_source_refs": list(evidence.get(key) or []),
        }
    return {"source_parser": original.get("source_specific_parser"), "source_fields": sorted(key for key in _AUDITED_ACADEMIC_FIELDS if key in original),
            "gemini_returned_fields": sorted(key for key in _AUDITED_ACADEMIC_FIELDS if key in extracted),
            "final_fields": sorted(key for key in _AUDITED_ACADEMIC_FIELDS if merged.get(key) not in (None, "", [])),
            "field_decisions": decisions}


def prepare_courses(home: dict[str, Any], candidates: list[dict[str, Any]], use_gemini: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    if not use_gemini:
        return home, candidates, "Deterministic local extraction (no live Gemini analysis)"
    envelope = create_model("CourseReviewEnvelope", home=(GeminiCourseFields, ...), candidates=(list[GeminiCourseFields], ...))
    request_payload = build_course_extraction_payload(home, candidates)
    serialized = json.dumps(request_payload, ensure_ascii=False)
    payload_chars, payload_kb = _log_payload_diagnostics("prepare_courses", serialized, len(candidates))
    prompt = "Extract only fields that require semantic interpretation from the normalized course data. Return ONLY one valid JSON object, without Markdown fences or commentary, with exactly these top-level keys: home and candidates. Never guess; use null or empty lists when absent. The field_availability map is part of the submitted evidence: do not infer missing data from unrelated sections. JSON shape rule: every property defined as an array must always be returned as a JSON array, even when it contains exactly one item; use [] when empty and never collapse a one-item array into a scalar. For every extracted factual field, populate field_evidence with exact source_refs that support that field; do not cite unrelated or invented references. Each assessment_components row must contain its exact description, activity code if present, only an explicit final-grade weighting percentage and the source column/label that states that weighting, separate minimum passing score/requirements, individual/group information, and exact source_refs. Never interpret exam pass thresholds or available points as final-grade weights. Language codes ANG, CAS, and CAT are canonical and mean English, Spanish/Castilian, and Catalan in every guide language. Preserve parser-extracted teacher rows and distributions; do not infer teaching language from document language or overwrite reliable parser evidence. Only return a course-level teaching_language when the source explicitly states it, and cite the exact supplied source reference in teaching_language_evidence; do not infer it from surrounding prose. For UdL, use the Continguts section for subject topics and do not treat general Competències as course-specific learning outcomes. Understand Catalan, Spanish and English source text directly without requiring translation. Preserve structured MENDELU topic groups, raw allowance wording, qualification-level metadata and source references; never convert allowance values into credits or hours. Use explicit degree labels for Bachelor/Master only when the source labels them. Preserve workload scope and exact assessment percentages and component labels when explicitly documented; do not invent weights. Extract explicit minimum attendance percentages, mandatory session counts, active participations, and late-arrival rules only when the source states them, retaining source references. Return one home and candidates in exact input order.\nINPUT JSON:\n" + serialized
    request_diagnostics: dict[str, Any] = {
        "payload_field_audit": {"home": request_payload["home"]["field_availability"],
                                "candidates": [item["field_availability"] for item in request_payload["candidates"]]},
        "payload_fields_by_course": {"home": sorted(request_payload["home"].keys()),
                                     "candidates": [sorted(item.keys()) for item in request_payload["candidates"]]},
    }
    data = _gemini_generate(prompt, envelope, phase="prepare_courses", candidate_count=len(candidates),
                            payload_chars=payload_chars, payload_kb=payload_kb, diagnostics=request_diagnostics, use_response_schema=False)
    if len(data.get("candidates", [])) != len(candidates):
        raise GeminiAnalysisError("invalid_response")
    merge_audits: dict[str, Any] = {}
    extracted_home = _merge_extracted_fields(home, data["home"])
    merge_audits["home"] = _merge_audit(home, data["home"], extracted_home)
    extracted_home["_gemini_extraction_diagnostics"] = request_diagnostics
    extracted_home["_gemini_extraction_audit"] = merge_audits["home"]
    extracted_candidates = []
    for index, (candidate, fields) in enumerate(zip(candidates, data["candidates"])):
        merged = _merge_extracted_fields(candidate, fields)
        merge_audits[f"candidate_{index}"] = _merge_audit(candidate, fields, merged)
        merged["_gemini_extraction_audit"] = merge_audits[f"candidate_{index}"]
        extracted_candidates.append(merged)
    request_diagnostics["merge_audit"] = merge_audits
    return extracted_home, extracted_candidates, f"Gemini document extraction · {_gemini_model()}"

def tokens(text: str) -> set[str]:
    return {w.lower() for w in WORDS.findall(text or "") if len(w) > 2 and w.lower() not in STOP}


def overlap_score(home: str, host: str) -> float:
    a, b = tokens(home), tokens(host)
    return 0.0 if not a or not b else round(200 * len(a & b) / (len(a) + len(b)), 1)


def _ects_score(a: float | None, b: float | None) -> float:
    if a is None or b is None or a <= 0 or b <= 0:
        return 50.0
    return round(max(0, 100 - 100 * abs(a - b) / max(a, b)), 1)


def _workload_comparison(home: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    home_hours, host_hours = home.get("expected_student_hours"), candidate.get("expected_student_hours")
    home_ects, host_ects = home.get("ects"), candidate.get("ects")
    def numeric(value: Any) -> float | None:
        try:
            parsed = float(value)
            return parsed if math.isfinite(parsed) and parsed >= 0 else None
        except (TypeError, ValueError):
            return None
    home_hours_n, host_hours_n = numeric(home_hours), numeric(host_hours)
    home_ects_n, host_ects_n = numeric(home_ects), numeric(host_ects)
    home_rate = home_hours_n / home_ects_n if home_hours_n is not None and home_ects_n else None
    host_rate = host_hours_n / host_ects_n if host_hours_n is not None and host_ects_n else None
    home_scope_value = str(home.get("workload_hours_scope") or "").strip()
    host_scope_value = str(candidate.get("workload_hours_scope") or "").strip()
    def scope_key(value: str) -> str | None:
        normalized = _norm_label(value)
        if not normalized:
            return None
        if normalized in {"total workload", "total student workload", "expected student hours", "total expected student workload"}:
            return "total student workload"
        # Keep institution-specific labels distinct unless the wording explicitly
        # identifies the same total-workload concept. A combined timetable/contact
        # plus autonomous-activity figure is not assumed equivalent to MENDELU's
        # explicitly labelled total student workload.
        if normalized in {"documented workload hours", "workload hours", "hours"}:
            return None
        return normalized
    home_scope_key, host_scope_key = scope_key(home_scope_value), scope_key(host_scope_value)
    scope_match = bool(home_scope_key and host_scope_key and home_scope_key == host_scope_key)
    home_scope = home_scope_value or None
    host_scope = host_scope_value or None
    home_contact_only = bool(re.search(r"contact hours only|lectures? only|seminars? only", _norm_label(home_scope)))
    host_contact_only = bool(re.search(r"contact hours only|lectures? only|seminars? only", _norm_label(host_scope)))
    comparable = (home_hours_n is not None and host_hours_n is not None
                  and not home_contact_only and not host_contact_only and scope_match)
    if comparable and home_scope_key == "total student workload":
        scope_explanation = "Both source definitions explicitly describe total student workload."
    elif comparable:
        scope_explanation = f"Both courses use the same documented hour scope: {home_scope_value}."
    else:
        scope_explanation = "The documented hour scopes are different or unavailable, so no direct total-hours comparison is made."
    return {
        "home_hours": home_hours_n, "candidate_hours": host_hours_n,
        "home_ects": home_ects_n, "candidate_ects": host_ects_n,
        "home_scope": home_scope,
        "candidate_scope": host_scope,
        "hours_comparable": comparable,
        "scope_match": scope_match,
        "comparison_explanation": scope_explanation,
        "hours_difference": host_hours_n - home_hours_n if comparable else None,
        "home_hours_per_ect": home_rate, "candidate_hours_per_ect": host_rate,
        "hours_per_ect_difference_percent": (host_rate - home_rate) / home_rate * 100 if home_rate and host_rate is not None and comparable else None,
        "intensity_comparable": bool(home_rate and host_rate is not None and comparable),
    }


def _assessment_profile(course: dict[str, Any], *, _text_fallback: bool = True) -> dict[str, Any]:
    manual = bool(course.get("assessment_manual_override"))
    if manual:
        rows = [dict(row) for row in course.get("assessment_components", []) if isinstance(row, dict)]
    elif course.get("source_specific_parser") == "UdL teaching guide" and course.get("assessment_activities"):
        rows = [dict(row) for row in course["assessment_activities"] if isinstance(row, dict)]
    elif course.get("assessment_components"):
        rows = [dict(row) for row in course.get("assessment_components", []) if isinstance(row, dict)]
    else:
        rows = [dict(row) for row in course.get("assessment_activities", []) or [] if isinstance(row, dict)]
    if not rows and _text_fallback and not manual:
        for field in ("assessment_methods", "examination_requirements", "practical_assignments", "group_projects"):
            value = course.get(field) or []
            values = value if isinstance(value, list) else [value]
            for entry in values:
                for clause in re.split(r"[;\n]+|(?<=[.!?])\s+", str(entry)):
                    if clause.strip():
                        rows.append({"label": clause.strip(), "description": clause.strip()})

    components, seen = [], set()
    for row in rows:
        code = str(row.get("activity_code") or row.get("code") or "").strip() or None
        description = str(row.get("assessment_name") or row.get("description") or row.get("label") or row.get("activity") or "").strip()
        assessment_type = str(row.get("assessment_type") or row.get("type") or "").strip()
        if not description and not assessment_type and not code:
            continue
        label = description or assessment_type or code or ""
        classification_text = " ".join(str(value) for value in (
            description, assessment_type, code, row.get("conditions"), row.get("individual_or_group"),
            row.get("status"), row.get("date")
        ) if value)
        normalized = _norm_label(label)
        lower = _norm_label(classification_text)
        weight_raw = row.get("weight_percent", row.get("percentage"))
        if isinstance(weight_raw, (int, float)) and not isinstance(weight_raw, bool):
            weight = float(weight_raw)
        else:
            raw_weighting = row.get("weighting")
            weight_match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*%\s*", str(raw_weighting or ""))
            weight = float(weight_match.group(1).replace(",", ".")) if weight_match else None
        if weight is not None and not 0 <= weight <= 100:
            weight = None
        tags = []
        if re.search(r"group project|team project|group work|projecte en grup", lower):
            tags.append("group")
        if re.search(r"exam|examination|examen|prova escrita|written test|written exam", lower):
            tags.append("exam")
        if re.search(r"practical|laboratory|lab work|practic|practica|laboratori", lower):
            tags.append("practical")
        if re.search(r"individual|individualment|treball individual", lower):
            tags.append("individual")
        is_final = bool(re.search(r"\b(final|end[- ]of[- ]term|finals?)\b", lower) and re.search(r"exam|examen|test|prova", lower))
        is_midterm = bool(re.search(r"mid[- ]?term|interim|parcial", lower) and re.search(r"exam|examen|test|prova", lower))
        if re.search(r"group project|team project|group work|projecte en grup", lower):
            category = "group_project"
        elif is_final:
            category = "final_exam"
        elif is_midterm:
            category = "midterm_exam"
        elif re.search(r"exam|examination|examen|prova escrita|written test|written exam", lower):
            category = "exam"
        elif re.search(r"practical|laboratory|lab work|practic|practica|laboratori", lower):
            category = "practical"
        elif re.search(r"presentation|defen[cs]e|presentacio", lower):
            category = "presentation"
        elif re.search(r"\bproject|projecte\b", lower):
            category = "project"
        elif re.search(r"participation|participacio|attendance", lower):
            category = "participation"
        elif re.search(r"continuous|coursework|avaluacio continuada|avaluacio continua", lower):
            category = "continuous"
        elif re.search(r"assignment|homework|essay|individual task|treball individual", lower):
            category = "assignment"
        elif re.search(r"\b(test|quiz|prova)\b", lower):
            category = "test"
        else:
            continue
        tag_key = ("individual_or_group", row.get("individual_or_group"))
        if tag_key[1]:
            tags.append(f"classification:{tag_key[1]}")
        signature = (code, _norm_label(description), _norm_label(assessment_type), weight,
                    _norm_label(str(row.get("conditions") or row.get("minimum_score") or "")))
        if signature in seen:
            continue
        seen.add(signature)
        refs = row.get("source_refs") or ([row.get("source_ref")] if row.get("source_ref") else [])
        if isinstance(refs, str):
            refs = [refs]
        points_value = row.get("points_value")
        if points_value is None:
            points_match = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*(?:points?|punts?|pts?)\s*", str(row.get("weighting_raw") or ""), re.I)
            points_value = float(points_match.group(1).replace(",", ".")) if points_match else None
        components.append({
            "component_key": assessment_component_identity(row),
            "activity_code": code, "label": label, "description": description or None,
            "assessment_type": assessment_type or None, "category": category,
            "categories": [category], "tags": list(dict.fromkeys(tags)),
            "weight_percent": weight, "points_value": points_value,
            "weighting_unit": row.get("weighting_unit") or ("percent" if weight is not None else "points" if points_value is not None else None),
            "minimum_score": row.get("minimum_score"),
            "conditions": row.get("conditions"), "individual_or_group": row.get("individual_or_group"),
            "status": row.get("status"), "date": row.get("date"),
            "reviewed_by_student": bool(row.get("reviewed_by_student")),
            "manual_review_provenance": row.get("manual_review_provenance"),
            "source_refs": refs, "source_values": row.get("source_values"),
        })

    weighted = [item for item in components if item["weight_percent"] is not None]
    # Some guides report participation in points rather than as part of the
    # grade percentage. Keep those rows visible, but do not invalidate a
    # complete 100% distribution from the percentage-weighted components.
    non_percentage = [item for item in components if item["weight_percent"] is None]
    non_percentage_explained = all(item.get("points_value") is not None for item in non_percentage)
    all_weighted = bool(weighted) and (len(weighted) + len(non_percentage) == len(components)) and non_percentage_explained
    total_weight = sum(item["weight_percent"] for item in weighted) if weighted else None
    weights_consistent = bool(all_weighted and total_weight is not None and 98 <= total_weight <= 102)
    use_weights = weights_consistent
    totals: dict[str, float] = {"exam": 0.0, "continuous": 0.0, "project": 0.0, "practical": 0.0}
    for item in components:
        if item["category"] in {"final_exam", "midterm_exam", "exam"}:
            bucket = "exam"
        elif item["category"] in {"group_project", "project", "presentation"}:
            bucket = "project"
        elif item["category"] == "practical":
            bucket = "practical"
        else:
            bucket = "continuous"
        if use_weights and item["weight_percent"] is not None:
            totals[bucket] += item["weight_percent"]
    shares = ({key: round(value, 1) for key, value in totals.items() if value} if use_weights else {})
    count_buckets = {"exam": 0, "continuous": 0, "project": 0, "practical": 0}
    for item in components:
        category = item["category"]
        bucket = "exam" if category in {"final_exam", "midterm_exam", "exam"} else "project" if category in {"group_project", "project", "presentation"} else "practical" if category == "practical" else "continuous"
        count_buckets[bucket] += 1
    if not use_weights and components:
        shares = {}
    formats = {"exam": "Exam", "continuous": "Continuous assessment", "project": "Project", "practical": "Practical work"}
    dominant_values = totals if use_weights else count_buckets
    nonzero = {key: value for key, value in dominant_values.items() if value > 0}
    dominant = (formats[max(nonzero, key=nonzero.get)] if len(nonzero) == 1 else
                "Mixed" if nonzero else "Not specified")
    weighting_status = ("Complete" if use_weights else "Weighting not stated" if not weighted
                        else "Incomplete weighting" if not all_weighted
                        else f"Inconsistent weighting total ({total_weight:g}%)")
    return {"components": components, "weights_documented": use_weights,
            "weighting_complete": use_weights, "weighting_status": weighting_status,
            "weight_total_percent": round(total_weight, 1) if total_weight is not None else None,
            "weights_by_format": shares, "counts_by_format": count_buckets,
            "dominant_format": dominant, "source_refs": list(dict.fromkeys(ref for item in components for ref in (item["source_refs"] if isinstance(item["source_refs"], list) else [item["source_refs"]]) if ref))}


def _assessment_fit(course: dict[str, Any], preference: str) -> tuple[float | None, str | None]:
    if preference == "No preference":
        return None, None
    profile = _assessment_profile(course)
    if not profile["components"]:
        return None, "Cannot verify the assessment preference: course assessment details are not specified."
    targets = {"Prefer final examinations": {"final_exam", "exam"},
               "Prefer continuous assessment": {"continuous", "midterm_exam", "test", "assignment", "seminar_participation", "participation"},
               "Prefer practical projects": {"project", "group_project", "practical", "presentation"}}.get(preference, set())
    if profile["weights_documented"]:
        percentage_components = [item for item in profile["components"] if item["weight_percent"] is not None]
        total = sum(item["weight_percent"] for item in percentage_components)
        matched = sum(item["weight_percent"] for item in percentage_components if item["category"] in targets)
        basis = "documented assessment weighting; separately documented points are not converted to percentages"
    else:
        total = len(profile["components"])
        matched = sum(item["category"] in targets for item in profile["components"])
        basis = "documented component count; weighting is not stated"
    if not total:
        return None, "Cannot verify the assessment preference: assessment weights are unusable."
    score = round(25 + 65 * matched / total, 1)
    note = None if matched == total else f"Preference fit is partial ({matched:g}/{total:g} {basis})."
    if not profile["weights_documented"] and profile.get("weighting_status") not in {"Weighting not stated", None}:
        note = ((note + " ") if note else "") + profile["weighting_status"] + "; the score uses unweighted component counts."
    return score, note


def _workload_class(course: dict[str, Any]) -> str:
    value = str(course.get("workload_level") or course.get("workload_description") or "").lower()
    if any(term in value for term in ("low", "light", "few hours", "less than 5 hours")):
        return "Low"
    if any(term in value for term in ("high", "heavy", "intensive", "many hours", "demanding")):
        return "High"
    if any(term in value for term in ("moderate", "medium", "average")):
        return "Medium"
    return "Unknown"


def _workload_fit(course: dict[str, Any], preference: str, academic_score: float,
                  home_course: dict[str, Any] | None = None) -> tuple[float | None, str | None]:
    if preference == "No preference":
        return None, None
    home_course = home_course or {}
    comparison = _workload_comparison(home_course, course) if home_course else {}
    ratios = []
    if comparison.get("hours_comparable") and comparison.get("home_hours"):
        ratios.append(("total hours", comparison["candidate_hours"] / comparison["home_hours"]))
    if comparison.get("intensity_comparable") and comparison.get("home_hours_per_ect"):
        ratios.append(("hours per ECTS", comparison["candidate_hours_per_ect"] / comparison["home_hours_per_ect"]))
    if ratios:
        if preference == "Prefer low workload":
            component_scores = [max(0.0, 100 - max(0.0, ratio - 1) * 70) for _, ratio in ratios]
        elif preference == "Moderate workload":
            component_scores = [max(0.0, 100 - 60 * abs(math.log2(max(ratio, 0.01)))) for _, ratio in ratios]
        else:
            demand = sum(max(0.0, (ratio - 1) * 50) for _, ratio in ratios) / len(ratios)
            return round(min(100.0, 55 + .35 * max(0, academic_score) + .15 * min(100, demand)), 1), (
                "Higher documented workload is acceptable only if the academic fit is strong."
                if academic_score < 70 and demand > 0 else None)
        score = round(sum(component_scores) / len(component_scores), 1)
        detail = ", ".join(f"{name} {ratio:.2f}× home" for name, ratio in ratios)
        note = f"Quantitative workload comparison: {detail}."
        if not comparison.get("scope_match"):
            note += " The two guides describe workload hours differently, so compare the figures cautiously."
        return score, note
    level = _workload_class(course)
    if level == "Unknown":
        return None, "Cannot verify the workload preference: qualitative workload is not documented."
    table = {"Prefer low workload": {"Low": 95, "Medium": 65, "High": 30}, "Moderate workload": {"Low": 70, "Medium": 95, "High": 45}, "Accept demanding courses when academic fit is strong": {"Low": 60, "Medium": 80, "High": 55 if academic_score < 70 else 90}}
    return float(table.get(preference, {}).get(level, 75)), None


def attendance_details(course: dict[str, Any]) -> dict[str, Any]:
    mandatory_raw = course.get("attendance_mandatory")
    mandatory = mandatory_raw if mandatory_raw in {"Yes", "No", "Not specified"} else "Not specified"
    specific = bool(mandatory in {"Yes", "No"} or course.get("attendance_max_absences") is not None or
                    course.get("minimum_presence_percent") is not None or course.get("attendance_frequency") or
                    course.get("seminar_attendance") or course.get("practical_attendance") or
                    course.get("mandatory_seminar_sessions") is not None or course.get("mandatory_practical_sessions") is not None or
                    course.get("attendance_requirement") or course.get("required_active_participations") is not None or
                    course.get("late_arrival_counts_as_absence") is not None or course.get("late_arrival_absence_rule"))
    return {
        "mandatory": mandatory,
        "mandatory_bool": True if mandatory == "Yes" else False if mandatory == "No" else None,
        "minimum_presence_percent": course.get("minimum_presence_percent"),
        "max_absences": course.get("attendance_max_absences") if specific else ATTENDANCE_GUIDANCE["max_absences"],
        "course_max_absences": course.get("attendance_max_absences"),
        "frequency": course.get("attendance_frequency"), "seminars": course.get("seminar_attendance"), "practicals": course.get("practical_attendance"),
        "mandatory_seminar_sessions": course.get("mandatory_seminar_sessions"), "mandatory_practical_sessions": course.get("mandatory_practical_sessions"),
        "requirement": course.get("attendance_requirement"), "active_participations": course.get("required_active_participations"), "late_arrival_rule": course.get("late_arrival_absence_rule"),
        "late_arrival_counts_as_absence": course.get("late_arrival_counts_as_absence"),
        "absence_justification": course.get("absence_justification_requirements"), "medical_certificate": course.get("medical_certificate_required", "Not specified"),
        "deadline_days": course.get("absence_justification_deadline_days"),
        "scope": "course-specific" if specific else "general MENDELU exchange-student guideline; not confirmed for this course",
        "display": None if specific else ATTENDANCE_GUIDANCE["text"],
        "sources": course.get("attendance_source_refs", []) if specific else ATTENDANCE_GUIDANCE["sources"],
        "justification_guidance": course.get("absence_justification_requirements") or ATTENDANCE_GUIDANCE["justification"],
        "justification_sources": course.get("absence_justification_source_refs") or ATTENDANCE_GUIDANCE["justification_sources"],
        "justification_scope": "course-specific" if course.get("absence_justification_requirements") else "general guidance",
    }


def _attendance_flexibility(details: dict[str, Any]) -> tuple[float | None, str | None]:
    mandatory, maximum = details["mandatory"], details["course_max_absences"]
    if details["scope"].startswith("general"):
        return None, "Cannot verify attendance flexibility: course-specific attendance policy is not documented."
    if (maximum is None and mandatory == "Not specified" and details["minimum_presence_percent"] is None
            and not details["active_participations"] and not details["mandatory_seminar_sessions"]
            and not details["mandatory_practical_sessions"] and not details["late_arrival_counts_as_absence"]
            and not details["late_arrival_rule"]):
        return None, "Attendance details are incomplete; flexibility cannot be verified."
    if mandatory == "No":
        score = 95.0
    elif mandatory == "Yes":
        pct = details["minimum_presence_percent"]
        score = 45.0 if pct is None else max(20.0, 100.0 - .75 * float(pct))
    else:
        score = 60.0
    if maximum is not None:
        score += 5 if maximum >= 4 else -8 if maximum <= 1 else -4 if maximum == 2 else 0
    session_count = (details["mandatory_seminar_sessions"] or 0) + (details["mandatory_practical_sessions"] or 0)
    score -= min(20, session_count * 2)
    if details["active_participations"]:
        score -= min(20, details["active_participations"] * 2)
    if details["late_arrival_counts_as_absence"] is True or details["late_arrival_rule"]:
        score -= 8
    score = round(max(0.0, min(100.0, score)), 1)
    burden = []
    if details["minimum_presence_percent"] is not None:
        burden.append(f"minimum presence {details['minimum_presence_percent']:g}%")
    if maximum is not None:
        burden.append(f"maximum {maximum} absence(s)")
    if details["active_participations"]:
        burden.append(f"{details['active_participations']} active participation(s)")
    if session_count:
        burden.append(f"{session_count} mandatory seminar/practical session(s)")
    if details["late_arrival_counts_as_absence"] or details["late_arrival_rule"]:
        burden.append("late arrival counts as absence")
    return score, "Documented attendance burden: " + (", ".join(burden) if burden else "attendance is explicitly not mandatory") + "."


def _attendance_fit(course: dict[str, Any], preference: str) -> tuple[float, str | None]:
    if preference == "No preference":
        return None, None
    details = attendance_details(course)
    if preference == "Prefer less mandatory attendance":
        return _attendance_flexibility(details)
    if details["scope"].startswith("general"):
        return None, "Cannot verify the attendance preference: course-specific attendance is not stated."
    mandatory, pct = details["mandatory"], details["minimum_presence_percent"]
    if mandatory == "No":
        score = 35.0
    elif mandatory == "Yes":
        score = 70.0 if pct is None else 45.0 + .5 * float(pct)
    else:
        score = 55.0
    burden = []
    maximum = details["course_max_absences"]
    if maximum is not None:
        score += max(0.0, 10.0 - 2.0 * maximum)
        burden.append(f"maximum {maximum} absence(s)")
    sessions = (details["mandatory_seminar_sessions"] or 0) + (details["mandatory_practical_sessions"] or 0)
    if sessions:
        score += min(15.0, 2.0 * sessions)
        burden.append(f"{sessions} mandatory seminar/practical sessions")
    if details["active_participations"]:
        score += min(15.0, 2.0 * details["active_participations"])
        burden.append(f"{details['active_participations']} active participations")
    if details["late_arrival_counts_as_absence"] is True:
        score += 5
        burden.append("late arrival counts as absence")
    score = round(max(0.0, min(100.0, score)), 1)
    note = "Documented regular-attendance burden: " + (", ".join(burden) if burden else f"mandatory status is {mandatory.lower()}") + "."
    return score, note


def _preference_fit_details(course: dict[str, Any], p: Preferences, academic_score: float = 50,
                            home_course: dict[str, Any] | None = None) -> tuple[float | None, list[str], dict[str, Any]]:
    scores: list[tuple[str, float]] = []
    notes: list[str] = []
    requested: list[str] = []
    criterion_notes: dict[str, str] = {}

    def add(name: str, selected: bool, value: float | None, note: str | None) -> None:
        if not selected:
            return
        requested.append(name)
        if value is not None:
            scores.append((name, value))
        if note:
            notes.append(note)
            criterion_notes[name] = note

    assessment, note = _assessment_fit(course, p.assessment)
    add("assessment", p.assessment != "No preference", assessment, note)
    attendance, note = _attendance_fit(course, p.attendance)
    add("attendance", p.attendance != "No preference", attendance, note)
    workload, note = _workload_fit(course, p.workload, academic_score, home_course)
    add("workload", p.workload != "No preference", workload, note)
    language_score = None
    language_reason = "Teaching language is not stated in the source."
    if p.language != "No preference":
        distribution = course.get("teaching_language_distribution")
        preferred = LANGUAGE_ALIASES.get(_norm_label(p.language))
        preferred_code = preferred[0] if preferred else None
        if course.get("teaching_language_user_override") and course.get("teaching_language"):
            parsed = _parse_language_cell(course["teaching_language"])
            if len(parsed) == 1 and parsed[0].get("name") and preferred_code:
                share = 1.0 if parsed[0].get("code") == preferred_code else 0.0
                language_score = 25 + 65 * share
                language_reason = None
        elif distribution and distribution.get("is_complete") and preferred_code:
            items = distribution.get("languages", [])
            shares = [item.get("percentage") for item in items]
            if items and all(value is not None for value in shares) and abs(sum(shares) - 100) <= 0.2:
                share = next((item["percentage"] / 100 for item in items if item.get("code") == preferred_code), 0.0)
                language_score = 25 + 65 * share
                language_reason = None
            else:
                language_reason = "Teaching-language distribution is incomplete or internally inconsistent."
        elif not distribution and course.get("teaching_language") and preferred_code:
            # Compatibility for older/manual records with one explicit course-level language.
            parsed = _parse_language_cell(course["teaching_language"])
            if len(parsed) == 1 and parsed[0].get("name"):
                share = 1.0 if parsed[0].get("code") == preferred_code else 0.0
                language_score = 25 + 65 * share
                language_reason = None
            else:
                language_reason = "The teaching-language value cannot be reliably normalized."
        elif distribution and distribution.get("known_percentage", 0) > 0:
            language_reason = "Teaching-language distribution is partial or ambiguous; the unknown share cannot be scored."
        add("language", True, language_score, None if language_score is not None else "Cannot verify the language preference: " + language_reason)
    semester = str(course.get("semester") or "")
    if p.semester != "No preference":
        semester_normalized = _normalize_semester(semester)
        preference_normalized = _normalize_semester(p.semester)
        if semester_normalized and preference_normalized:
            matched = semester_normalized == preference_normalized
            semester_note = (f"Source semester {semester!r} is normalized to {semester_normalized}; it "
                             f"{'matches' if matched else 'does not match'} the selected {preference_normalized} preference.")
            semester_score = 90 if matched else 25
        else:
            semester_note = ("Cannot verify the semester preference: semester information is missing or ambiguous."
                             if not semester else f"Cannot normalize the source semester {semester!r} to Autumn or Spring.")
            semester_score = None
        add("semester", True, semester_score, semester_note)
    if p.preferred_ects:
        credits = course.get("ects")
        add("preferred ECTS", True, max(0, 100 - abs(credits-p.preferred_ects)/max(p.preferred_ects, 1)*100) if credits is not None else None,
            None if credits is not None else "Cannot verify the preferred ECTS range: candidate ECTS is not stated.")
    score = round(sum(value for _, value in scores) / len(scores), 1) if scores else None
    details = {"status": "No preference selected" if not requested else "Scored" if scores and len(scores) == len(requested) else "Limited evidence" if scores else "Cannot verify",
               "evaluated_count": len(scores), "requested_count": len(requested),
               "criterion_scores": {name: value for name, value in scores}, "criterion_notes": criterion_notes,
               "evaluated_criteria": [name for name, _ in scores], "not_evaluated_criteria": [name for name in requested if name not in {n for n, _ in scores}],
               "effective_weights": {name: round(100 / len(scores), 1) for name, _ in scores} if scores else {}}
    return score, notes, details


def _practical_profile(home: dict[str, Any], course: dict[str, Any], workload: dict[str, Any] | None = None) -> dict[str, Any]:
    workload = workload or _workload_comparison(home, course)
    attendance = attendance_details(course)
    attendance_score, attendance_note = _attendance_flexibility(attendance)
    flexibility = "Unverified" if attendance_score is None else "High" if attendance_score >= 75 else "Moderate" if attendance_score >= 50 else "Low"
    assessment = _assessment_profile(course)
    raw_hours = workload.get("candidate_hours")
    scope = workload.get("candidate_scope")
    total_scope = bool(scope and (re.search(r"total (?:student )?workload", _norm_label(scope))
                                  or _norm_label(scope) == "timetabled contact and autonomous activity hours"))
    workload_info = {
        "total_hours": raw_hours if total_scope else None,
        "documented_hours": raw_hours,
        "hours_scope": scope,
        "source_evidence": course.get("expected_student_hours_evidence", []),
        "ects": workload.get("candidate_ects"),
        "hours_per_ects": workload.get("candidate_hours_per_ect"),
        "difference_from_home_hours": workload.get("hours_difference"),
        "intensity_difference_percent": workload.get("hours_per_ect_difference_percent"),
        "comparison_scope_match": workload.get("scope_match"),
        "comparison_available": workload.get("hours_comparable"),
    }
    attendance_info = {
        "mandatory_status": attendance["mandatory"], "mandatory": attendance["mandatory_bool"],
        "minimum_presence_percent": attendance["minimum_presence_percent"],
        "maximum_absences": attendance["course_max_absences"],
        "mandatory_seminar_sessions": attendance["mandatory_seminar_sessions"],
        "mandatory_practical_sessions": attendance["mandatory_practical_sessions"],
        "active_participations": attendance["active_participations"],
        "late_arrival_counts_as_absence": attendance["late_arrival_counts_as_absence"],
        "late_arrival_rule": attendance["late_arrival_rule"],
        "absence_justification": attendance["absence_justification"],
        "absence_justification_scope": attendance["justification_scope"],
        "absence_justification_source_refs": attendance["justification_sources"],
        "flexibility": flexibility, "flexibility_score": attendance_score,
        "verified_course_specific": attendance["scope"] == "course-specific",
        "source_refs": attendance["sources"],
    }
    assessment_info = {
        "dominant_format": assessment["dominant_format"],
        "weights_documented": assessment["weights_documented"],
        "weighting_status": assessment["weighting_status"],
        "weight_total_percent": assessment["weight_total_percent"],
        "weights_by_format": assessment["weights_by_format"],
        "counts_by_format": assessment["counts_by_format"],
        "components": assessment["components"],
        "minimum_pass_requirements": course.get("minimum_pass_requirements") or [],
        "source_refs": assessment["source_refs"],
    }
    special_requirements = [value for value in (
        course.get("attendance_requirement"), course.get("late_arrival_absence_rule"),
        course.get("examination_requirements"), course.get("mobility_source_text"),
    ) if value]
    administrative = {
        "mobility_status": course.get("mobility_status", "Unknown"),
        "mobility_conditions": course.get("mobility_conditions") or (course.get("mobility_source_text") if course.get("mobility_status") == "Available with conditions" else None),
        "mobility_source_text": course.get("mobility_source_text"),
        "course_specific_requirements_verified": bool(course.get("source_refs")) and (
            attendance_info["verified_course_specific"] or assessment["weights_documented"]),
        "special_requirements": special_requirements,
    }
    verdicts = []
    if workload.get("hours_comparable") and workload.get("hours_difference") is not None:
        diff = workload["hours_difference"]
        intensity_diff = workload.get("hours_per_ect_difference_percent")
        if intensity_diff is not None and abs(intensity_diff) <= 10:
            intensity = "similar workload intensity per ECTS"
        elif intensity_diff is not None:
            intensity = ("higher" if intensity_diff > 0 else "lower") + " workload intensity per ECTS"
        else:
            intensity = "workload intensity per ECTS is not comparable"
        if abs(diff) < 1:
            workload_verdict = f"About the same documented hours as the UdL course, with {intensity}."
        else:
            workload_verdict = ("More" if diff > 0 else "Fewer") + f" documented hours than the UdL course, with {intensity}."
        if not workload.get("scope_match"):
            workload_verdict += " The guides define these hour totals differently, so compare them cautiously."
        verdicts.append(workload_verdict)
    elif raw_hours is not None:
        rate = f" · {workload_info['hours_per_ects']:g} h/ECTS" if workload_info["hours_per_ects"] is not None else ""
        verdicts.append(f"Documented workload: {raw_hours:g} h{rate} ({scope or 'scope not specified'}).")
    else:
        verdicts.append("Workload hours are not documented.")
    if flexibility == "Unverified":
        verdicts.append("Attendance details are incomplete; do not assume the course is flexible.")
    elif flexibility == "Low":
        verdicts.append("Attendance is restrictive under the documented course rules.")
    elif flexibility == "High":
        verdicts.append("Attendance looks comparatively flexible under the documented course rules.")
    else:
        verdicts.append("Attendance has some flexibility, with documented requirements to check.")
    if assessment["dominant_format"] == "Not specified":
        verdicts.append("Assessment structure is not documented.")
    elif assessment["dominant_format"] == "Mixed":
        verdicts.append("Assessment uses a mix of formats." + (" Documented weights are shown below." if assessment["weights_documented"] else " No weighting is stated."))
    else:
        verdicts.append(f"Assessment is mainly {assessment['dominant_format'].lower()}." + ("" if assessment["weights_documented"] else " Weighting is not stated."))
    if administrative["mobility_status"] == "Cannot be taken during mobility":
        verdicts.append("The syllabus says this course cannot be taken during mobility.")
    elif administrative["mobility_status"] == "Not recommended":
        verdicts.append("MENDELU does not recommend this course for mobility students.")
    elif administrative["mobility_status"] == "Available with conditions":
        verdicts.append("The course is available during mobility, subject to the lecturer/supervisor conditions stated in the syllabus.")
    elif administrative["mobility_status"] == "Unknown":
        verdicts.append("Mobility availability is not stated.")
    unknowns = []
    if raw_hours is None:
        unknowns.append("workload hours")
    if not attendance_info["verified_course_specific"]:
        unknowns.append("course-specific attendance policy")
    if assessment["dominant_format"] == "Not specified":
        unknowns.append("assessment structure")
    if administrative["mobility_status"] == "Unknown":
        unknowns.append("mobility availability")
    advantages = []
    disadvantages = []
    if flexibility == "High":
        advantages.append("Documented attendance rules are comparatively flexible.")
    elif flexibility == "Low":
        disadvantages.append("Attendance requirements are restrictive.")
    if assessment["dominant_format"] != "Not specified":
        advantages.append(f"Assessment format is documented as {assessment['dominant_format'].lower()}.")
    if workload.get("hours_difference") is not None and workload["hours_difference"] < 0:
        advantages.append("The documented workload hours are below the UdL course.")
    if administrative["mobility_status"] == "Cannot be taken during mobility":
        disadvantages.append("The syllabus rules out taking this course during mobility.")
    return {"workload": workload_info, "attendance": attendance_info,
            "assessment": assessment_info, "administrative": administrative,
            "verdict": " ".join(verdicts[:3]), "verdicts": verdicts,
            "advantages": advantages, "disadvantages": disadvantages, "unknowns": unknowns,
            "attendance_note": attendance_note}


def _preference_fit(course: dict[str, Any], p: Preferences, academic_score: float = 50,
                    home_course: dict[str, Any] | None = None) -> tuple[float | None, list[str]]:
    score, notes, _ = _preference_fit_details(course, p, academic_score, home_course)
    return score, notes


def _usable_academic_description(course: dict[str, Any]) -> str | None:
    """Return a genuine course description, excluding assessment/workload labels.

    Source profiles can contain short strings such as "Final oral exam" or
    "Participació Classe" in the generic description slot after a review/edit
    cycle. Those are not academic descriptions and must not inflate evidence
    completeness or influence semantic comparison.
    """
    value = str(course.get("description") or "").strip()
    if not value or _description_is_assessment_or_workload(course, value):
        return None
    return value


def _aim_contains_course_specific_skills(text: str) -> bool:
    """Detect explicit intended skills in a course aim (a proxy, not a formal LO list)."""
    value = _norm_label(text)
    if not value:
        return False
    student_action = re.search(
        r"\b(?:the )?students?\b.{0,100}\b(?:will|should|can|learn|acquire|gain|develop|become|be able)\b",
        value,
    )
    course_objective = re.search(
        r"\b(?:objective|aim|purpose)\b.{0,120}\b(?:clarify|understand|know|classify|apply|implement|design|analyse|analyze|evaluate|solve|develop|identify|explain|recognize|recognise)\b",
        value,
    )
    learner_action = re.search(
        r"\b(?:learn|acquire|gain|develop|understand|classify|apply|implement|design|analyse|analyze|evaluate|solve|identify|explain)\b.{0,100}\b(?:students?|learners?)\b",
        value,
    )
    return bool(student_action or course_objective or learner_action)


def _course_outcome_evidence(course: dict[str, Any]) -> dict[str, Any]:
    """Collect course-specific outcome/skill evidence without relabelling it as formal LOs.

    Formal learning outcomes are preferred. UdL assessment objectives are
    accepted as course-specific assessed skills, and an explicitly learner-
    focused course aim is accepted as lower-specificity proxy evidence.
    General programme competencies are deliberately excluded.
    """
    parts: list[dict[str, str]] = []
    formal = [str(x).strip() for x in course.get("learning_outcomes") or [] if str(x).strip()]
    if formal:
        parts.extend({"kind": "formal learning outcome", "text": x} for x in formal)

    assessment_count = 0
    for group in course.get("assessment_objectives") or []:
        if not isinstance(group, dict):
            continue
        activity = str(group.get("activity_code") or group.get("activity_label") or "assessment").strip()
        for objective in group.get("objectives") or []:
            text = str(objective).strip()
            if text:
                parts.append({"kind": f"assessment objective ({activity})", "text": text})
                assessment_count += 1
    aim = str(course.get("course_aim") or "").strip()
    aim_proxy = bool(aim and _aim_contains_course_specific_skills(aim))
    if aim_proxy:
        parts.append({"kind": "explicit intended skills in course aim", "text": aim})

    basis: list[str] = []
    if formal:
        basis.append("formal course-specific learning outcomes")
    if assessment_count:
        basis.append("course-specific assessment objectives")
    if aim_proxy:
        basis.append("explicit intended skills in the course aim")
    return {
        "available": bool(parts),
        "parts": parts,
        "basis": basis,
        "has_formal_learning_outcomes": bool(formal),
    }


def _academic_evaluation(home: dict[str, Any], candidate: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    """Score academic similarity independently from credit-overlap estimates.

    The established relative weights for content, topic coverage, outcomes and
    level are retained and renormalised over whichever dimensions are supported.
    ECTS content overlap and total ECTS volume remain visible as separate
    administrative/credit indicators and cannot suppress a semantic score.
    """
    host_ects = candidate.get("ects")

    def explicit_level(course: dict[str, Any]) -> str | None:
        direct_level = str(course.get("academic_level") or "").strip()
        selected = course.get("degree_programme_selected") or course.get("degree_program")
        programmes = course.get("degree_programmes") or []
        # A multi-programme UdL guide is ambiguous until the student selects
        # the programme they belong to. Never pick whichever programme appears
        # first (or whichever level happens to be detected first).
        if programmes and len(programmes) > 1 and not selected and not direct_level:
            return None
        texts = [direct_level]
        if selected:
            texts.append(str(selected))
            for item in programmes:
                if isinstance(item, dict):
                    label = " ".join(str(item.get(k) or "") for k in ("programme", "degree_programme", "name", "degree"))
                    if _norm_label(str(selected)) in _norm_label(label):
                        texts.append(label)
        elif len(programmes) == 1 and isinstance(programmes[0], dict):
            texts.append(" ".join(str(programmes[0].get(k) or "") for k in ("programme", "degree_programme", "name", "degree")))
        texts.extend(str(item.get("claim", "")) for item in course.get("qualification_level_evidence", []) if isinstance(item, dict))
        combined = _norm_label(" ".join(texts))
        if re.search(r"\b(master|masters|master's|master en|master in|master of|postgraduate|postgrau|postgrado|magister)\b", combined):
            return "Master's"
        if re.search(r"\b(bachelor|bachelor's|undergraduate|undergrad|grau en|grado en|grau universitari|grado universitario|double degree)\b", combined):
            return "Bachelor's"
        return None

    def topic_evidence(course: dict[str, Any]) -> list[str]:
        values: list[str] = []
        def add(value: Any) -> None:
            if isinstance(value, str):
                clean = re.sub(r"\s+", " ", value).strip()
                if clean and clean not in values:
                    values.append(clean)
        for value in course.get("topics") or []:
            add(value)
        for group in course.get("topic_groups") or []:
            if not isinstance(group, dict):
                continue
            add(group.get("title"))
            for value in group.get("subtopics") or []:
                add(value)
        for section in course.get("course_sections") or []:
            if not isinstance(section, dict) or not re.search(r"contingut|content|topic|program|syllabus", str(section.get("name") or ""), re.I):
                continue
            for block in section.get("blocks") or []:
                if not isinstance(block, dict):
                    continue
                add(block.get("text"))
                for value in block.get("items") or []:
                    add(value)
                for row in block.get("rows") or []:
                    if isinstance(row, (list, tuple)):
                        add("; ".join(str(cell) for cell in row if cell))
        return values

    def academic_text_present(course: dict[str, Any]) -> bool:
        return bool(
            str(course.get("course_aim") or "").strip()
            or _usable_academic_description(course)
            or topic_evidence(course)
            or course.get("assessment_objectives")
        )

    home_topic_evidence = topic_evidence(home)
    host_topic_evidence = topic_evidence(candidate)
    home_academic_text = academic_text_present(home)
    host_academic_text = academic_text_present(candidate)

    # Validate semantic dimensions against the actual evidence available in
    # both syllabi. A missing formal outcome or absent topic credit allocation
    # only removes that component, never the entire academic assessment.
    content = model.get("content_similarity") if home_academic_text and host_academic_text else None
    topics = model.get("topic_coverage") if home_topic_evidence and host_topic_evidence else None
    home_outcome_evidence = _course_outcome_evidence(home)
    host_outcome_evidence = _course_outcome_evidence(candidate)
    outcomes = model.get("outcomes_similarity") if home_outcome_evidence["available"] and host_outcome_evidence["available"] else None
    home_level, host_level = explicit_level(home), explicit_level(candidate)
    level = model.get("level_similarity") if home_level and host_level else None

    academic_components = {"content": content, "topics": topics, "outcomes": outcomes, "level": level}
    available = {key: value for key, value in academic_components.items() if value is not None}
    weight_total = sum(ACADEMIC_SIMILARITY_WEIGHTS[key] for key in available)
    effective_weights = {
        key: round(ACADEMIC_SIMILARITY_WEIGHTS[key] / weight_total * 100, 1)
        for key in available
    } if weight_total else {}
    enough_academic_evidence = bool(content is not None or topics is not None)
    score = (
        round(sum(float(value) * ACADEMIC_SIMILARITY_WEIGHTS[key] for key, value in available.items()) / weight_total)
        if weight_total and enough_academic_evidence else None
    )

    # Apply the requested qualitative anchors to the deterministic score so
    # the prose category and the structured result cannot contradict it.
    if score is None:
        relevance = "Insufficient evidence"
    elif score >= 70:
        relevance = "Strong relationship"
    elif score >= 55:
        relevance = "Meaningful relationship"
    elif score >= 20:
        relevance = "Limited relationship"
    else:
        relevance = "No meaningful relationship"

    # ECTS-overlap is not an input to academic similarity. It remains a separate
    # estimate with a separate status and method.
    estimate = model.get("overlapping_host_ects_estimate")
    low, high = model.get("overlapping_host_ects_min"), model.get("overlapping_host_ects_max")
    method = model.get("overlap_estimate_method", "Cannot reliably estimate")
    if method == "Model-based estimate" and estimate is not None and (low is None or high is None):
        estimate, method = None, "Cannot reliably estimate"
    if estimate is None and low is not None and high is not None:
        estimate = low
    if not enough_academic_evidence or relevance == "No meaningful relationship":
        # Do not let a credit claim override documented negligible or missing
        # academic content. Also enforce zero overlap for a negative judgement.
        if relevance == "No meaningful relationship":
            estimate, low, high = 0.0, 0.0, 0.0
            method = "Model-based estimate" if method != "Exact source allocation" else method
        elif not enough_academic_evidence:
            estimate = low = high = None
            method = "Cannot reliably estimate"

    ects_overlap_score = (
        round(100 * min(float(estimate), float(host_ects)) / float(host_ects), 1)
        if estimate is not None and host_ects else None
    )
    ects_volume_score = (
        _ects_score(float(home["ects"]), float(host_ects))
        if home.get("ects") is not None and host_ects is not None else None
    )
    ects_overlap_status = "Estimated" if any(value is not None for value in (estimate, low, high)) else "Not reliably estimable"
    ects_overlap_confidence = (
        "High" if method in {"Exact source allocation", "Calculated from documented hours"}
        else "Medium" if method == "Model-based estimate" and estimate is not None
        else "Low"
    )

    def side_completeness(course: dict[str, Any], topics_found: list[str], level_found: str | None) -> dict[str, bool]:
        return {
            "course_aim_or_description": bool(course.get("course_aim") or _usable_academic_description(course)),
            "structured_topics": bool(topics_found),
            "course_specific_outcome_or_skill_evidence": _course_outcome_evidence(course)["available"],
            "academic_level": bool(level_found),
        }

    home_completeness = side_completeness(home, home_topic_evidence, home_level)
    host_completeness = side_completeness(candidate, host_topic_evidence, host_level)
    completeness_available = sum(home_completeness.values()) + sum(host_completeness.values())
    completeness_total = len(home_completeness) + len(host_completeness)
    completeness_score = round(100 * completeness_available / completeness_total) if completeness_total else 0
    completeness_label = "High" if completeness_score >= 75 else "Moderate" if completeness_score >= 45 else "Limited"
    evidence_completeness = {
        "score": completeness_score,
        "label": completeness_label,
        "home": home_completeness,
        "candidate": host_completeness,
        "available_fields": [
            f"Home: {key.replace('_', ' ')}" for key, value in home_completeness.items() if value
        ] + [
            f"Candidate: {key.replace('_', ' ')}" for key, value in host_completeness.items() if value
        ],
        "missing_fields": [
            f"Home: {key.replace('_', ' ')}" for key, value in home_completeness.items() if not value
        ] + [
            f"Candidate: {key.replace('_', ' ')}" for key, value in host_completeness.items() if not value
        ],
    }

    # Confidence describes reliability of the comparison, never whether the
    # result is attractive. Rich, structured topics on both sides can support a
    # high-confidence low score even without an ECTS-overlap estimate.
    model_confidence = model.get("confidence", "Low")
    rich_topics_both = len(home_topic_evidence) >= 3 and len(host_topic_evidence) >= 3
    any_text_both = home_academic_text and host_academic_text
    if rich_topics_both and len(model.get("evidence", [])) >= 2:
        confidence = "High"
    elif any_text_both:
        confidence = "Medium" if model_confidence in {"Medium", "High"} else "Low"
    else:
        confidence = "Low"
    confidence_factors: list[str] = []
    if not home_topic_evidence or not host_topic_evidence:
        host_topic_status = str(candidate.get("topic_detail_status") or "").casefold()
        if not host_topic_evidence and "unavailable in supplied language version" in host_topic_status:
            confidence_factors.append(
                "The MENDELU source explicitly says course content has not been saved in the supplied language version. "
                "Detailed host topics therefore cannot be verified from this file; topic coverage is not assessed."
            )
        else:
            missing_side = "home" if not home_topic_evidence else "candidate" if not host_topic_evidence else "both"
            confidence_factors.append(f"Structured topic detail is not documented for the {missing_side} course; the comparison relies more heavily on course aims/descriptions.")
    if outcomes is None:
        missing_outcome_sides = [label for label, evidence in (("UdL", home_outcome_evidence), ("MENDELU", host_outcome_evidence)) if not evidence["available"]]
        confidence_factors.append(
            "Course-specific outcome or assessed-skill evidence is insufficient on "
            + (" and ".join(missing_outcome_sides) if missing_outcome_sides else "one or both sides")
            + "; the outcomes/skills component is excluded."
        )
    elif not (home_outcome_evidence["has_formal_learning_outcomes"] and host_outcome_evidence["has_formal_learning_outcomes"]):
        confidence_factors.append(
            "Outcomes similarity uses course-specific assessment objectives and/or explicit intended skills in course aims as proxy evidence; "
            "it is not a comparison of two separately enumerated formal learning-outcome lists."
        )
    if not (home_level and host_level):
        confidence_factors.append("A single comparable academic level is not established for both selected courses/programmes.")
    if ects_overlap_status != "Estimated":
        confidence_factors.append("No defensible source-supported estimate of the host ECTS tied to relevant material is available; this does not reduce the academic similarity score.")

    component_reasons: dict[str, str] = {}
    for key, value in academic_components.items():
        if value is not None:
            continue
        if key == "content":
            component_reasons[key] = "One or both courses lack a usable aim, genuine description, or other source-backed academic content." 
        elif key == "topics":
            host_topic_status = str(candidate.get("topic_detail_status") or "").casefold()
            if not host_topic_evidence and "unavailable in supplied language version" in host_topic_status:
                component_reasons[key] = (
                    "The MENDELU source explicitly states that course content has not been saved in the supplied language version. "
                    "The topic list may exist in another language version, but it cannot be verified from the document provided."
                )
            else:
                component_reasons[key] = "Structured topic evidence is unavailable on one or both sides."
        elif key == "outcomes":
            missing_outcome_sides = []
            if not home_outcome_evidence["available"]:
                missing_outcome_sides.append("UdL does not provide a separate learning-outcome list, course-specific assessment objectives, or explicit intended skills in its course aim")
            if not host_outcome_evidence["available"]:
                missing_outcome_sides.append("MENDELU does not provide a separate learning-outcome list or sufficiently specific assessed-skill / intended-skill statements")
            component_reasons[key] = (
                "The outcomes/assessed-skills component is not assessed because sufficiently specific course-level skill evidence is unavailable on "
                + (" and ".join(missing_outcome_sides) if missing_outcome_sides else "one or both sides")
                + ". General programme competencies are not treated as course-specific learning outcomes."
            )
        elif key == "level":
            programmes = home.get("degree_programmes") or []
            selected_programme = home.get("degree_programme_selected") or home.get("degree_program")
            if len(programmes) > 1 and not selected_programme and not home.get("academic_level"):
                component_reasons[key] = (
                    "The UdL guide lists multiple degree programmes and no applicable programme has been selected in course review. "
                    "Select the programme you are enrolled in so the app can establish the correct academic level; it will not guess from the first programme."
                )
            else:
                component_reasons[key] = "A single explicit academic level is not established for both selected courses/programmes."

    academic_sources_used: list[str] = []
    for course_label, course, topic_values in (("Home", home, home_topic_evidence), ("Candidate", candidate, host_topic_evidence)):
        for key, label in (("course_aim", "course aim"), ("topics", "structured topics"), ("topic_groups", "topic groups"),
                           ("learning_outcomes", "formal learning outcomes"),
                           ("programme_competencies", "programme competencies (context only)"),
                           ("assessment_objectives", "course-specific assessment objectives"),
                           ("course_sections", "course sections")):
            if course.get(key):
                value = f"{course_label}: {label}"
                if value not in academic_sources_used:
                    academic_sources_used.append(value)
        if _usable_academic_description(course):
            value = f"{course_label}: course description"
            if value not in academic_sources_used:
                academic_sources_used.append(value)
        skill_evidence = _course_outcome_evidence(course)
        for basis in skill_evidence["basis"]:
            value = f"{course_label}: {basis}"
            if value not in academic_sources_used:
                academic_sources_used.append(value)
        if topic_values and f"{course_label}: structured topic detail" not in academic_sources_used:
            academic_sources_used.append(f"{course_label}: structured topic detail")

    return {
        "academic_score": score,
        "academic_status": "Assessed" if score is not None else "Insufficient evidence",
        "academic_relevance": relevance,
        "academic_match_interpretation": {
            "Strong relationship": "Strong academic content relationship; plausible candidate for further review",
            "Meaningful relationship": "Meaningful academic overlap; review any important topic gaps",
            "Limited relationship": "Partial or low academic overlap; review topic coverage carefully",
            "No meaningful relationship": "Not a plausible academic match based on documented content",
            "Insufficient evidence": "Academic relationship cannot be established from the submitted evidence",
        }[relevance],
        "academic_components": academic_components,
        "academic_effective_weights": effective_weights,
        "academic_components_unavailable": [key for key, value in academic_components.items() if value is None],
        "academic_component_reasons": component_reasons,
        "academic_component_evidence": model.get("component_evidence", {}),
        "academic_evidence_sources_used": academic_sources_used,
        "academic_evidence_completeness": evidence_completeness,
        "academic_outcome_evidence_basis": {
            "home": home_outcome_evidence["basis"],
            "candidate": host_outcome_evidence["basis"],
            "home_formal_learning_outcomes": home_outcome_evidence["has_formal_learning_outcomes"],
            "candidate_formal_learning_outcomes": host_outcome_evidence["has_formal_learning_outcomes"],
            "is_proxy_comparison": outcomes is not None and not (home_outcome_evidence["has_formal_learning_outcomes"] and host_outcome_evidence["has_formal_learning_outcomes"]),
        },
        "confidence": confidence,
        "confidence_factors": confidence_factors,
        "ects_content_overlap_score": ects_overlap_score,
        "ects_volume_compatibility": ects_volume_score,
        "ects_overlap_status": ects_overlap_status,
        "ects_overlap_confidence": ects_overlap_confidence,
        "overlapping_host_ects_estimate": estimate,
        "overlapping_host_ects_min": low,
        "overlapping_host_ects_max": high,
        "overlap_estimate_method": method,
        "overlap_evidence": model.get("overlap_evidence", []),
        "overlap_methodology": model.get("overlap_methodology") or "Cannot reliably estimate from the submitted syllabus detail.",
        "home_content_coverage_pct": model.get("home_content_coverage_pct") if home_topic_evidence and host_topic_evidence else None,
        "host_course_relevance_pct": model.get("host_course_relevance_pct") if home_topic_evidence and host_topic_evidence else None,
    }


def _course_quality_warnings(course: dict[str, Any], side: str, index: int | None = None) -> list[str]:
    groups = course.get("topic_groups") or []
    topics = course.get("topics") or []
    sections = course.get("course_sections") or []
    subtopics = sum(len(group.get("subtopics", [])) for group in groups if isinstance(group, dict))
    topic_detail = len(topics) + len(groups) + subtopics
    desc_chars = len(str(course.get("course_aim") or _usable_academic_description(course) or "").strip())
    if not topic_detail:
        topic_detail = sum(len(block.get("items", [])) + int(bool(block.get("text"))) for section in sections
                          for block in section.get("blocks", []) if block.get("type") in {"list", "paragraph"})
    logger.info("Course data quality side=%s index=%s topics=%d groups=%d subtopics=%d outcomes=%d level=%s ects=%s hours=%s refs=%d description_chars=%d",
                side, index if index is not None else "home", len(topics), len(groups), subtopics,
                len(course.get("learning_outcomes") or []), bool(course.get("academic_level") or course.get("qualification_level_evidence") or course.get("degree_programmes")),
                course.get("ects") is not None, course.get("expected_student_hours") is not None,
                len(course.get("source_refs") or []), desc_chars)
    if not topic_detail and desc_chars < 80:
        return [f"{side} course has little structured academic-content detail; the semantic comparison may be unavailable or provisional."]
    if not _course_outcome_evidence(course)["available"]:
        return [f"{side} course does not document formal outcomes or sufficiently specific course-level assessed skills; the outcomes/skills dimension may remain unavailable."]
    return []


def build_semantic_comparison_payload(home: dict[str, Any], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the exact content/evidence payload serialized for semantic Gemini analysis."""
    relevant = ("name", "university", "course_code", "ects", "description", "course_aim",
                "degree_programme_selected", "degree_program",
                "course_aim_source_refs", "course_content_source_text", "course_content_source_refs", "topic_detail_status",
                "topics", "topics_source_refs", "topic_groups", "course_sections",
                "learning_outcomes", "learning_outcomes_source_refs", "programme_competencies", "programme_competencies_source_refs",
                "assessment_objectives", "assessment_components", "minimum_pass_requirements",
                "academic_level", "qualification_level_evidence", "degree_programmes", "prerequisites",
                "expected_student_hours", "workload_description", "workload_hours_scope", "source_refs",
                "mobility_status", "mobility_source_text", "mobility_conditions", "teaching_language_distribution")

    def strip_source_provenance(value: Any) -> Any:
        """Keep academic content in the model payload, but keep citation labels local.

        Source references are not needed for semantic judgement. The application
        retains the original parsed profiles and attaches those references after
        the model responds, which both prevents reference hallucination and avoids
        spending prompt tokens on long filenames/section labels.
        """
        if isinstance(value, dict):
            return {
                key: strip_source_provenance(item)
                for key, item in value.items()
                if key not in {"source_ref", "source_refs"} and not key.endswith("_source_refs")
            }
        if isinstance(value, list):
            return [strip_source_provenance(item) for item in value]
        return value

    def compact(course: dict[str, Any]) -> dict[str, Any]:
        record = {key: course[key] for key in relevant if key in course and course.get(key) not in (None, [], "")}
        if _description_is_assessment_or_workload(course, str(record.get("description") or "")):
            record.pop("description", None)
        record = strip_source_provenance(record)
        sections = []
        keep = re.compile(r"contingut|content|contenido|topic|program|outcome|objectiu|objective|resultat|workload|càrrega|credit|ects", re.I)
        for section in course.get("course_sections", []):
            if not keep.search(section.get("name", "")):
                continue
            blocks = []
            for block in section.get("blocks", []):
                if block.get("type") != "table" or re.search(r"topic|contingut|content|credit|crèdit|ects|hour|hora", " ".join(block.get("headers", [])), re.I):
                    blocks.append(block)
            if blocks:
                sections.append({"name": section.get("name"), "blocks": blocks})
        if sections:
            record["course_sections"] = sections
        if course.get("topic_ects_evidence"):
            record["topic_ects_evidence"] = course["topic_ects_evidence"]
        record["field_availability"] = _field_availability(course)
        return record

    return {"home": compact(home), "candidates": [compact(item) for item in candidates]}


def _course_evidence_refs(course: dict[str, Any], dimensions: tuple[str, ...]) -> list[str]:
    """Return existing, source-authored references relevant to evidence dimensions.

    This function never creates reference strings. It only selects references
    already attached to the parsed course or its source-backed fields.
    """
    refs: list[str] = []

    def add(values: Any) -> None:
        if isinstance(values, str):
            values = [values]
        if isinstance(values, list):
            for value in values:
                if isinstance(value, str) and value and value not in refs:
                    refs.append(value)

    field_aliases = {
        "description": ("description_source_refs",),
        "course_aim": ("course_aim_source_refs",),
        "topics": ("topics_source_refs", "course_content_source_refs"),
        "topic_groups": ("topics_source_refs", "course_content_source_refs"),
        "course_sections": ("course_content_source_refs",),
        "learning_outcomes": ("learning_outcomes_source_refs",),
        "programme_competencies": ("programme_competencies_source_refs",),
        "assessment_objectives": ("assessment_objectives_source_refs",),
        "academic_level": ("qualification_level_source_refs",),
        "qualification_level_evidence": ("qualification_level_source_refs",),
        "degree_programmes": ("degree_programmes_source_refs",),
        "ects": ("ects_source_refs",),
        "topic_ects_evidence": ("topic_ects_source_refs", "topics_source_refs"),
        "expected_student_hours": ("workload_source_refs",),
        "workload_description": ("workload_source_refs",),
    }
    for dimension in dimensions:
        for key in field_aliases.get(dimension, (f"{dimension}_source_refs",)):
            add(course.get(key))
        if dimension in {"topic_groups", "course_sections"}:
            for group in course.get("topic_groups") or []:
                if isinstance(group, dict):
                    add(group.get("source_ref"))
                    add(group.get("source_refs"))
            for section in course.get("course_sections") or []:
                if isinstance(section, dict):
                    add(section.get("source_ref"))
                    add(section.get("source_refs"))
        if dimension in {"qualification_level_evidence", "degree_programmes"}:
            for record in course.get(dimension) or []:
                if isinstance(record, dict):
                    add(record.get("source_refs"))
                    add(record.get("source_ref"))
        if dimension == "topic_ects_evidence":
            for record in course.get("topic_ects_evidence") or []:
                if isinstance(record, dict):
                    add(record.get("source_refs"))
                    add(record.get("source_ref"))
    # Some parsers expose only section-level references. Use these only when
    # specific field references are absent, and keep the original labels intact.
    if not refs:
        patterns = []
        if any(value in dimensions for value in ("topics", "topic_groups", "course_sections")):
            patterns.append(r"topic|content|contingut|syllabus|table")
        if any(value in dimensions for value in ("course_aim", "description")):
            patterns.append(r"aim|description|course information|overview|objective")
        if any(value in dimensions for value in ("learning_outcomes",)):
            patterns.append(r"outcome|learning")
        if any(value in dimensions for value in ("academic_level", "qualification_level_evidence", "degree_programmes")):
            patterns.append(r"degree|programme|program|metadata|level")
        if any(value in dimensions for value in ("ects", "topic_ects_evidence")):
            patterns.append(r"credit|ects|topic|content")
        if any(value in dimensions for value in ("expected_student_hours", "workload_description")):
            patterns.append(r"workload|hour|hours|total student")
        if patterns:
            expression = re.compile("|".join(patterns), re.I)
            add([ref for ref in course.get("source_refs") or [] if expression.search(ref)])
    canonical_refs = set(course.get("source_refs") or [])
    if canonical_refs:
        refs = [ref for ref in refs if ref in canonical_refs]
    else:
        refs = []
    return refs


def _bind_semantic_evidence_refs(item: dict[str, Any], home: dict[str, Any], candidate: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    """Attach only existing relevant source refs to otherwise unreferenced claims.

    Gemini sometimes returns a compact evidence string instead of the full
    EvidencePoint object. The shape normalizer converts it to a claim; this step
    attaches the actual field-level references supplied in the course profiles.
    Claims with no relevant source reference are dropped rather than cited to an
    invented or unrelated source.
    """
    component_dimensions = {
        "content_similarity": ("course_aim", "description", "topics", "course_sections", "assessment_objectives", "programme_competencies"),
        "topic_coverage": ("topics", "topic_groups", "course_sections"),
        "outcomes_similarity": ("learning_outcomes", "assessment_objectives", "course_aim"),
        "level_similarity": ("academic_level", "qualification_level_evidence", "degree_programmes"),
        "ects_compatibility": ("ects", "topic_ects_evidence"),
    }

    def merge_refs(dimensions: tuple[str, ...]) -> list[str]:
        return list(dict.fromkeys(
            _course_evidence_refs(home, dimensions) + _course_evidence_refs(candidate, dimensions)
        ))

    reference_repairs: list[dict[str, Any]] = []

    def process(points: Any, path: str, refs: list[str]) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        if not isinstance(points, list):
            return kept
        for index, point in enumerate(points):
            if not isinstance(point, dict):
                continue
            existing = point.get("source_refs") or []
            if isinstance(existing, str):
                existing = [existing]
            if existing:
                point["source_refs"] = existing
                kept.append(point)
            elif refs:
                point["source_refs"] = list(refs[:8])
                kept.append(point)
                reference_repairs.append({"path": f"{path}[{index}]", "action": "attached_existing_field_refs", "source_refs": list(refs[:8])})
            else:
                reference_repairs.append({"path": f"{path}[{index}]", "action": "dropped_unreferenced_claim"})
        return kept

    item["evidence"] = process(item.get("evidence", []), "evidence", merge_refs((
        "course_aim", "description", "topics", "topic_groups", "course_sections",
        "learning_outcomes", "programme_competencies", "assessment_objectives",
    )))

    overlap_refs = merge_refs(("topic_ects_evidence", "topics", "topic_groups", "course_sections", "ects", "expected_student_hours", "workload_description"))
    item["overlap_evidence"] = process(item.get("overlap_evidence", []), "overlap_evidence", overlap_refs)
    has_ects_estimate = any(item.get(key) is not None for key in ("overlapping_host_ects_estimate", "overlapping_host_ects_min", "overlapping_host_ects_max"))
    if has_ects_estimate and (not item["overlap_evidence"] or not str(item.get("overlap_methodology") or "").strip()):
        item["overlapping_host_ects_estimate"] = None
        item["overlapping_host_ects_min"] = None
        item["overlapping_host_ects_max"] = None
        item["overlap_estimate_method"] = "Cannot reliably estimate"
        item["overlap_methodology"] = "The model did not return both a source-cited evidence basis and a clear methodology sufficient to retain an ECTS-overlap estimate. Academic similarity is evaluated separately."
        reference_repairs.append({"path": "overlap_evidence", "action": "cleared_unsupported_ects_estimate"})

    component_evidence = item.get("component_evidence") or {}
    if isinstance(component_evidence, dict):
        validated_components: dict[str, list[dict[str, Any]]] = {}
        for dimension, points in component_evidence.items():
            refs = merge_refs(component_dimensions.get(dimension, ("course_aim", "description", "topics", "course_sections")))
            cleaned = process(points, f"component_evidence.{dimension}", refs)
            if cleaned:
                validated_components[dimension] = cleaned
        item["component_evidence"] = validated_components

    diagnostics.setdefault("evidence_reference_repairs", []).extend(reference_repairs)


def _synthesize_semantic_explanation(item: dict[str, Any], home: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Create a transparent local narrative when Gemini omits explanation prose."""
    existing = item.get("explanation")
    if isinstance(existing, str) and existing.strip():
        item["explanation_origin"] = "Gemini"
        return existing.strip()

    sections: list[str] = [
        "Gemini did not return a narrative explanation; this summary was assembled locally from its validated structured fields."
    ]
    direct = item.get("overlap_topics") or []
    partial = item.get("partial_overlap_topics") or []
    missing = item.get("missing_topics") or []
    unrelated = item.get("unrelated_areas") or []
    if direct:
        sections.append("Directly overlapping content: " + "; ".join(str(value) for value in direct[:8]) + ".")
    if partial:
        sections.append("Partially related content: " + "; ".join(str(value) for value in partial[:8]) + ".")
    if missing:
        sections.append("Important home-course content not documented in the host syllabus: " + "; ".join(str(value) for value in missing[:8]) + ".")
    if unrelated:
        sections.append("Host-course areas without a clear relationship to the home course: " + "; ".join(str(value) for value in unrelated[:8]) + ".")
    if len(sections) == 1:
        label = item.get("academic_relevance") or "Insufficient evidence"
        confidence = item.get("confidence") or "Low"
        sections.append(f"The structured assessment returned '{label}' with {confidence.lower()} confidence, but did not provide enough topic-level explanation for a fuller narrative. Manual academic review is recommended.")
    item["explanation_origin"] = "Locally synthesized from validated Gemini fields"
    return " ".join(sections)


def _academic_relevance_from_semantic_score(score: float | None) -> str:
    """Derive the qualitative label locally so it cannot contradict the final score."""
    if score is None:
        return "Insufficient evidence"
    if score >= 70:
        return "Strong relationship"
    if score >= 55:
        return "Meaningful relationship"
    if score >= 20:
        return "Limited relationship"
    return "No meaningful relationship"


def _course_semantic_evidence_summary(course: dict[str, Any]) -> str:
    parts: list[str] = []
    if course.get("course_aim"):
        parts.append("course aim")
    elif _usable_academic_description(course):
        parts.append("course description")
    topic_count = len(course.get("topics") or [])
    topic_count += sum(1 + len(group.get("subtopics") or []) for group in course.get("topic_groups") or [] if isinstance(group, dict))
    if topic_count:
        parts.append(f"{topic_count} structured topic item(s)")
    if course.get("learning_outcomes"):
        parts.append("formal learning outcomes")
    if _course_outcome_evidence(course)["available"]:
        parts.append("course-specific outcome/assessed-skill evidence")
    if course.get("programme_competencies"):
        parts.append("programme-level competencies (context only)")
    return ", ".join(parts) or "limited academic information"


def _build_local_semantic_evidence(
    item: dict[str, Any], home: dict[str, Any], candidate: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Create evidence records and bind references from parsed source profiles, never from Gemini.

    The model only identifies overlaps/gaps as short strings. The application
    owns provenance, so Gemini is no longer asked to manufacture nested
    EvidencePoint objects or reproduce long source-reference labels.
    """
    dimensions = {
        "content_similarity": ("course_aim", "description", "topics", "topic_groups", "course_sections", "assessment_objectives", "programme_competencies"),
        "topic_coverage": ("topics", "topic_groups", "course_sections"),
        "outcomes_similarity": ("learning_outcomes", "assessment_objectives", "course_aim"),
        "level_similarity": ("academic_level", "qualification_level_evidence", "degree_programmes"),
        "ects_compatibility": ("ects",),
    }

    def refs_for(course: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
        return _course_evidence_refs(course, keys)

    def record(claim: str, refs: list[str]) -> dict[str, Any] | None:
        clean_refs = list(dict.fromkeys(str(ref) for ref in refs if ref))[:12]
        if not clean_refs:
            return None
        return {"claim": claim, "source_refs": clean_refs}

    home_summary = _course_semantic_evidence_summary(home)
    host_summary = _course_semantic_evidence_summary(candidate)
    home_academic_refs = refs_for(home, dimensions["content_similarity"])
    host_academic_refs = refs_for(candidate, dimensions["content_similarity"])
    evidence: list[dict[str, Any]] = []
    for side, summary, refs in (("Home-course", home_summary, home_academic_refs),
                                ("Host-course", host_summary, host_academic_refs)):
        point = record(f"{side} source material supplied for the comparison includes {summary}.", refs)
        if point:
            evidence.append(point)

    # Add topic-level evidence statements with references taken exclusively
    # from the real source profiles. Each claim type is kept distinct.
    home_topic_refs = refs_for(home, dimensions["topic_coverage"])
    host_topic_refs = refs_for(candidate, dimensions["topic_coverage"])
    host_topic_detail_unavailable = "unavailable in supplied language version" in str(candidate.get("topic_detail_status") or "").casefold()
    has_structured_topic_comparison = (
        bool(home.get("topics") or home.get("topic_groups"))
        and bool(candidate.get("topics") or candidate.get("topic_groups"))
        and not host_topic_detail_unavailable
    )
    if has_structured_topic_comparison:
        match_refs = home_topic_refs + host_topic_refs
    else:
        # If a candidate has no verifiable topic list, conceptual matches are
        # supported by the home topic source and the candidate course-aim source.
        match_refs = home_topic_refs + refs_for(candidate, ("course_aim",))
    home_skill = _course_outcome_evidence(home)
    host_skill = _course_outcome_evidence(candidate)
    for side, skill, refs in (("Home-course", home_skill, refs_for(home, dimensions["outcomes_similarity"])),
                              ("Host-course", host_skill, refs_for(candidate, dimensions["outcomes_similarity"]))):
        if skill["available"]:
            basis = ", ".join(skill["basis"])
            point = record(f"{side} course-specific outcome/skill evidence is based on {basis}.", refs)
            if point:
                evidence.append(point)
    for topic in item.get("overlap_topics") or []:
        claim = (
            f"Direct topic overlap identified: {topic}." if has_structured_topic_comparison
            else f"Conceptual relationship identified from available course aims: {topic}."
        )
        point = record(claim, match_refs)
        if point:
            evidence.append(point)
    for topic in item.get("partial_overlap_topics") or []:
        claim = (
            f"Partial topic relationship identified: {topic}." if has_structured_topic_comparison
            else f"Partial conceptual relationship identified from course-aim/topic evidence: {topic}."
        )
        point = record(claim, match_refs)
        if point:
            evidence.append(point)
    host_topic_status = str(candidate.get("topic_detail_status") or "").casefold()
    host_topics_unavailable_in_language = "unavailable in supplied language version" in host_topic_status
    for topic in item.get("missing_topics") or []:
        if host_topics_unavailable_in_language:
            claim = (
                "Home-course topic not evidenced in the supplied MENDELU language version; "
                "the source states that course content has not been saved in this version: " + str(topic) + "."
            )
        else:
            claim = f"Home-course topic not documented in the supplied host course content: {topic}."
        point = record(claim, home_topic_refs + host_topic_refs)
        if point:
            evidence.append(point)
    for topic in item.get("unrelated_areas") or []:
        point = record(f"Host-course area without a clear relationship to the home syllabus: {topic}.", host_topic_refs)
        if point:
            evidence.append(point)

    component_evidence: dict[str, list[dict[str, Any]]] = {}
    component_labels = {
        "content_similarity": "course aims, descriptions, topics and related academic material",
        "topic_coverage": "structured topic lists and topic hierarchies",
        "outcomes_similarity": "formal outcomes, course-specific assessment objectives and explicit intended skills in course aims",
        "level_similarity": "explicit qualification-level evidence",
        "ects_compatibility": "official total ECTS values",
    }
    for dimension, keys in dimensions.items():
        points: list[dict[str, Any]] = []
        for side, course in (("Home-course", home), ("Host-course", candidate)):
            if (dimension == "topic_coverage" and side == "Host-course"
                    and "unavailable in supplied language version" in str(course.get("topic_detail_status") or "").casefold()):
                claim = (
                    "Host-course source explicitly states that detailed course content is unavailable in the supplied language version; "
                    "topic coverage cannot be verified from this input."
                )
            else:
                claim = f"{side} source profile includes {component_labels[dimension]} used for this dimension."
            point = record(claim, refs_for(course, keys))
            if point:
                points.append(point)
        if points:
            component_evidence[dimension] = points
    return evidence, component_evidence


def _semantic_comparison(home: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each host candidate in an isolated, compact Gemini request.

    This deliberately avoids asking Gemini to serialize a large multi-candidate
    report. For each candidate, the model returns only numerical judgements,
    short topic lists and optional prose. Provenance, evidence objects,
    qualitative labels and final result structures are built locally from the
    parsed course profiles and validated with Pydantic.
    """
    if not candidates:
        return []

    quality_warnings = [_course_quality_warnings(home, "Home")]
    quality_warnings.extend(_course_quality_warnings(item, "Candidate", i + 1) for i, item in enumerate(candidates))
    aggregate_diagnostics: dict[str, Any] = {
        "semantic_contract": "single_candidate_compact_judgement_v2",
        "provenance_mode": "source_refs_built_locally",
        "request_strategy": "one_home_course_and_one_host_candidate_per_request",
        "candidate_request_count": len(candidates),
        "candidate_requests": [],
        "course_quality_warnings": quality_warnings,
    }

    prompt_prefix = """Return exactly one JSON object for the single host candidate in the input.
Do not return Markdown, source references, evidence objects, extra commentary, an array, or multiple JSON documents.
The response must contain only these fields:
- content_similarity: number from 0 to 100, or null only when neither overlap nor lack of overlap can be assessed
- topic_coverage: number from 0 to 100, or null when either syllabus lacks usable topic evidence
- outcomes_similarity: number from 0 to 100, or null unless both sides provide course-specific outcome/skill evidence (formal learning outcomes, course-specific assessment objectives, or explicit learner skill statements in the course aim)
- level_similarity: number from 0 to 100, or null unless both academic levels are explicit
- ects_compatibility: number from 0 to 100, or null unless both total ECTS values are known; this is total-volume compatibility only
- home_content_coverage_pct: number from 0 to 100 or null
- host_course_relevance_pct: number from 0 to 100 or null
- overlap_topics: array of short strings describing direct topic overlap
- partial_overlap_topics: array of short strings describing partial or conceptual overlap
- missing_topics: array of important home-course topics not evidenced in the supplied host material; if `topic_detail_status` says the detailed content is unavailable in the supplied language version, do not claim those topics are absent from the whole course and phrase the gaps as not verifiable from that version
- unrelated_areas: array of host topics without a clear relationship to the home course
- outcome_differences: array of concise differences between formal learning outcomes or course-specific assessed/intended skills, or [] when not assessable
- difficulty: exactly `Low`, `Medium`, `High` or `Unknown`
- difficulty_reasons: array of short source-grounded reasons
- workload: exactly `Low`, `Medium`, `High` or `Unknown`
- workload_reasons: array of short source-grounded reasons
- confidence: exactly `High`, `Medium` or `Low`
- challenges: array of practical or academic caveats grounded in the supplied profiles
- explanation: concise explanation of 2–4 sentences, or null if a narrative cannot be supported

Do not return any other fields. In particular, do NOT return `candidate_index`, `evidence`, `component_evidence`, `overlap_evidence`, `source_refs`, `academic_relevance`, `overlap_estimate_method`, or host overlapping ECTS estimates. The application constructs references and evidence records from the actual source profiles and calculates qualitative labels from the final local score. The application does not ask Gemini to invent credit allocations.

ACADEMIC JUDGEMENT RULES
Compare the UdL home course with the one supplied host candidate using only the supplied course profiles. Ignore title similarity as proof; do not use memorised course equivalences. Consider direct and conceptual overlap, different terminology for equivalent concepts, foundational knowledge, related methods and skills, partial topic coverage, depth/level differences and important gaps. A broad shared discipline is not enough to claim a match.
Use course aims, genuine descriptions, structured topics, topic subtopics, course sections, formal learning outcomes and course-specific assessment objectives. Keep evidence types distinct: formal learning outcomes are strongest; course-specific assessment objectives are valid assessed-skill evidence; a course aim can be used as outcome/skill proxy only when it explicitly states what students will learn, acquire, design, implement, evaluate, explain or be able to do. Do not treat general programme competencies as course-specific outcomes. If outcome similarity uses assessment objectives or course-aim proxies rather than formal learning-outcome lists, state that qualification in the explanation/challenges. Ignore any generic description field that merely repeats an assessment label or exam format. Accept topics from either `topics`, `topic_groups` or structured course sections. Never claim a topic exists in a syllabus if it is absent. When the supplied host-language version explicitly says that course content has not been saved or is unavailable, state only that a topic is not evidenced in that supplied language version; do not imply that it is absent from the full course.
The content_similarity score means estimated academic content similarity, not official credit recognition. Use these anchors consistently: 85–100 very strong, 70–84 strong, 55–69 meaningful, 40–54 partial, 20–39 low, 0–19 negligible. A detailed syllabus with no meaningful overlap should get a low score with potentially high confidence, not Insufficient evidence. Use Insufficient evidence only when the material is too incomplete to establish either overlap or lack of overlap.
Confidence is independent of score magnitude. A well-documented low match can have high confidence; sparse or ambiguous content should have lower confidence.
Do not estimate overlapping host ECTS. Total ECTS volume compatibility is not topic overlap. Do not invent topic credit allocations, hours or recognition decisions.
For UdL, use the subject's topic structure and preserve the activity association of assessment objectives; these objectives may support the assessed-skills comparison without being relabelled as a formal outcomes list. For academic level, use only `degree_programme_selected` (or `degree_program` when manually entered) from a multi-programme UdL guide; do not choose from the unselected programme list. For the MENDELU profile, use a combined aim/outcomes prose field as a course aim if the source does not separate them, and use it as outcome proxy only when it contains explicit learner skill statements. Do not fabricate detailed topic lists when only an aim is available. Preserve the source's level of specificity.

INPUT JSON:
"""

    analyses: list[dict[str, Any]] = []
    aggregate_payload_chars = 0
    aggregate_payload_kb = 0.0

    for i, candidate_item in enumerate(candidates):
        comparison_data = build_semantic_comparison_payload(home, [candidate_item])
        single_candidate_payload = {
            "home": comparison_data["home"],
            "host_candidate": comparison_data["candidates"][0],
            "candidate_number": i + 1,
        }
        serialized = json.dumps(single_candidate_payload, ensure_ascii=False)
        payload_chars, payload_kb = _log_payload_diagnostics("semantic_comparison", serialized, 1)
        aggregate_payload_chars += payload_chars
        aggregate_payload_kb += payload_kb
        prompt = prompt_prefix + serialized
        prompt = prompt.replace("INPUT JSON:", f"{PRACTICAL_TONE_INSTRUCTIONS}\nINPUT JSON:")

        call_diagnostics: dict[str, Any] = {
            "candidate_index": i,
            "candidate_name": candidate_item.get("name"),
            "payload_fields": {
                "home": sorted(comparison_data["home"].keys()),
                "candidate": sorted(comparison_data["candidates"][0].keys()),
            },
            "payload_field_availability": {
                "home": comparison_data["home"]["field_availability"],
                "candidate": comparison_data["candidates"][0]["field_availability"],
            },
        }
        raw_item = _gemini_generate(
            prompt, SemanticCandidateJudgement, phase="semantic_comparison", candidate_count=1,
            payload_chars=payload_chars, payload_kb=payload_kb, diagnostics=call_diagnostics,
            use_response_schema=True,
        )
        if not isinstance(raw_item, dict):
            raise GeminiAnalysisError("invalid_response")

        item = dict(raw_item)
        item["candidate_index"] = i
        for score_key in ("content_similarity", "outcomes_similarity", "topic_coverage", "level_similarity",
                          "ects_compatibility", "home_content_coverage_pct", "host_course_relevance_pct"):
            score_value = item.get(score_key)
            if score_value is not None and not 0 <= float(score_value) <= 100:
                raise GeminiAnalysisError("invalid_response")

        item["academic_relevance"] = _academic_relevance_from_semantic_score(item.get("content_similarity"))
        item["overlapping_host_ects_estimate"] = None
        item["overlapping_host_ects_min"] = None
        item["overlapping_host_ects_max"] = None
        item["overlap_estimate_method"] = "Cannot reliably estimate"
        item["overlap_methodology"] = (
            "No host ECTS overlap is estimated by the semantic judgement. The supplied course profiles do not establish "
            "a defensible topic-specific credit allocation for this candidate; total ECTS volume is reported separately."
        )
        item["overlap_evidence"] = []
        item["evidence"], item["component_evidence"] = _build_local_semantic_evidence(item, home, candidate_item)
        item["explanation"] = _synthesize_semantic_explanation(item, home, candidate_item)
        try:
            validated = CandidateAnalysis.model_validate(item)
        except ValidationError as exc:
            summary = "; ".join(
                f"{'.'.join(str(part) for part in error.get('loc', ())) or 'response'}: {error.get('type', 'validation_error')}"
                for error in exc.errors(include_input=False)[:8]
            )
            call_diagnostics["candidate_validation_errors"] = summary
            raise GeminiAnalysisError(
                "invalid_response",
                f"phase=semantic_comparison; candidate_index={i}; validation_issues={summary}",
            ) from exc

        allowed_refs = set(home.get("source_refs", [])) | set(candidate_item.get("source_refs", []))
        for dimension_keys in (
            ("course_aim", "description", "topics", "topic_groups", "course_sections", "assessment_objectives", "programme_competencies"),
            ("topics", "topic_groups", "course_sections"),
            ("learning_outcomes",),
            ("academic_level", "qualification_level_evidence", "degree_programmes"),
            ("ects",),
        ):
            allowed_refs.update(_course_evidence_refs(home, dimension_keys))
            allowed_refs.update(_course_evidence_refs(candidate_item, dimension_keys))
        explanation_origin = item.get("explanation_origin", "Gemini")
        for point in validated.evidence:
            if not point.source_refs or any(ref not in allowed_refs for ref in point.source_refs):
                raise GeminiAnalysisError("invalid_response")
        if any(value is not None for value in (validated.overlapping_host_ects_estimate,
                                                validated.overlapping_host_ects_min,
                                                validated.overlapping_host_ects_max)):
            raise GeminiAnalysisError("invalid_response")

        validated_item = validated.model_dump()
        validated_item["explanation_origin"] = explanation_origin
        call_diagnostics.update({
            "semantic_contract": "single_candidate_compact_judgement_v2",
            "provenance_mode": "source_refs_built_locally",
            "response_status": "compact_judgement_validated",
            "evidence_origin": "built_locally_from_parsed_source_references",
            "ects_overlap_estimate": "not_requested_from_model; unavailable unless a separate source-based method is implemented",
        })
        aggregate_diagnostics["candidate_requests"].append(call_diagnostics)
        validated_item["request_diagnostics"] = call_diagnostics
        analyses.append(validated_item)

    aggregate_diagnostics["aggregate_payload_chars"] = aggregate_payload_chars
    aggregate_diagnostics["aggregate_payload_kb"] = round(aggregate_payload_kb, 1)
    aggregate_diagnostics["status"] = "all_candidate_judgements_validated"
    # Store aggregate diagnostics on every result for export/debugging while keeping
    # each candidate's individual request diagnostics available separately.
    for analysis in analyses:
        analysis["comparison_batch_diagnostics"] = aggregate_diagnostics
    return analyses


def _demo_analysis(home: dict[str, Any], candidate: dict[str, Any], index: int) -> dict[str, Any]:
    return {"candidate_index": index, "content_similarity": None, "outcomes_similarity": None, "topic_coverage": None, "level_similarity": None, "ects_compatibility": None,
        "academic_relevance": "Insufficient evidence", "overlapping_host_ects_estimate": None, "overlapping_host_ects_min": None, "overlapping_host_ects_max": None,
        "overlap_estimate_method": "Cannot reliably estimate", "home_content_coverage_pct": None, "host_course_relevance_pct": None,
        "overlap_methodology": "Demo mode does not perform semantic syllabus comparison or ECTS credit estimation.",
        "overlap_topics": [], "partial_overlap_topics": [], "missing_topics": [], "unrelated_areas": [], "outcome_differences": [],
        "explanation": "Deterministic demo mode does not estimate academic compatibility. Use live Gemini analysis for evidence-based semantic comparison.",
        "difficulty": "Unknown", "difficulty_reasons": [], "workload": "Unknown", "workload_reasons": [],
        "challenges": ["Academic compatibility and overlapping ECTS cannot be reliably estimated in demo mode."], "evidence": [], "confidence": "Low"}


def analyze_courses(home: dict[str, Any], candidates: list[dict[str, Any]], prefs: Preferences, use_gemini: bool = True) -> tuple[list[dict[str, Any]], str]:
    if not candidates:
        raise ValueError("Provide at least one MENDELU candidate course.")
    semantic = _semantic_comparison(home, candidates) if use_gemini else [_demo_analysis(home, candidate, i) for i, candidate in enumerate(candidates)]
    mode = f"Live Gemini semantic analysis · {_gemini_model()}" if use_gemini else "Deterministic demo mode · no live Gemini semantic compatibility or overlapping ECTS estimate"
    results = []
    for i, (course, model) in enumerate(zip(candidates, semantic)):
        academic = _academic_evaluation(home, course, model)
        suitability_course = dict(course)
        if model.get("workload") in {"Low", "Medium", "High"} and model.get("workload_reasons"):
            suitability_course["workload_level"] = model["workload"]
        workload_comparison = _workload_comparison(home, course)
        practical_profile = _practical_profile(home, course, workload_comparison)
        suitability, preference_notes, suitability_detail = _preference_fit_details(
            suitability_course, prefs, academic["academic_score"] if academic["academic_score"] is not None else 50, home)
        mobility_penalty = 15 if course.get("mobility_status") == "Not recommended" else 0
        suitability = max(0, suitability - mobility_penalty) if suitability is not None else None
        academic_weight = .75 if "Prioritise" in prefs.priority else .65 if "Balance" in prefs.priority else .55
        utility = (round(academic["academic_score"] * academic_weight + suitability * (1-academic_weight))
                   if academic["academic_score"] is not None and suitability is not None else academic["academic_score"] if academic["academic_score"] is not None else None)
        suitability_provisional = bool(suitability is not None and suitability_detail.get("requested_count", 0) > suitability_detail.get("evaluated_count", 0))
        utility_basis = ("Academic compatibility and provisional Erasmus suitability (only some selected criteria could be evaluated)" if academic["academic_score"] is not None and suitability_provisional
                         else "Academic compatibility and Erasmus suitability" if academic["academic_score"] is not None and suitability is not None
                         else "Academic compatibility only; no selected preference criteria could be assessed" if academic["academic_score"] is not None
                         else "Unavailable without an academic compatibility score")
        min_ects = float(prefs.min_ects or 0)
        course_ects = course.get("ects")
        eligibility: bool | None = True
        eligibility_reason = None
        mobility_blocked = course.get("mobility_status") == "Cannot be taken during mobility"
        if mobility_blocked:
            eligibility, eligibility_reason = False, "The syllabus explicitly says this course cannot be taken during mobility."
        elif prefs.hard_min_ects and min_ects > 0:
            if course_ects is None:
                eligibility, eligibility_reason = None, f"Cannot verify: candidate ECTS is not specified (minimum {min_ects:g})."
            elif float(course_ects) < min_ects:
                eligibility, eligibility_reason = False, f"Below mandatory minimum: {float(course_ects):g} ECTS (minimum {min_ects:g})."
        missing = [label for key, label in (("ects", "ECTS credits"), ("learning_outcomes", "learning outcomes"), ("topics", "course topics"), ("assessment_methods", "assessment method"), ("teaching_language", "teaching language"), ("semester", "semester")) if not course.get(key)]
        attend = attendance_details(course)
        warnings = list(model.get("challenges", [])) + list(preference_notes)
        warnings.extend(model.get("data_quality_warnings", []))
        if course.get("mobility_status") == "Not recommended":
            warnings.append("MENDELU marks this course as not recommended for mobility students.")
        elif course.get("mobility_status") == "Available with conditions":
            condition_text = course.get("mobility_conditions") or course.get("mobility_source_text")
            warnings.append("Available during mobility subject to prior/lecturer conditions." + (f" Source wording: {condition_text}" if condition_text else ""))
        elif course.get("mobility_status") == "Unknown":
            warnings.append("Mobility availability is not stated in the syllabus.")
        if eligibility_reason:
            warnings.append(eligibility_reason)
        if missing:
            warnings.append("Missing course information: " + ", ".join(missing) + ".")
        if attend["scope"].startswith("general"):
            warnings.append("Course-specific attendance rules are not stated; the general MENDELU guideline needs confirmation with the lecturer.")
        if academic["academic_status"] == "Insufficient evidence":
            warnings.append("Insufficient evidence to calculate a reliable academic compatibility score.")
        if suitability_detail["status"] == "Cannot verify":
            warnings.append("Cannot verify the selected Erasmus preferences from the available course information.")
        results.append({"candidate_index": i, "name": course.get("name") or f"Candidate {i+1}", "ects": course_ects,
            **academic,
            "suitability_score": max(0, min(100, round(suitability))) if suitability is not None else None,
            "suitability_assessment": suitability_detail,
            "preference_fit_details": suitability_detail,
            "utility_score": max(0, min(100, round(utility))) if utility is not None else None,
            "utility_basis": utility_basis,
            "difficulty": model.get("difficulty", "Unknown"), "difficulty_reasons": model.get("difficulty_reasons", []), "workload": model.get("workload", "Unknown"), "workload_reasons": model.get("workload_reasons", []),
            "mobility_status": course.get("mobility_status", "Unknown"),
            "mobility_conditions": course.get("mobility_conditions") or (course.get("mobility_source_text") if course.get("mobility_status") == "Available with conditions" else None),
            "mobility_source_text": course.get("mobility_source_text"), "mobility_penalty": mobility_penalty,
            "workload_comparison": workload_comparison, "practical_profile": practical_profile,
            "assessment": "; ".join(course.get("assessment_methods", [])) or "Not specified", "attendance": attend,
            "excluded": eligibility is not True, "eligible": eligibility, "eligibility_reason": eligibility_reason,
            "explanation": model.get("explanation", ""), "explanation_origin": model.get("explanation_origin", "Gemini"), "overlap_topics": model.get("overlap_topics", []),
            "partial_overlap_topics": model.get("partial_overlap_topics", []), "missing_topics": model.get("missing_topics", []),
            "unrelated_areas": model.get("unrelated_areas", []), "outcome_differences": model.get("outcome_differences", []),
            "challenges": model.get("challenges", []), "warnings": warnings, "evidence": model.get("evidence", []),
            "gemini_diagnostics": {"prepare_courses": home.get("_gemini_extraction_diagnostics"),
                                   "home_extraction_audit": home.get("_gemini_extraction_audit"),
                                   "candidate_extraction_audit": course.get("_gemini_extraction_audit"),
                                   "semantic_comparison": model.get("request_diagnostics")},
            "analysis_basis": "Gemini semantic analysis" if use_gemini else "Deterministic demo mode; no academic equivalence estimate",
            "course": {**{k: v for k, v in course.items() if k not in {"original_text", "source_text"}},
                       "semester_normalized": _normalize_semester(str(course.get("semester") or ""))}})
    results.sort(key=lambda result: (result["eligible"] is not True, result["utility_score"] is None,
                                     -(result["utility_score"] or 0), result["academic_score"] is None,
                                     -(result["academic_score"] or 0), -(result.get("overlapping_host_ects_min") or 0)))
    return results, mode


def best_recommendations(results: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool]:
    feasible = [result for result in results if result.get("eligible") is True]
    if not feasible:
        return None, None, bool(results)
    scored_academic = [result for result in feasible if result.get("academic_score") is not None and result.get("academic_relevance") != "No meaningful relationship"]
    scored_utility = [result for result in feasible if result.get("utility_score") is not None and result.get("academic_relevance") != "No meaningful relationship"]
    best_academic = max(scored_academic, key=lambda x: (x["academic_score"], x.get("overlapping_host_ects_min") or 0)) if scored_academic else None
    best_balance = max(scored_utility, key=lambda x: (x["utility_score"], x.get("academic_score") or 0, x.get("overlapping_host_ects_min") or 0)) if scored_utility else None
    return best_academic, best_balance, False


def build_comparison_json(home: dict[str, Any], preferences: dict[str, Any], mode: str, results: list[dict[str, Any]]) -> str:
    """Serialize the complete comparison so all new estimates remain downloadable."""
    return json.dumps({"home_course": home, "preferences": preferences, "mode": mode, "results": results}, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    raise SystemExit(_main())
