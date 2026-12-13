# Erasmus Course Advisor — End-to-End Data Pipeline Audit

**Audit basis:** the current repository, the original UdL and four MENDELU HTML syllabi retained as regression fixtures, `erasmus-course-comparison(4).json`, and `Texto pegado(20261211-190843).txt`.

**Important boundary:** no live Gemini request was made while preparing this audit. Automated Gemini tests use mocked responses. The report distinguishes the old exported result from the current deterministic parser and request payload. The historical JSON stores request sizes/status but not the full request or structured Gemini response, so the exact historical Gemini interpretation cannot be reconstructed.

## A. Root-cause analysis

| Observed problem in the previous comparison | Root cause supported by code/data | Category | Correction in this repository |
|---|---|---|---|
| UdL description became `Activitat Pràctica P2`; MENDELU descriptions became `Final oral exam` or `Passing practical final exam`. | Those strings are activity labels, not general course descriptions. Re-running the current deterministic parser against the original HTML returns `description=None` and keeps UdL assessment objectives/MENDELU course aims in distinct fields. The old export has no description-specific provenance proving these labels are genuine descriptions. The old prompt/response is not retained, so it is not possible to say whether a historical Gemini response or an old review value first inserted them. | `GEMINI_INTERPRETATION` possible in the historical extraction, plus `MANUAL_OVERRIDE` / `MERGE_OVERWRITE` risk; historical origin not conclusively identifiable | Description is parser-authoritative, assessment/workload labels are filtered, genuine course aims and objectives have separate fields, and source absence is explicitly represented in `field_availability`. |
| UdL's topic list contained the generic introduction `El contingut del curs és el següent:`. | The introductory sentence was retained as if it were an academic topic. | `PARSER_MISSING` / source normalization | Generic introductory headings are removed; the 7 substantive topics and 3 topic groups remain with references to `Continguts fonamentals de l'assignatura`. |
| UdL assessment items had no final-grade percentages in the previous JSON. | The earlier output held activity names but not the complete documented scoring fields. Current deterministic parsing of the same guide returns PE1, PE2, P1 and P2 at 25% each, plus class participation as 0.5 points separately. | `PARSER_MISSING` or downstream preservation loss; historical exact stage unavailable | The parser profile and extraction payload preserve the four percentages and separate points. |
| Machine Learning retained only `Final oral exam` at 50%; preference score said the distribution total was 50%. | The source table contains `Term paper 50%` and `Final oral exam 50%`. Current parsing produces both rows; the old profile retained only one. The old course profile also had `assessment_manual_override=True`, while its component was not marked as student reviewed. The previous review UI set the manual flag unconditionally, and its restore helper copied every review-editable field back over newly parsed data. This is a confirmed route by which a stale/incomplete component list could hide current source rows. | `MANUAL_OVERRIDE` and `MERGE_OVERWRITE` (confirmed code defect) | The override flag is now set only after an actual edit/removal. Assessment reconciliation uses stable component identities, preserves explicit edits, adds newly extracted source rows and remembers explicit removals with tombstones. |
| Artificial Intelligence assessment totalled 80%; `Term paper 20%` was missing. | The source table includes five components: 50%, 20%, 5%, 5% and 20%. Current parser extracts all five (100%). The old export contained four rows and `assessment_manual_override=True`; the unconditional old review flag/restore path could preserve an incomplete list. | `MANUAL_OVERRIDE` / `MERGE_OVERWRITE` (confirmed risk) | Same source-refresh and reconciliation fix; regression asserts all five components and 100% total. |
| Computer Networks had minimum-pass values 40%, 60%, 20% and 100%. | The old parser matched numbers adjacent to the assessment narrative/weight table rather than only a source-backed pass threshold. The source says the success rate required in each block is 60%; the assessment table separately uses 20%, 40%, 40%, total 100% as grade weights. | `PARSER_MISSING` / extraction boundary defect | The parser removes the grade-weight table from the pass-threshold search, requires pass-language around the number and now stores the exact sentence. The current profile contains one rule: 60% in each block. |
| All four mobility statuses were `Unknown` although each profile kept a mobility statement. | The source statement and normalized status disagreed in the historical output. Current parsing classifies the exact four source statements: one unrestricted `Available`; three `Available with conditions`. The old JSON does not retain the old normalizer or request response needed to attribute this to a particular historical merge step. | `PARSER_MISSING` or `VALIDATION_LOSS` / normalization gap; historical stage not provable | Explicit mobility normalization now preserves exact wording, conditions and source references. Conditional availability is not a hard exclusion. |
| Artificial Intelligence was `Insufficient evidence` even though its English syllabus has an aim mentioning state-space search, non-deterministic methods and intelligent agents. | The old final course profile had no `course_aim`, even though the source contains an `Aim of the course and learning outcomes` section. Current parser extracts the aim and marks detailed English course content as explicitly unavailable. | `MERGE_OVERWRITE` / stale review profile is a confirmed path; possible upstream extraction omission in the historical run is not recoverable | The aim is preserved as a course aim and included in both current payload builders. The absence of detailed topic groups remains explicit; no topics are invented. |
| Academic score 57/100 was labelled `Strong relationship`. | The old qualitative label contradicted the documented rubric. Current thresholds assign 55–69 to `Meaningful relationship`; 70–84 is `Strong relationship`. | `SCORING_LOGIC` | Label is derived consistently from the numeric score; regression asserts 57 → `Meaningful relationship`. |
| Erasmus suitability appeared as 90/100 although only 1 of 3 selected criteria was evaluated. | The historical result did record `evaluated_count=1`, `requested_count=3`, with attendance and workload not verifiable. The headline score obscured this partial basis. | `UI_PRESENTATION` | Results table, candidate metric and detail now call the score **provisional** and display `1/3`; unavailable criteria remain explicitly unverified. |
| Old breakdown displayed `ECTS Content Overlap · 50% weight` as part of academic compatibility. | The historical result reflects a legacy scoring breakdown that mixed semantic content similarity with credit overlap and total ECTS volume. | `SCORING_LOGIC` / methodology coupling | Current academic similarity uses the documented content/topic/outcomes/level weights renormalised over available components. ECTS overlap and total ECTS volume remain independent indicators and do not gate or inflate semantic similarity. |
| UdL workload total was unavailable. | The provided UdL guide gives ECTS and timetable activity details but does not state a reliable total student workload in the same scope as MENDELU's total student workload. | `SOURCE_MISSING` | Kept unavailable. The app does not infer a total from ECTS or compare it directly with MENDELU's 140/168 hours. |

### What can and cannot be said about Gemini's historical behaviour

The historical JSON records `gemini-3.1-flash-lite`, four candidates, one attempt and successful phase statuses. It records payload sizes of **41,740 characters** for `prepare_courses` and **21,021 characters** for `semantic_comparison`. It does **not** contain the complete old prompt, source-field payload, response body, or returned-field list. Consequently, the old result cannot establish whether Gemini received a field, omitted it from its response, or whether the app later replaced it. Assigning the old losses exclusively to Gemini would be speculation.

The current request builder functions are directly audited instead: `prepare_courses` serializes `build_course_extraction_payload(...)`, and `_semantic_comparison` serializes `build_semantic_comparison_payload(...)`. The generated `audit/pipeline_payload_audit.json` contains the exact structured JSON objects from those builders. A future live run can capture the complete sanitized request and Pydantic-validated response by enabling `ERASMUS_DEBUG_GEMINI_AUDIT=1` before Streamlit starts.

## B. Field-by-field data flow

The `pipeline_payload_audit.json` artifact contains the complete structured source profiles, field availability states, source references and current request payload JSON for every course. The table below summarizes the important academic fields and the historical discrepancy.

| Course | Source and deterministic parser result | Current Gemini payload | Previous Gemini/final output (`comparison(4)`) | Current merge/review behaviour |
|---|---|---|---|---|
| **UdL — INTEL·LIGÈNCIA ARTIFICIAL (102020)** | 6 ECTS; 7 substantive topics in 3 groups; 3 programme competencies; no separately labelled general description, separate course aim or formal learning-outcome list; 4 assessment-objective groups (PE1, PE2, P1, P2); 4 grade components at 25% each plus 0.5 participation points; no source-stated total student workload. Four degree-programme records make academic level ambiguous until the student selects the applicable programme. | Includes the 7 topics, topic hierarchy, competencies, assessment objectives with activity provenance, 4×25% grade components, points-based participation, degree-programme list, ECTS, source refs and explicit absent-field states. | Description `Activitat Pràctica P2`; generic topic heading retained; four assessment components were present but without 25% weights; `assessment_manual_override=True`. | Parser remains authoritative for description, programme/competency/topic and assessment source fields. Manual edits are restored only when explicitly identified. |
| **MENDELU — Machine Learning (ENA-SU)** | Aim and detailed course content present; 7 topic groups; 5 ECTS; Master's level; total student workload 140 h; Term paper 50% and Final oral exam 50%; mobility `Available`. No separately labelled formal learning-outcome list. | Includes the aim, 7 structured topic groups/subtopics, 50/50 assessment, 5 ECTS, 140 h and the mobility statement/reference. Formal learning outcomes are explicitly unavailable. | `course_aim` absent; description `Final oral exam`; only the 50% oral exam component survived; mobility `Unknown`. Academic score 57 and label `Strong relationship`; Erasmus fit 90 with 1/3 criteria evaluated. | Aim and source-backed assessments are retained. The app no longer promotes the oral exam label to a general description. 57 is labelled `Meaningful relationship`; 1/3 preference coverage is labelled provisional. |
| **MENDELU — Computer Networks (EBA-PS)** | Aim and 11 topic groups present; 6 ECTS; Bachelor's level; total student workload 168 h; grade weights 20/40/40; minimum 60% success rate required in each block; mobility available subject to supervisor confirmation. | Includes the aim, all 11 groups/subtopics, grade weights, the exact 60% pass statement, workload and mobility condition. | Description `Passing practical final exam`; four incorrect pass minimums (40, 60, 20, 100); mobility `Unknown`. Academic score 9, `No meaningful relationship`; suitability 77 with 1/3 criteria. | Current extraction contains one supported 60% minimum rule; assessment weights remain 20/40/40. Conditional mobility is shown as a condition, not as `Unknown` or a hard exclusion. |
| **MENDELU — Computability and Complexity (ENA-VAS)** | Course aim and 3 topic groups present (formal languages/grammars, automata, Turing machines, decidability and complexity); 5 ECTS; Master's level; total student workload 140 h; grade weights 60/40; mobility subject to advance discussion with teachers. | Includes aim, topic groups/subtopics, 60/40 assessment, workload, ECTS and the conditional mobility statement. | Description `Final oral exam`; course aim absent from the final profile; mobility `Unknown`. Academic score 10, `No meaningful relationship`; suitability 51 with 1/3 criteria. | Aim and topic evidence are included; detailed evidence permits an assessed low compatibility judgement rather than `Insufficient evidence`. Conditional mobility is preserved. |
| **MENDELU — Artificial Intelligence (ENA-AI)** | Course aim present: state-space search, non-deterministic methods, intelligent agents/programming and AI in cloud environments. The English guide explicitly says detailed course content has not been saved in that language version; topics/groups therefore remain empty. 5 ECTS; Master's level; total student workload 140 h; five grade components 50/20/5/5/20; two distinct project requirements with 60% minimum; mobility allowed subject to lecturer arrangements. | Includes the complete aim, explicit source-unavailable status for detailed topics, five assessment components (100% total), both 60% project rules, ECTS/workload and exact conditional mobility wording. No fabricated topic groups or formal learning outcomes. | `course_aim` absent; no topics (the absence was interpreted as the course having no academic description); only four assessment components (80%, term paper missing); one 60% rule; mobility `Unknown`; academic status `Insufficient evidence`. | Aim is included as evidence for a partial comparison. Topic absence lowers confidence but does not erase the aim. All five assessment rows and two distinct pass rules are preserved. |

### Stage definitions and current observability

| Pipeline stage | Current source of truth / diagnostic | Status |
|---|---|---|
| Original HTML | Five exact syllabus fixtures; fixture aliases map to the original uploaded filenames and SHA-256 hashes in the JSON audit. | Available and inspected. |
| Deterministic parser output | `extract_uploaded_document` + `combine_course_sources`; field-level availability and source refs in audit JSON. | Reproduced from all five documents. |
| Structured course profile | The parser dictionaries emitted from the HTML. Distinct fields for aim, description, topics, competencies, activity objectives, outcomes and assessment components. | Reproduced. |
| Extraction payload | `build_course_extraction_payload`; exact JSON included in audit JSON. `prepare_courses` serializes this object under `INPUT JSON`. | Reproduced; current structured payload = 105,455 characters (not counting prompt instructions/schema). |
| Semantic payload | `build_semantic_comparison_payload`; exact JSON included in audit JSON. `_semantic_comparison` serializes this object under `INPUT JSON`. | Reproduced; current structured payload = 85,411 characters (not counting prompt instructions/schema). |
| Exact historical Gemini request | Not stored in comparison(4); only model/status/size/timing metadata exists. | Not recoverable. |
| Exact historical Gemini response | Not stored in comparison(4); final merged profile and score are present, but not raw/structured response fields. | Not recoverable. |
| Current Pydantic response validation | Large extraction/comparison responses are requested as JSON-only text without a provider schema, then validated with the full Pydantic response model. The tiny smoke test retains provider-side schema enforcement. | Covered with mocked clients; no live response in this audit run. |
| Parser/Gemini merge | `_merge_extracted_fields` and `_merge_audit`; records parser availability, model-returned values/evidence, final availability and decision. | Code path and mocked regression coverage. |
| Manual review | `reconcile_reviewed_course` / `reconcile_assessment_components`; explicit override list, stable identities, retained row edits and deletion tombstones. | Code path and regression coverage. |
| Final scoring | `_academic_evaluation`, `_preference_fit_details`, `analyze_courses`. | Unit/regression coverage; no new live Gemini score generated. |
| Results UI and JSON | Results page exposes diagnostics; `build_comparison_json` exports candidate diagnostics and profiles. | UI code reviewed; AppTests skipped here because Streamlit is not installed. |

## C. Implementation changes

### `advisor.py`

- Expanded the field-level provenance inventory to cover course identity, descriptions, aims, course-content availability, topics/hierarchies, competencies, assessment objectives, level/programmes, credits, workload, assessment/mínimum-pass and mobility evidence.
- Added explicit field-availability states such as `no_labelled_general_description_in_source`, `no_separate_formal_learning_outcomes_in_source`, `ambiguous_multiple_degree_programmes`, `total_student_workload_not_stated_in_source` and `source_explicitly_unavailable`.
- Added/reused `build_course_extraction_payload` and `build_semantic_comparison_payload` to expose the structured evidence actually serialized into each Gemini request.
- Added `_merge_audit` records to show parser value, Gemini-returned value, source refs and final decision for each audited field.
- Added optional sanitized request/structured-response capture in `_gemini_generate`. The API key is never included; provider interaction storage remains `store=False`. Normal diagnostics retain status, phase, model, character/KB size, approximate chars/4 token estimate, attempts, duration, validation status and response field names.
- Parser-authoritative source fields and missingness are protected from unsupported model values. The merge requires source evidence for candidate extraction and protects non-empty local values.
- Added `assessment_component_identity`, `reconcile_assessment_components` and `reconcile_reviewed_course`; source refresh no longer restores a stale full snapshot over parser-authoritative information.
- Improved minimum-pass parsing to avoid treating grade-weight percentages as thresholds, preserve the exact supporting sentence/list item, and retain two distinct 60% project requirements separately.
- Normalized the four mobility statements as `Available` or `Available with conditions` with source wording and refs.
- Kept semantic similarity independent from ECTS overlap and total ECTS volume. Existing content/topic/outcomes/level weights are preserved and renormalised only when a component lacks evidence.
- Kept confidence independent of score and mapped qualitative labels consistently (55–69 = `Meaningful relationship`; 70–84 = `Strong relationship`).

### `app.py`

- Replaced blind review restoration with a merge that refreshes parser-owned evidence and restores only explicitly overridden fields.
- Uses candidate IDs paired with the filtered candidate list to avoid transferring review state between candidates.
- `assessment_manual_override` is no longer set merely because the review screen was saved. It reflects explicit edits/removals.
- Reconciles assessment edits with fresh parser rows; new source rows are added and explicit user removals are remembered.
- Added a developer audit expander for per-field request inclusion, provenance, source refs, request size, Gemini status/validation, merge decisions, merged candidate profile and optional full sanitized request/response.
- Suitability score presentations clearly disclose a provisional basis when fewer than all selected preference criteria can be evaluated.

### `test_advisor.py`, `README.md`, and `audit/`

- Added real-document regression tests and mocked end-to-end request/merge tests, including extraction payload checks, AI aim availability, assessment reconciliation, mobility, pass thresholds, label consistency and one-of-three preference disclosure.
- Added `audit/generate_pipeline_payload_audit.py` and generated `audit/pipeline_payload_audit.json`.
- Updated README with how to regenerate the deterministic audit and how to opt into full sanitized request/response capture.

## D. Updated academic judgement for the four candidates

There is **no new numeric live Gemini comparison** in this audit because the Gemini SDK/API was not used. The following are evidence-based expectations/limitations, not generated scores or official convalidation decisions.

| Candidate | Defensible academic judgement from source evidence | Gaps and confidence implications | Host ECTS overlap |
|---|---|---|---|
| **Machine Learning** | Meaningful or potentially strong partial relationship. Direct overlap is documented in supervised/unsupervised machine learning, Bayesian learning, decision trees, clustering and k-means. | UdL search algorithms (DFS, BFS, IDS, UCS, BestH, A*) are not documented in this host syllabus. The course is not a full match. | No exact source allocation by topic; an estimate must be withheld unless the model can provide a source-backed defensible range and methodology. |
| **Computer Networks** | Detailed evidence supports a low/negligible assessed relationship, not insufficient evidence. | The syllabus is rich enough to conclude that TCP/IP/network architecture/routing are not core UdL AI topics. Generic computer-science relevance is not direct topic overlap. | Not reliably estimable; no topic-specific ECTS allocation. |
| **Computability and Complexity** | Low or limited conceptual relationship. Formal languages, automata, Turing machines, decidability and complexity are foundations of theoretical computer science, but not direct AI/ML or the UdL search syllabus. | Do not overstate a foundational algorithmic relationship as AI equivalence. Detailed source topics permit an assessed judgement. | Not reliably estimable; no topic-specific ECTS allocation. |
| **Artificial Intelligence** | A partial conceptual match is supportable from its aim, especially state-space search and non-deterministic methods, with an additional relationship via intelligent agents. | Detailed English topic groups are explicitly unavailable; do not claim DFS/BFS/A* or other specific unlisted topics. Confidence should be lower than for a detailed topic table. | Not reliably estimable; no topic-specific ECTS allocation. |

### Historical numeric results versus current methodology

The old comparison showed Machine Learning **57/100** (mislabeled Strong), Computer Networks **9/100**, Computability and Complexity **10/100**, and Artificial Intelligence **Insufficient evidence**. Those are historical outputs, not freshly calculated results. Under the current label rubric, 57 is `Meaningful relationship`. The current academic score no longer includes the old 50%-weighted ECTS-overlap component. No new numeric scores are supplied here because a live Gemini response is necessary for the model-dependent content/topic judgements.

The historical suitability scores were 90, 77, 51 and 41 respectively, but each evaluated only **1 of 3** selected criteria (assessment). Attendance and workload were not verified. These scores must not be presented as complete preference fit; the current UI marks such scores provisional and shows the evaluated/requested count.

## E. Tests and validation

Last full local test run after the code changes:

```text
128 passed, 9 skipped, 22 subtests passed in 21.25s
```

- Failed tests: **0**
- Test errors: **0**
- Skipped: **9** (Streamlit AppTests are guarded by dependency availability; this execution environment does not have Streamlit installed)
- Subtests passed: **22**
- Python compilation: `python -m py_compile advisor.py app.py test_advisor.py` succeeds.
- Automated Gemini calls: mocked only; **no real Gemini API calls or API quota were used**.

The complete unit and regression suite ran. The 9 Streamlit AppTests could not run in this execution environment because Streamlit is not installed. They remain part of the test suite and should run in the user's `.venv` where Streamlit is installed:

```powershell
python -m pytest -v
```

## F. Remaining limitations

- The historical comparison did not retain the actual Gemini prompt or response. The new opt-in audit is required on a fresh live run to identify model interpretation separately from parser, merge and review behaviour.
- No live semantic scoring was executed in this task, so no fresh 0–100 scores or Gemini-generated topic-overlap lists are claimed.
- UdL has no labelled general course description or separate formal learning-outcome list in the supplied guide. It also does not state total student workload in a compatible total-hours scope. Four degree associations are present; the student must select the applicable one before a single academic level can be inferred.
- MENDELU's combined aim/outcomes section is treated as an aim when a separate formal outcomes field is not supplied. It is not silently relabelled as a list of official outcomes.
- The English Artificial Intelligence syllabus explicitly lacks saved detailed course content. The aim can support a partial comparison but cannot establish full topic coverage.
- Topic-specific credit allocations are absent from these documents. The audit therefore does not invent an ECTS overlap estimate.
- Manual review remains a student correction layer. Student edits are preserved, but ambiguous conflicts should still be resolved by reviewing the source and the visible provenance.
- All similarity and suitability outputs are decision support. They are not official UdL credit-recognition decisions.

## Follow-up fix: assessment details retained only for unchanged inputs

The regression in `StreamlitWorkflowTests.test_reviewed_attendance_and_assessment_survive_adding_candidate`
was caused by treating every unmarked assessment row in the prior review snapshot
as disposable. When a new candidate was added, the unchanged first candidate was
re-extracted from its input; if that extraction did not reproduce a previously
available assessment row, reconciliation dropped it. This was visible in the test
as `dominant_format = "Not specified"` instead of `"Project"`.

The review snapshot now records a stable signature per existing input record. The
signature covers the entered course name, ECTS override, pasted text, uploaded file
name and uploaded content hash. When the signature is unchanged, previously parsed
assessment rows are retained if the fresh parse omits them. When the signature has
changed, unmatched unedited old rows are not restored. Explicitly reviewed rows and
explicit removals continue to follow the existing reconciliation rules.

This is temporary Streamlit session state only; it is not a permanent course
catalogue or database of syllabus information.


## Follow-up: JSON response shape normalization

A live `prepare_courses` request using prompted JSON returned a scalar string for `home.teaching_language_evidence`, although the Pydantic contract requires `list[str]`. The response had reached the client (the earlier provider schema-complexity error was resolved); failure occurred during local shape validation. The parser now performs conservative, type-aware normalization before Pydantic: scalar strings become one-element lists only for `list[str]` fields; one object becomes a one-element list only for typed object collections; `null` or blank strings become empty lists for non-nullable list fields; nested `dict[str, list[str]]` values are normalized recursively. Other scalar mismatches remain untouched and Pydantic rejects them. Diagnostics record each path and normalization action. This preserves strict semantic/value validation while tolerating common list-versus-singleton serialization drift.

## Additional regression: semantic-comparison response shape (2026-12-12)

### Observed failure
The document-preparation phase completed, but the semantic-comparison phase returned a JSON object that did not match the client model. The observed paths included `candidates[0].overlap_evidence` and several `component_evidence` values reported as `list_type`, plus a missing `explanation` field. This is a response-shape/contract issue in the semantic-comparison phase, not a document-extraction failure.

### Corrective handling
- The large Gemini phases request JSON MIME without the server-side response schema because the nested provider schema previously triggered `too many states`.
- JSON MIME is only a formatting hint; client-side Pydantic validation remains authoritative.
- A single validation-repair request is allowed when the first response fails Pydantic. It includes the failing field paths and the first response, and asks for a full corrected JSON object. No unbounded retries are performed.
- A single evidence claim returned as a string can be normalized to an evidence object. It is linked only to source references already recorded against the relevant fields of the actual course profiles. Unreferenced claims are dropped.
- ECTS estimates are cleared when the response lacks either source-cited overlap evidence or a clear methodology. This does not suppress the separate academic-content similarity assessment.
- If Gemini omits narrative `explanation`, the UI uses a locally assembled note based only on the validated structured fields and labels that note as locally synthesized rather than Gemini-authored.

### Regression coverage
Tests cover single-string and single-object evidence shapes, missing narrative explanation, reference attachment from existing field provenance, rejection of unsupported numeric/list values, clearing unsupported ECTS estimates, JSON MIME requests, and a single corrective request after validation failure.

No live Gemini API call was made by automated tests. The actual Gemini response and any repair behavior still need to be verified in the user's configured environment.

## Follow-up: Gemini JSON `Extra data` during semantic comparison (2026-12-12)

### Observed failure
The user reached `semantic_comparison` and Gemini returned text that began with a valid JSON value but contained additional material after its closing brace. `json.loads()` correctly raised `JSONDecodeError: Extra data` at the first trailing character. This is downstream of document extraction and is consistent with JSON MIME mode: it requests JSON formatting but does not enforce a single-root JSON grammar.

### Corrective handling
- The response parser now uses `JSONDecoder.raw_decode` to parse complete JSON roots rather than requiring the full output text to contain only one root.
- Short preambles, Markdown fences, and trailing prose after a complete root are recorded as normalization actions.
- Multiple roots are merged only where the data shape establishes an unambiguous result: candidate envelopes are combined; individual candidate objects are wrapped in a `candidates` envelope; candidates are indexed, sorted, and checked for duplicate conflicts.
- Identical duplicate candidate records are deduplicated with a diagnostic. Conflicting duplicate indices, incompatible root structures, malformed extra roots, and truncated JSON remain errors and use the bounded repair path.
- Pydantic remains authoritative after parsing. Candidate count and identity checks in semantic comparison still ensure that every requested candidate is returned exactly once and in the original identity order.

### Regression coverage and validation
The test suite includes parser unit tests and an integration test that feeds concatenated candidate-envelope fragments through `_gemini_generate`. Full local result for this revision: 152 passed, 9 skipped, 29 subtests passed. The nine skipped tests are Streamlit AppTests because Streamlit is not installed in this runtime. Automated Gemini tests use mocked provider responses; no live Gemini API request or API quota was used.

## Current semantic-comparison redesign (2026-12-12) — authoritative implementation

### Why the previous contract was abandoned

The previous semantic response contract asked one model response to return four candidate analyses in one nested structure. It included multiple nested evidence collections, required `claim`/`source_refs` records, component-level evidence, qualitative labels, numeric similarity components, ECTS estimates and explanatory prose. The user's live responses showed repeated serialization drift at different nested paths (`overlap_evidence`, `component_evidence`, enum literals, concatenated JSON roots and missing `evidence[*].claim`). These failures happened after the course-preparation/review stage had completed. Continuing to add one-off normalizers for every field would leave the model solving a serialization task instead of the academic judgement.

### New strategy

The current `_semantic_comparison` sends **one independent request per host candidate**. Each request contains:

- The same UdL home-course profile.
- Exactly one host-course profile.
- A one-based candidate number for diagnostics.

The response is one `SemanticCandidateJudgement` object, not a `candidates[]` envelope. Its compact provider schema contains 19 properties, is approximately 1,488 JSON characters, and has a maximum schema depth of 3 in the current environment. It contains numeric similarity fields, short topic lists, difficulty/workload labels and reasons, confidence, challenges and an optional explanation. It does not contain nested `EvidencePoint` records, `source_refs`, candidate identity, qualitative academic labels, or ECTS-overlap fields.

This reduces response complexity and isolates a malformed candidate response. The application assigns the stable candidate index from the request loop, derives the qualitative academic relationship from the validated score, and builds the final `CandidateAnalysis` object locally.

### Provenance and token reduction

The semantic prompt no longer includes source-reference strings. These labels add input tokens but do not help the model determine academic similarity. `build_semantic_comparison_payload` strips `source_ref`, `source_refs`, and `*_source_refs` recursively from the model-facing profile. Original parsed profiles remain intact in session state. After Gemini responds, `_course_evidence_refs` selects citations from those original profiles and `_build_local_semantic_evidence` creates the evidence and component-evidence records. The model cannot invent page, table or section references.

The model is not asked to estimate overlapping host ECTS. Those three fields remain unavailable and are labelled `Cannot reliably estimate` until an independent source-based method can establish topic-specific credit allocations. Total ECTS volume compatibility remains separate.

The deterministic payload audit now records the actual one-candidate request JSON for each course, not just the intermediate list of all candidate profiles. For the four retained regression fixtures, the current payload lengths are approximately 29,847–33,355 characters each, or 121,412 characters across all four requests. This is larger in aggregate than the old single 89 KB batch because the home profile is repeated in each call, but each response is much smaller and one failed candidate no longer corrupts the serialization for the others. This is an explicit reliability/latency/quota trade-off: four candidates mean four semantic requests.

### Model and API

The configured model and Interactions API are unchanged. The change is in the request granularity and response contract, not a model switch. Course preparation continues to use JSON MIME and client-side Pydantic validation because its extraction schema is broad and nested. Semantic comparison uses the small structured output schema. Gemini requests keep `store=False`; automated tests use mocked responses and make no live provider calls.

### Regression tests and current validation

New tests assert that four candidates produce four independent calls, each payload has exactly one `host_candidate`, candidate indices and scores remain in the original order, and source-reference labels are absent from the model-facing payload while local evidence remains source-bound.

Latest local run:

```text
153 passed, 9 skipped, 29 subtests passed in 17.79s
```

- Failed tests: **0**
- Test errors: **0**
- Skipped: **9** (Streamlit AppTests; Streamlit is not installed in this runtime)
- Subtests passed: **29**
- Python compilation: `python -m py_compile advisor.py app.py test_advisor.py audit/generate_pipeline_payload_audit.py` succeeds.
- Live Gemini requests: **0**; all provider tests are mocked.

The remaining required real-world check is to run the new build with the user's configured `gemini-3.1-flash-lite` key and inspect whether the compact schema is accepted. Automated tests cannot prove provider-side schema acceptance or semantic quality.


## Follow-up audit: retry diagnostics and source-evidence availability (2026-12-12)

### Intermittent first extraction failure

The user's latest successful result export does not include the diagnostic from the earlier failed extraction attempt, so the exact cause of that failure cannot be reconstructed from the export. The current request layer still retries only transient server-side failures (HTTP 500/502/503/504) and deliberately does not automatically retry client timeouts: provider-side work may continue after the client stops waiting, and a second request could duplicate quota use.

The Streamlit app now preserves the last five `GeminiAnalysisError` records in session state, including phase, category, safe error message, timestamp and diagnostic details. They remain visible in a collapsible section after a later manual retry succeeds. Both `prepare_courses` and `semantic_comparison` failures are recorded. The history is not sent to Gemini and is cleared when the user starts a new comparison/session. This change does not add another retry or alter the model/API configuration.

### Confirmed evidence-reference defect: MENDELU Artificial Intelligence

The deterministic parser extracted `course_content_source_text`, `course_content_source_refs` and `topic_detail_status` for ENA-AI, including the source wording that detailed course content had not been saved in the supplied English version. However, the parser's canonical `source_refs` list previously appended the course-aim, description and learning-outcome references but omitted the course-content reference. `_course_evidence_refs` intentionally filters field-level citations against canonical `source_refs`; it therefore dropped the valid course-content reference. As a result, local evidence for UdL topic gaps could cite the UdL topic source but not the MENDELU source that explained why its detailed topics were unavailable.

**Fix:** the parser now adds `course_content_ref` to canonical `source_refs`. A regression test asserts that the reference survives parsing and that a generated topic-gap evidence item cites both the UdL topic source and the MENDELU `Course content` section. Host-side topic component evidence now states that the supplied MENDELU source explicitly marks detailed content unavailable. The prompt and UI distinguish “not evidenced in the supplied language version” from “absent from the complete course”. The list of topics from the UdL guide remains useful as a verification checklist, but it is no longer presented as proof of absence from the actual MENDELU course.

### Unassessed fields: confirmed causes and clearer explanations

- **Topics — MENDELU Artificial Intelligence:** correctly not assessed from this English-language document because it explicitly says the detailed course content has not been saved. Do not infer the contents of another language version or invent a topic table from the aim paragraph.
- **Formal learning outcomes:** UdL's relevant guide has programme competencies and activity-specific assessment objectives, not a separately identified course-specific outcomes list. MENDELU's AI source has a combined “Aim of the course and learning outcomes” narrative, which the parser retains as a course aim; it does not contain a separate enumerated outcomes field. Those data types remain distinct, so outcomes similarity is not computed.
- **Academic level:** the UdL guide lists multiple degree programmes. When the student has not selected the applicable programme, the app must not infer the level from the first item in the list. The review page already provides the `Applicable degree programme` selector; the result now explains this reason when the level component is unassessed.

The results UI now shows the specific reason for each unavailable academic component and lists missing evidence fields. It also labels topic gaps according to the host `topic_detail_status`.

### Assessment pass requirements that looked duplicated

The two ENA-AI “Project · 60% minimum” rows are not duplicate extraction records. They refer to different requirements: the semester project (25 points, minimum 60%) and the data-mining project (8 points, minimum 60%). The extraction and regression fixture already retained both distinct `conditions` strings and source references. The presentation defect was that the UI displayed only the generic label and threshold, hiding the condition text. It now displays each requirement's exact condition wording.

### Verification

- `python -m py_compile advisor.py app.py test_advisor.py`: passed.
- `python -m unittest -q test_advisor.py`: **164 tests run; 9 skipped; no failures**. The added coverage checks canonical source-reference retention, dual-source topic-gap evidence, explicit unavailable-language wording, outcomes/level reasons, and failure-history persistence across a successful manual retry.
- The nine skipped tests are Streamlit AppTests because Streamlit is not installed in the current build environment.
- No live Gemini API request was made. Provider calls in tests remain mocked; the user's actual first failure still needs its original `Details:` diagnostic for a definitive incident classification.


## Follow-up audit: academic compatibility evidence recovery (2026-12-13)

### User export findings
The latest `erasmus-course-comparison(5).json` showed that the UdL Artificial Intelligence profile contained four course-specific assessment-objective groups (`PE1`, `PE2`, `P1`, `P2`) but an empty `learning_outcomes` list. MENDELU's Artificial Intelligence and Machine Learning syllabi placed explicit learner-skill statements inside the combined `Aim of the course and learning outcomes` prose, while also leaving the separately modelled `learning_outcomes` list empty. A formal-outcomes-only gate therefore discarded valid evidence about what students are expected to learn or be able to do.

The same export also exposed descriptions that were actually assessment labels: UdL `Participació Classe`, and host labels such as `Final oral exam` / `Passing practical final exam`. These values were incorrectly occupying the generic `description` field and could be counted as academic descriptions. The UdL profile listed four degree programmes, including the double degree in Computer Engineering and Business Administration (year 4), but `degree_programme_selected` was unset. That is a genuine user-selection dependency for level comparison; the application must not guess.

### Changes to academic compatibility
- Added `_course_outcome_evidence` to collect formal learning outcomes, activity-linked course-specific assessment objectives and explicit learner-skill statements in course aims. It preserves the evidence basis and a flag distinguishing formal outcomes from proxy assessed-skills evidence. Generic `programme_competencies` are not promoted to course-specific outcomes.
- Updated the semantic prompt and local validation so `outcomes_similarity` can use assessed-skill proxy evidence on both sides. The results UI calls the component `Outcomes / assessed skills` and explicitly tells the student when proxies rather than two formal outcomes lists were compared.
- Added `_usable_academic_description`; assessment/workload labels are omitted from academic prompts, evidence availability, completeness and source-use reporting. The review page warns when an invalid label is found in the description field.
- Kept the UdL degree-programme selector mandatory when multiple programmes are present. The selected value is passed to the semantic request and the level comparison derives only from the student's selected programme.
- Corrected result rendering to map display component keys (`content`, `topics`, `outcomes`, `level`) to the corresponding source-bound evidence keys (`content_similarity`, `topic_coverage`, `outcomes_similarity`, `level_similarity`). Before this mapping, component evidence could exist in the JSON but not appear alongside its displayed score.
- When the MENDELU AI topic list is unavailable in the supplied language version, aim-level matches are described as conceptual relationships. Their local evidence references cite the home topic source and MENDELU course-aim source. The missing-topic verification warning separately cites the MENDELU `Course content` section.
- Evidence completeness now counts four non-overlapping academic fields per side: aim/genuine description, structured topics, course-specific outcome/assessed-skill evidence and academic level. Generic programme competencies are context only and do not inflate the completeness percentage.

### Expected interpretation for the four retained regression candidates
For the UdL Artificial Intelligence course, detailed MENDELU AI topic coverage remains unassessed because the English syllabus expressly says the detailed content was not saved. However, the comparison can use the UdL assessment objectives and MENDELU learner-skill statements as assessed-skills proxy evidence. The AI aim's conceptual relationship labels must not be presented as direct topic-list coverage. Machine Learning likewise has usable structured topics and learner-skill statements in its aim. Computer Networks has structured topic detail and an academic aim, but its source aim does not clearly state student-specific learning skills, so the outcomes/assessed-skills component may remain unavailable. Computability and Complexity's explicit objective wording can provide a course-specific aim proxy when it expresses intended student knowledge/skills.

The selected UdL double-degree programme resolves the home academic level as Bachelor's. MENDELU candidate levels continue to be taken from their own explicit qualification-level evidence. A level similarity score is produced only after the student selects the applicable UdL programme.

### Verification
- `python -m py_compile advisor.py app.py test_advisor.py audit/generate_pipeline_payload_audit.py`: passed.
- `pytest -q`: **160 passed, 9 skipped, 29 subtests passed**.
- The added regression tests cover proxy assessed-skills comparisons, selected double-degree level handling, exclusion of assessment labels from descriptions, correct source citations for conceptual aim matches, four-field evidence completeness and visible source-backed component evidence.
- The 9 skipped tests are Streamlit AppTests because Streamlit is not installed in the current build environment.
- Live Gemini calls: **0**. Provider output schema acceptance and live semantic quality still need to be verified with the user's configured API key.


## Follow-up audit: extraction cache invalidation (2026-12-13)

The UI message `Course extraction is already complete for these documents. The saved review is being reused; no Gemini request was repeated.` is a cache-hit notice, not an extraction failure. The previous cache fingerprint contained only uploaded/pasted input identities. It did not include the extraction implementation version, so a saved review generated before the academic-evidence parser/prompt changes could still be reused after replacing the application code in the same Streamlit session.

### Changes
- Added `EXTRACTION_PIPELINE_VERSION` to the extraction fingerprint. Bump this constant whenever the deterministic parser, extraction prompt, response model, or extraction/merge logic changes. An older review now becomes stale after a pipeline update even when the source documents are unchanged.
- Added an explicit `Re-extract with Gemini` action when the current source/pipeline fingerprint is already cached. This lets users deliberately refresh identical documents, while preserving cache reuse as the default to avoid duplicate quota use. In local mode the action is labelled `Re-run local extraction`.
- When a saved review exists but its fingerprint no longer matches, the UI explains that it is stale and enables extraction. Course comparison is disabled until the documents have been re-extracted.
- Before a forced refresh or extraction-pipeline migration, the app snapshots the current review so student-selected degree programmes and other review-owned fields can be reconciled with the newly extracted profile.
- The deterministic local fallback now also records the completed extraction fingerprint, so the app does not repeatedly rebuild the same local profile on every rerun.

### Validation
- `python -m py_compile advisor.py app.py test_advisor.py audit/generate_pipeline_payload_audit.py`: passed.
- Added a Streamlit AppTest covering cache reuse and explicit forced local re-extraction. Streamlit AppTests are skipped in this container because Streamlit is not installed; the test remains in the suite for environments that install the requirements.
- No live Gemini request was made.


## Failed refresh cannot reuse an old active review (2026-12-13)

A forced or stale Gemini extraction attempt previously left the prior review object and its completed extraction key in Streamlit session state when the new provider response failed. That could make old reviewed profiles appear under the failed request and leave them available for comparison.

The extraction flow now snapshots compatible manual review choices, invalidates the active review and comparison state before sending a fresh extraction request, and only installs a new active review after successful Gemini or explicit deterministic local extraction. The cached-review notice is suppressed when the user clicks the force-refresh button. On failure, the UI states that no new profile was saved and no previous review remains active for comparison. A regression test covers a successful initial extraction followed by a failed forced re-extraction.


## Regression fix: preserve canonical Streamlit state after invalidation (2026-12-13)

The first failed-refresh guard cleared the active review by assigning `None`, then removed every session key beginning with `review_`. That also removed canonical state entries (`review_home`, `review_candidates`, etc.) that later page-rendering code accesses directly. The resulting `AttributeError` occurred during the same Streamlit rerun after a Gemini extraction failure.

**Fix:** `_invalidate_review` now resets canonical review keys to safe empty values and deletes only transient review-widget keys and `source_text_*` values. It also clears the candidate-id list, review mode/warnings and result mode. The forced-re-extraction regression test now explicitly checks that canonical keys remain present and empty after a failed provider response.

**Validation in this build environment:** Python compilation passes. Streamlit is not installed here and network access is unavailable, so the AppTest that reproduced the `KeyError` could not be rerun in this environment. It remains enabled in `test_advisor.py` for execution in the user's Windows virtual environment, where Streamlit is installed.


## Extraction cache message disambiguation (2026-12-13)

A user reported that the `Re-extract with Gemini` action appeared to return the same "saved review is being reused" message as the initial cache hit. The code path showed why: on a cache hit, the explicit refresh button correctly sets `force_reextract`; this enters the extraction branch, invalidates the active review and calls `prepare_courses` again. On success, the app saves the fresh profiles and invokes `st.rerun()`. The following Streamlit run then sees the newly completed extraction as cached and previously rendered the same cache message, which misleadingly suggested that the refresh action had not contacted Gemini.

### Changes
- Added `last_extraction_attempt` session metadata with status, start/completion timestamps, source/mode, trigger and input/pipeline key. This records whether the current profiles came from a fresh Gemini request, local extraction or an existing cached review.
- Added a one-render success notice after fresh Gemini/local extraction: it states that new profiles were generated, displays the completion time and names the extraction method.
- On subsequent cache-only reruns, the message explicitly says that no new request was sent during that page run and identifies the last successful extraction time and method.
- For legacy saved profiles without metadata, the UI states that a prior review is available but its generation details are unknown, and offers the explicit refresh action.
- A failed Gemini refresh records a failed attempt and clearly states that the previous profile is no longer active. Input-validation failures are also recorded distinctly.
- Updated Streamlit AppTests to cover success → cache reuse, a forced Gemini refresh invoking `prepare_courses` a second time, and failed forced refresh invalidating the prior active review.

### Validation
- `python -m py_compile app.py test_advisor.py`: passed.
- `python -m pytest -q -k 'not RealSyllabusAcademicRegressionTests'`: **125 passed, 12 skipped, 35 deselected, 29 subtests passed**. The deselected tests are the real-syllabus regression class; the skipped tests are Streamlit AppTests because Streamlit is not installed in this build container.
- A broader run collected 172 tests and advanced through the real-syllabus regression tests, but hit the container command timeout before completion. No test failure was reported before the timeout. The new Streamlit interaction tests therefore remain unverified in this container and should be run in the user's Windows environment, where Streamlit is installed.
- No live Gemini API request was made.
