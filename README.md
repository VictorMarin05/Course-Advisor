# Erasmus Course Advisor

A local three-step Streamlit app for UdL students comparing one University of Lleida course with one or more MENDELU candidates. The app combines structured source review, student preferences, a transparent utility score and optional Gemini semantic comparisons. Recommendations are decision support; they do not guarantee official recognition.

## Run on Windows

Python 3.10+ is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
streamlit run app.py
```

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal, then activate the environment. The app is local and opens at the address printed by Streamlit.

## Uploaded-document lifecycle

The app is designed to analyse the guides supplied for the current comparison; it is not a course catalogue or a persistent academic database. Uploaded files and parsed profiles are held in the active Streamlit session while that comparison is being prepared and reviewed. The runtime application does not add new syllabi to a permanent store or reuse an earlier course profile for a different upload. A user may explicitly download a comparison JSON, which is an export of that comparison. Static sample documents kept under `tests/fixtures/` are regression inputs for developers only; runtime code does not load them as a source catalogue or use them to recommend courses.

## Gemini setup

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Put it in the ignored local `.env` file as `GEMINI_API_KEY=...`.
3. Optionally set `GEMINI_MODEL`. The default is `gemini-3.1-flash-lite`; use a model currently enabled for your key if access differs.
4. Optionally set `GEMINI_REQUEST_TIMEOUT_SECONDS` in `.env` (default 150 seconds; accepted range 15–600 seconds). Missing, invalid, zero, negative, or out-of-range values use the documented 150-second default. Choose a value based on observed request durations; a client timeout does not prove Google stopped processing.
5. Restart Streamlit after changing `.env`.

The app uses Google's `google-genai` SDK. Live extraction structures the UdL course and all host candidates in one preparation request. After the student confirms the reviewed profiles, semantic comparison sends one independent request per host candidate. This costs more requests than a single batch, but sharply reduces each response's size, isolates candidate failures and prevents candidates being merged or returned in the wrong order. Credentials are never shown in the UI or stored in downloads. Syllabus text is sent to Google only in live mode. Review Google's current provider terms before uploading sensitive information.

### Development constraint: Gemini API Free Tier

The project was developed and tested using the Gemini Developer API Free Tier rather than a paid API plan. This kept development costs at zero, but restricted the amount of live testing that could be repeated and the number of users or comparisons that could be supported concurrently. Gemini rate limits include requests per minute (RPM), input tokens per minute (TPM) and requests per day (RPD); the actual limits vary by model, project and usage tier and can change. Check the active limits in [Google AI Studio](https://aistudio.google.com/rate-limit) before a live demonstration. Because semantic comparison makes one request per destination candidate, testing several candidates consumes more quota. Automated tests use mocked Gemini responses and do not consume API quota.

Google's current pricing documentation also distinguishes data use by tier: Free Tier requests may be used to improve Google products, while the paid tier indicates they are not. Review the [Gemini API pricing and data-use terms](https://ai.google.dev/gemini-api/docs/pricing) before sending non-public or sensitive documents.


Gemini requests use the Interactions API with `store=False`. Course preparation still uses JSON MIME output without a provider schema because the original nested extraction schema triggered Google's `too many states` error. That phase is validated locally with Pydantic and can make one bounded corrective request if its response is malformed. Semantic comparison uses a different, deliberately smaller contract: each request contains exactly one home course and one host candidate; Gemini returns only a compact judgment (scores, short topic lists, confidence, difficulty/workload labels and optional explanation). It does not return nested evidence objects, source references, qualitative academic labels, or host ECTS-overlap estimates. A small provider response schema constrains this compact object, and the complete final result is still validated locally with Pydantic. Source-bound evidence and citations are built by the application from references already present in the parsed profiles; qualitative academic labels are derived locally from the validated score. The application does not ask Gemini to invent topic-specific credit allocations. If the optional explanation is missing, a clearly labelled local summary is assembled from the validated topic fields. Invalid records or unrecognized values are rejected; the app does not silently switch to demo mode. The minimal Gemini smoke test also uses structured output. After setting `GEMINI_API_KEY` in `.env`, you can make a separate minimal, quota-consuming API check with `python advisor.py --gemini-smoke-test`. It reports classified SDK/provider errors and does not send any course documents. This command is intentionally excluded from the automated test suite.

### Demo mode

Without `GEMINI_API_KEY`, the app offers deterministic local extraction and demo comparison. Demo scores use simple term overlap only as an illustrative heuristic, always show Low confidence, and do not claim semantic analysis or estimate difficulty/workload. If a live request fails, its safe error is shown; results are not silently replaced. The user must explicitly choose the demo fallback.

Temporary Gemini server failures (HTTP 500, 502, 503, or 504) receive at most two retries after the initial request, with exponential delays of one and two seconds unless a bounded `Retry-After` value is provided. Client-side timeouts are reported separately and are never automatically retried because provider-side processing may continue. Course preparation may make one additional validation-repair request after an invalid JSON-only response; semantic comparison uses the small structured-output schema and rejects an invalid response rather than asking for an unrestricted second semantic answer. Other authentication, quota/rate-limit, model-configuration and invalid-request errors are not retried. The configured model is never changed automatically. Diagnostics include phase, candidate identity, request size, response mode, validation outcomes and schema size/shape where relevant. Safe diagnostics log phase, model, payload character/KB size, candidate count, timeout, attempt count, elapsed duration and outcome; prompt text and course content are not logged. Live requests can take several minutes for multiple detailed guides. The interface does not invent percentage progress, blocks duplicate operations and reuses completed results for unchanged inputs. The extraction cache key includes an explicit extraction-pipeline version, so a parser, prompt, response-model or merge-rule update invalidates an older saved review once. When the current review is still valid, the student can choose **Re-extract with Gemini** (a fresh quota-consuming request) or retain the existing review; without a Gemini key, the equivalent control rebuilds the review locally. If a review belongs to an older pipeline, comparison is blocked until the course documents are re-extracted. Manual programme selections and other review-owned fields are snapshotted before a forced refresh and reconciled with the new profile.
The last five failed Gemini attempts are also retained in the current Streamlit session and shown in a collapsible diagnostics section, even when a later manual retry succeeds. This makes intermittent extraction failures inspectable rather than erasing the first error when the user clicks again. This history is session-only and is cleared by starting a new comparison; it is not sent to Gemini. Timeouts are still not automatically retried because the provider may continue processing the original request.

## Workflow

1. **Preferences:** select academic priority, assessment, workload, attendance, language, semester and optional ECTS constraints.
2. **Course selection:** upload PDF, HTML or HTM files; paste text or raw HTML; or combine documents with supplementary notes. Provide one UdL course and one or more host candidates. Review and correct extracted fields before comparison.
3. **Recommendations:** inspect separate academic compatibility, Erasmus suitability and combined utility; review evidence, attendance guidance, warnings, and download JSON.

Inputs and uploaded bytes stay in Streamlit session state while navigating between the three steps. They are not persisted across browser sessions.

## Extraction and source tracking

- PyMuPDF extracts selectable PDF text and retains page references. Image-only/scanned PDFs are identified and require manually pasted text; there is no OCR.
- BeautifulSoup with Python's built-in HTML parser extracts headings, paragraphs, lists and tables. Table rows are rendered with their column labels; scripts, styles, navigation and footers are removed. Uploaded JavaScript is never executed, and the app does not fetch external URLs.
- UdL teaching guides in Catalan, Spanish/Castilian, and English are detected by their shared `main#main`, `.guia-info`, and section structure. The parser matches the teaching-staff table by semantic column labels and supports translated section titles, punctuation, accents, and column ordering. Only `Crèdits ECTS` supplies course ECTS; staff and activity credits remain separate.
- Guide language and teaching language are distinct. Teaching language comes only from the explicit staff table; the guide language is never used as a substitute. UdL's invariant codes are preserved as written and normalized identically in all three guide versions: `ANG` → English, `CAS` → Spanish/Castilian, and `CAT` → Catalan. Explicit language names are normalized as well; unsupported codes stay unknown.
- Teacher-level records retain names, credits, raw language cells, parsed codes, percentages, and section evidence. A course-level distribution is calculated from explicit percentages only when the table supports a complete share (with small rounding adjustments), or is credit-weighted when the professor-to-credit rows support that interpretation. Missing or ambiguous shares stay incomplete/unknown rather than being scaled to 100%. The review page shows the language distribution and allows the student to correct the course-level language manually; a correction survives later automatic extraction.
- For UdL guides, Gemini receives selected academic text and relevant credit/hour evidence rather than page HTML, CSS, JavaScript, or duplicated staff, timetable, and metadata tables. Parser-authoritative teaching-language evidence is retained during extraction merging.
- Pasted raw HTML is detected and converted to text. When both document and notes are provided, they are combined with source markers and exact duplicate notes are skipped.
- Missing facts stay empty or “Not specified”. Gemini outputs are Pydantic-validated locally and score values are bounded to 0–100. Gemini does not generate source references: the application attaches citations from the parsed profiles only, and drops evidence claims that cannot be tied to available source references. Source sections that explicitly document missing material (such as an English-language course-content placeholder) remain citeable for absence/availability claims.
- UdL guides preserve every source-listed degree programme. The review step asks the student to select the applicable programme explicitly; this selection is stored separately from the full source list and is included in the comparison JSON.
- MENDELU bulk imports reuse empty candidate slots without overwriting populated candidates. Each extracted course is carried with its stable candidate ID; review snapshots, manual overrides and cache keys use that same ID mapping even when empty placeholders are skipped.
- MENDELU assessment parsing recognizes weighted participation, tests, exams and project/presentation components from the assessment-ratio table. Minimum pass thresholds and points are stored separately from final-grade weights, so a 60% exam pass requirement cannot be mistaken for a 60% grade contribution. Incomplete weights are never normalized.

## MENDELU attendance guidance

When a course has no attendance rule, results show the official general exchange-student guidance: traditionally a maximum of two absences per course, subject to confirmation with the lecturer. It is labelled general and unconfirmed for the individual course. A course-specific syllabus rule takes precedence. The app also explains that illness or other obstacles generally need formal justification and evidence within seven days; PEF's faculty guidance says illness-related absences require a doctor's note and notes other possible grounds such as university representation. See [MENDELU exchange schedule](https://international.mendelu.cz/en/schedule/), [exchange visa guidance](https://international.mendelu.cz/en/exchange-student/visa/), [university regulations summary](https://mendelu.cz/en/changes-of-study-requirements/), and [PEF student guidance](https://pef.mendelu.cz/student/potrebuji-vyresit/).

## Agent and scoring

Academic content similarity, host ECTS overlap, Erasmus suitability and combined utility are separate outputs. The academic score is an estimated 0–100 comparison of documented subject content. Its qualitative anchors are: 85–100 very strong, 70–84 strong, 55–69 meaningful, 40–54 partial, 20–39 low, and 0–19 negligible compatibility. The model must assess a detailed but unrelated syllabus as a low/negligible match, not as insufficient evidence. `Insufficient evidence` is reserved for cases where the source material is too incomplete to establish either overlap or lack of overlap.

| Academic similarity component | Original relative weight |
|---|---:|
| Subject/content relevance | 20% |
| Structured topic coverage | 15% |
| Outcomes / assessed skills | 10% |
| Academic level | 5% |

The existing relative weights of these academic dimensions are preserved and renormalised only across components supported by both syllabi. ECTS content overlap (previously 45% of the legacy combined score) and total ECTS volume compatibility (previously 5%) are no longer inputs to academic similarity: both are reported separately. This avoids turning missing topic-credit allocations into missing academic judgements and prevents matching course-credit totals from inflating content similarity. If neither syllabus provides a usable course aim, genuine description or structured academic content, no numeric academic score is returned. Effective weights and unavailable components are shown.

The 10% outcomes / assessed-skills component can use three distinct evidence types: formal course-specific learning outcomes; course-specific objectives attached to assessment activities; and explicit intended student skills described in a course aim. The latter two are identified as proxy assessed-skills evidence, not relabelled as a formal learning-outcomes list. Generic programme competencies are contextual only and do not independently satisfy the outcomes component. This recovers meaningful evidence when a syllabus has no separately enumerated learning-outcomes field but documents what students must be able to do. For example, UdL's PE1/PE2/P1/P2 objectives describe assessed skills; the MENDELU AI and Machine Learning aims explicitly state what students will learn or acquire. The Computer Networks aim, by contrast, describes the subject but does not state learner-specific skills, so it is not automatically counted as outcomes evidence.

Confidence is independent of score magnitude. A well-documented low match can have high confidence; an aim-led comparison can have medium confidence where detailed topic evidence is unavailable. If detailed topics are unavailable for one side, conceptual matches from course aims are labelled separately from direct topic overlap, and their citations point to the course-aim source rather than a placeholder topic section. The results show assessed components, source references, evidence sources used and a completeness indicator. Completeness is now based on four distinct fields per course (aim/genuine description, structured topics, course-specific outcomes/assessed skills and academic level); generic programme competencies are shown as context but do not inflate the completeness percentage.

The current semantic-comparison contract does not ask Gemini to estimate overlapping host ECTS. That output remains unavailable (`Cannot reliably estimate`) until a separate, source-based calculation can establish topic-specific credit allocations or defensible workload allocations. Total ECTS volume compatibility is displayed as an independent administrative indicator and cannot compensate for unrelated content. The model may provide home-content coverage and host-course relevance percentages, but these are not ECTS estimates. No credit allocation is invented to fill a missing field.

Course aims, genuine general descriptions, structured topics, topic hierarchies, programme competencies, assessment objectives and formal learning outcomes are passed into semantic comparison as distinct evidence types. Assessment labels such as `Final oral exam`, `Passing practical final exam` and `Participació Classe` are not accepted as course descriptions, even if a generic parser field contains them. UdL's assessment objectives remain attached to their activities and may support the assessed-skills component; programme competencies remain context only. MENDELU's combined `Aim of the course and learning outcomes` prose is stored as a course aim; explicit learner-skill statements within it may support the assessed-skills proxy, while the formal outcomes field remains empty unless separately identifiable outcomes are extracted.

The UdL guide lists multiple degree programmes. The student must select the applicable programme in course review; the app does not infer a programme from the first row. For this guide, the list includes `Doble titulació: Grau en Enginyeria Informàtica i Grau en Administració i Direcció d'Empreses` (year 4), but that option must be selected to compare the correct level. For MENDELU Artificial Intelligence, the parser preserves the explicit `Course content` source reference that states detailed content was not saved in the supplied language version. Topic-coverage gaps for that candidate are therefore described as **not evidenced in the supplied language version**, not as topics proven absent from the complete course. Conceptual matches may still be compared using the documented course aims, but they are not reported as topic-by-topic coverage.

Erasmus suitability only includes selected, assessable preferences. “No preference” criteria are excluded; unavailable information is labelled “Cannot verify” and omitted, with equal weights redistributed over the criteria that can be assessed. The interface shows the number of criteria evaluated. If there are no assessable preferences, suitability is unavailable rather than artificially raised. Utility is unavailable when academic evidence cannot be scored; if academic fit is scoreable but no preference can be assessed, utility is labelled academic-only. When both scores exist, academic compatibility receives at least 55% of utility weight.

Overall utility weights academic compatibility from 55% to 75%, based on the student's priority. Excluded candidates cannot be selected as best feasible academic match or best balance. If all candidates fail mandatory constraints, the app says no feasible candidate was found.

Gemini comparison explanations use a concise, practical Erasmus-student voice. This changes communication only: extracted facts, source references, academic scores, eligibility and preference calculations remain structured and evidence-based. The system does not present undocumented flexibility as fact or suggest bypassing official course rules.

Semantic comparison uses one compact structured-output request per candidate. Its Pydantic model contains no nested provenance or evidence records, no candidate array/envelope and no qualitative academic label. This makes each response small and independent; if one candidate fails, the error is isolated to that candidate's request rather than an entire four-course batch. The returned topic lists and scores are validated locally. Academic relationship labels are derived from the validated score with the documented thresholds. Detailed `EvidencePoint` records and component evidence are constructed locally, and source references are selected only from the corresponding parsed fields. Difficulty, workload and confidence still use a small allow-listed vocabulary. This contract intentionally does not request host ECTS-overlap estimates.

Each candidate also receives a deterministic practical profile without another Gemini request. It summarizes documented workload, attendance flexibility, assessment format and weights, mobility constraints, advantages, disadvantages and important unknowns. UdL timetable parsing uses a reliable explicit TOTAL/SUMMARY row when present; otherwise it sums deduplicated numeric activity-row hour cells and excludes totals and subtotals. Every non-empty category in a total row must be numeric or explicitly marked not applicable; incomplete totals remain unknown with source evidence. GG/GM/GP allocations are preserved separately and are not combined into a student-level total unless the guide establishes which groups an individual student attends. Malformed hour cells leave the total unknown, and source rows and workload evidence remain available. Hour differences and intensity comparisons require explicitly documented compatible workload scopes; missing scope labels are never treated as equivalent. When scopes differ, the results show each course's hours and scope separately and say that the totals cannot be directly compared.

Attendance preference scoring uses explicit mandatory status, minimum presence percentage, maximum absences, mandatory seminar/practical sessions, active participation and late-arrival rules when available. Both attendance preferences use the documented burden; general MENDELU guidance is kept separate from course-specific rules, and missing policy details remain unverified. UdL absence-justification text is taken only from the complementary course-information section and only when a sentence explicitly documents illness, absence justification, exceptional circumstances or alternative assessment; unrelated guide sections are never copied into this field. Assessment rows retain their source wording, activity codes, formats, pass thresholds, individual/group status, mandatory/optional/conditional status, exam dates or periods and citations. The review step provides an editable structured component table for status, dates and conditions; student corrections retain the original citations and carry a review marker. Weight distributions are shown only when percentage components have explicit final-grade weights that sum to approximately 100% (98–102%), and any non-percentage components are separately identified as points. Point-based participation is retained but never converted into a grade percentage. Incomplete or inconsistent percentage totals are not normalized or displayed as a reliable distribution; preference scoring then uses a clearly labelled unweighted component-count fallback. Exam pass thresholds and available points are not treated as final-grade weights.

Mobility availability is shown as Available, Available with conditions, Not recommended, Cannot be taken during mobility, or Unknown. Conditional availability preserves the source wording (for example, discuss with the teacher or supervisor in advance) and is not treated as a hard exclusion. An explicit mobility prohibition is a hard exclusion. “Not recommended” remains eligible and applies a separate, visible 15-point deduction to Erasmus suitability; it does not change academic compatibility. Quantitative workload is shown when source documents provide total hours and ECTS, including hours per ECTS and the difference from the home course. Qualitative workload and difficulty remain Unknown without supporting evidence. The UdL guide's explicit timetable-hour cells are summed; general competencies are kept separate from subject topics and outcomes.

Attendance sources and absence-justification guidance are rendered separately. External policy sources remain clickable, while course document/section references are displayed as plain citations. The supplied MENDELU syllabi retain their specific Microeconomics 2 and Econometrics 2 participation and assessment thresholds in structured fields and source text. UdL absence justifications are not treated as attendance restrictions.

## Extraction status messages

The course-selection page distinguishes a fresh extraction from a cache-only rerun:

- **New extraction completed successfully** means a new Gemini or local extraction finished during the current action. The message shows the completion time and extraction method.
- **Saved extraction reused** means the current page run did not send a new extraction request. It shows when and how the currently displayed profiles were last generated. Use the explicit refresh button to force a new extraction of the same documents.
- **Gemini extraction failed** means the new request did not produce a valid review. The previous review is deactivated and cannot be used for comparison; the user must retry Gemini or explicitly choose local extraction.

This distinction matters because Streamlit reruns the script after a successful extraction. The rerun may find a completed cache entry, but it must not report that no request was sent when that same interaction just completed a fresh extraction.

## Tests

Run the automated suite with:

```powershell
python -m pytest -v
```

Unit tests cover Catalan, Spanish, and English UdL section/table variants; invariant language-code mapping; teacher and course-level language distributions; real-guide assessment extraction and weighting; workload calculations and scope mismatches; conditional mobility preservation; evidence-checked extraction merging; manual review corrections; Gemini retry and diagnostics using mocked clients; independent academic similarity and ECTS overlap; low compatibility versus insufficient evidence; result and JSON consistency; and regression inputs from the UdL Artificial Intelligence guide plus four MENDELU syllabi (Machine Learning, Computability and Complexity, Computer Networks, Artificial Intelligence). The four course documents and the prior three-candidate JSON are retained in `tests/fixtures/ai_academic_regression/`. No supplied course names or expected numerical scores are hardcoded in production logic. Live Gemini calls are not made by automated tests because they consume API quota. Streamlit AppTests require Streamlit to be installed; the test class is skipped when that dependency is absent.

## Limitations

- Heuristic field extraction may not understand unusual syllabus layouts; review and correct the fields.
- Demo mode does not produce an academic compatibility score or ECTS overlap estimate; use live Gemini analysis for semantic comparison.
- Gemini API model availability and quotas depend on the user's Google AI Studio key.
- No OCR, external catalogue scraping, student accounts, persistent database, Learning Agreement submission or official recognition decision.

## Future development

The current delivery scope is intentionally stable. Possible improvements are documented in [FUTURE_IMPROVEMENTS.md](FUTURE_IMPROVEMENTS.md); they are proposals, not features currently implemented. The roadmap prioritizes a larger manually reviewed regression corpus, clearer source-to-evidence review, calibration of academic scores, and better destination-course availability checks. Larger ideas such as many-to-many course matching or an optional institutional catalogue are left for a later iteration.

## Sharing the project with an evaluator

The submitted version is configured for local execution. An evaluator can run it with their own Gemini API key by following the setup steps above; without a key, deterministic demo mode is available but does not provide live semantic analysis. A hosted demonstration that uses the developer's key is possible, but it is not configured in this submission: the application currently reads `GEMINI_API_KEY` from the process environment / local `.env`, so a deployment integration would first need to read a platform-managed secret such as Streamlit `st.secrets`. The hosted app should be private and shared only with invited viewers, with usage limits or a temporary access window. Never commit the key to GitHub, include it in the ZIP, put it in browser-side code or send it to the evaluator. Any hosted live requests would consume the owner's Gemini quota.

## End-to-end data-flow audit

The project includes a reproducible audit of the UdL Artificial Intelligence guide and four MENDELU syllabi in `audit/pipeline_payload_audit.json`. It records the current deterministic parser profiles, field-level availability states and source references, and the exact structured JSON objects produced by the two request builders (`build_course_extraction_payload` and `build_semantic_comparison_payload`). It also summarizes the previous `erasmus-course-comparison(4).json` without treating that export as a record of the old Gemini prompt or response.

Regenerate the deterministic audit from the retained HTML fixtures with:

```powershell
python audit/generate_pipeline_payload_audit.py
```

This command does **not** read `.env`, access `GEMINI_API_KEY`, or call Gemini. The full HTML text is not copied into the audit JSON; field values and their source references are retained.

### Capture the exact request and structured Gemini response

By default, the app keeps compact diagnostics (phase, model, character/KB size, approximate token count, duration, status, response fields, field-availability maps and merge decisions) but does not store the complete prompt/response. To capture the sanitized prompt, any provider response schema used, and the Pydantic-validated response for the next live comparison, set this environment variable **before** launching/restarting Streamlit:

```powershell
$env:ERASMUS_DEBUG_GEMINI_AUDIT = "1"
streamlit run app.py
```

Run a new live extraction and comparison, then download the comparison JSON. The `gemini_diagnostics` section contains the exact extraction request and one semantic request/validated response record per host candidate, alongside field-level and merge audits. The app continues to request `store=False` from the Gemini Interactions API. API keys are not written into the audit. The prompt/response snapshot does contain course information from the supplied syllabi, so treat the downloaded JSON as confidential and share it only with people who are allowed to see those documents.

To stop retaining full prompt/response snapshots in a later run:

```powershell
Remove-Item Env:ERASMUS_DEBUG_GEMINI_AUDIT
```

Without the flag, compact field, request-size, validation and merge diagnostics remain available, but a full prompt/response snapshot is not retained.

See `PIPELINE_AUDIT.md` for the root-cause analysis, candidate-by-candidate evidence flow, historical-output limitations and exact test results.

### Preserving assessment details when adding another candidate

When a user adds another destination candidate, the application records a signature
of each existing input record (uploaded filename and content hash, pasted text,
and user-entered name / ECTS override). During the resulting re-extraction, prior
assessment components are retained for an existing candidate only when its input
signature is unchanged. This protects already extracted assessment details from
being lost during a transient or incomplete re-parse. If the underlying document or
pasted text changes, unedited source-derived rows are not carried forward. Explicit
student edits and removals continue to be reconciled separately.

## Follow-up: concatenated JSON output from Gemini (2026-12-12)

The semantic comparison uses Gemini JSON MIME mode because the provider-side schema for the full nested comparison model was rejected as too complex. JSON MIME mode is a formatting hint, not a strict output grammar, so the model can occasionally append a second JSON object or trailing text. The response reader now uses `JSONDecoder.raw_decode` to read complete roots and records any repair it makes.

- A single complete JSON object remains the normal accepted response.
- Short leading preambles / Markdown fences and trailing prose after a complete JSON root are handled and recorded in response-normalization diagnostics.
- Concatenated candidate envelopes or individual candidate objects are combined only when they have consistent, unambiguous `candidate_index` identities. Candidates are returned in index order.
- Identical repeated candidate fragments are deduplicated and recorded. Conflicting records for the same index, malformed additional JSON, truncated JSON, and incompatible fragments are rejected and may trigger the existing single bounded validation-repair attempt.
- All accepted data is still validated against the complete Pydantic model. The parser does not accept or silently discard conflicting candidate data.

Regression tests cover trailing prose, Markdown fences, concatenated candidate envelopes, concatenated individual candidates, identical/conflicting duplicates, truncated or malformed fragments, and end-to-end parsing through `_gemini_generate`.


## Semantic comparison request strategy (2026-12-12)

The semantic comparison phase sends one request per host candidate rather than asking Gemini to return a large array of nested candidate analyses. Each request contains the same home-course profile and exactly one host profile. The model-facing schema is a compact `SemanticCandidateJudgement`: numerical similarity components, short topic lists, difficulty/workload reasons, challenges, confidence and an optional narrative. It excludes candidate indexes, qualitative academic-relevance labels, ECTS overlap, evidence objects and source references. The application attaches the stable candidate index, derives the qualitative label, creates evidence statements and binds existing source references locally. `candidate_request_count` and per-candidate payload sizes are recorded in exported diagnostics. This is intentionally a reliability trade-off: it uses one Gemini request per candidate, but reduces response size and prevents cross-candidate serialization errors.


## Failed extraction and previous reviews

A failed fresh extraction does not leave an older course review active. The app preserves compatible manual review choices, clears the active review and comparison key, and requires a successful Gemini extraction or an explicit deterministic local extraction before comparison can continue. Canonical Streamlit session keys (`review_home`, `review_candidates`, `review_candidate_ids`, `review_mode`, and `review_warnings`) remain initialized with empty values; only transient review-widget and source-text keys are removed. This avoids a Streamlit `KeyError` during the same rerun after invalidation. Previous Gemini failure diagnostics remain available in the session under **Previous Gemini failed attempts**.
