# Erasmus Course Advisor — Future Improvements

This document records possible next steps for the project. They are **not part of the current implementation** and are not required to use the submitted version. The current scope should remain stable for the present delivery: students provide the course guides, review the extracted information, and compare one UdL course with one or more MENDELU candidates.

## 1. Improve extraction quality and coverage

- Expand the regression corpus with more real syllabus layouts, languages, PDF variants and table structures. Add manually checked expected outputs for important fields so parser changes can be measured rather than judged only by visual inspection.
- Improve extraction of course aims, formal learning outcomes, assessed skills, topic hierarchies, academic level and workload scope. Keep these evidence types separate instead of mapping them into one generic description field.
- Add stronger duplicate detection and conflict handling when a guide repeats assessment criteria, topics or course metadata in different sections.
- Consider optional OCR for scanned PDFs, with an explicit warning that OCR-derived text may need more manual review.
- Improve the review screen so users can compare each extracted field with its source passage and correct uncertain values before running semantic comparison.

## 2. Strengthen academic comparison

- Develop a more explicit mapping between learning outcomes and assessed skills, distinguishing formal outcomes, assessment-specific objectives and broader course aims in both the score and the explanation.
- Introduce a topic hierarchy or subject taxonomy to distinguish direct matches, related concepts and broad domain similarity more consistently.
- Calibrate score ranges and confidence labels against a larger set of comparisons reviewed by academic staff or course coordinators. Track false positives as carefully as missed matches.
- Keep academic similarity, ECTS volume compatibility, topic-specific credit overlap and practical Erasmus suitability as separate dimensions. Only estimate topic-specific ECTS overlap when the syllabus provides defensible credit or workload allocations.
- Explore many-to-many recognition: a combination of destination courses may cover one home course, or one destination course may contribute to more than one home requirement. This would require explicit ECTS constraints, topic-coverage rules and safeguards against double counting.

## 3. Improve course availability and catalogue support

- Add optional validation of destination-course availability by semester, teaching language, exchange-student eligibility and mobility conditions. These details should be tied to dated official sources because they can change independently of the syllabus.
- Explore a curated, versioned catalogue for frequently used institutions as an optional convenience layer. Keep user-supplied guides available so the tool does not become restricted to a fixed list of universities.
- Record source URL or filename, academic year, retrieval date and document version for every course profile. Provide a clear way to identify profiles that may be out of date.

## 4. Improve usability and transparency

- Add a side-by-side evidence view showing the home-course passage, host-course passage, interpretation and resulting comparison for each important match or gap.
- Make it easier to distinguish “not present in the supplied document”, “not extracted”, “not applicable” and “not assessed”. These states should never be collapsed into a single empty value.
- Add a comparison history export/import workflow so students can continue reviewing a prepared comparison without keeping course data in a permanent server-side catalogue.
- Improve accessibility, multilingual interface text and guidance for students who are unfamiliar with ECTS or academic recognition terminology.

## 5. Operational improvements

### Gemini API free-tier constraint

A significant project constraint was the use of the **Gemini Developer API Free Tier** during development and testing. This made it possible to build and evaluate the integration without a paid API budget, but it limited the volume and repeatability of live tests and would constrain usage if several people used the application at the same time. The free tier has restricted model availability and rate limits; Google evaluates limits such as requests per minute (RPM), input tokens per minute (TPM) and requests per day (RPD). The effective limits depend on the model, project and usage tier, can change, and should be checked in Google AI Studio rather than hardcoded into the application. The current comparison design makes one independent semantic request per destination candidate, so larger candidate sets consume more requests.

Possible follow-up work:

- Evaluate the application under a paid or institution-managed Gemini API project, with explicit budget controls and monitoring, before offering it to a wider group. A paid tier provides higher rate limits, but usage should still be monitored and cost limits should be planned.
- Reduce request and token consumption where possible without sacrificing comparison reliability; measure the effect using the retained regression corpus.
- Keep the model/provider configuration replaceable so another approved model or provider can be evaluated if quotas, price or availability become a bottleneck.
- For a hosted evaluator demonstration, support deployment-platform secrets (for example, Streamlit `st.secrets`) and restrict access to named viewers. Do not expose a developer's personal API key in the repository, downloadable project or browser. Add request limits or a temporary demonstration window because every live test would consume the owner's quota.

The Free Tier also has a different data-use position from the paid tier in Google's current pricing documentation: requests in the Free Tier may be used to improve Google products, while the paid tier indicates they are not. Before sending non-public or sensitive material, review Google's current terms and the applicable data-use conditions. This is especially important if the app is later used with documents beyond publicly available course guides.

- Monitor request latency, quota use, validation failures and cache hit rates without logging API keys or unnecessary course content.
- Keep extraction caching tied to both input fingerprints and an explicit pipeline version. Continue to provide a deliberate refresh action when users need to rerun an unchanged document.
- Add an optional evaluation mode that runs a fixed benchmark set and reports extraction accuracy, evidence traceability, score stability and processing cost across model or prompt changes.

## Suggested order

| Priority | Improvement | Reason |
|---|---|---|
| 1 | Review API tier, quota and data-use constraints | Establishes realistic limits and privacy expectations for live testing and any hosted demo. |
| 2 | Expand the manually reviewed regression corpus | Gives objective protection against regressions in extraction and comparison. |
| 3 | Improve field-to-source evidence review | Directly addresses trust and makes missing information easier to diagnose. |
| 4 | Calibrate academic scores with human-reviewed examples | Helps ensure that scores and confidence labels mean what users think they mean. |
| 5 | Improve semester, language and exchange eligibility checks | Makes recommendations more practically usable. |
| 6 | Explore many-to-many course matching | Adds substantial value, but requires careful ECTS and double-counting rules. |
| 7 | Optional institutional catalogue | Could improve convenience, but introduces ongoing maintenance and should not replace document upload in the near term. |

## Out of scope for the current delivery

The items above are ideas for future development, not unfinished promises. The current version remains a document-based decision-support tool. It does not determine official recognition, replace an academic coordinator, submit a Learning Agreement, guarantee course availability or maintain an authoritative institutional catalogue.
