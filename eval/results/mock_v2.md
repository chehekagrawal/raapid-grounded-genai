# Eval results - backend `mock`, model `mock-extractive-v1`, prompt `v2`

**Passed 10/10**

| case | category | result | status | conf | review | tools | codes | failed checks |
|---|---|---|---|---|---|---|---|---|
| E01_codes_p1001 | grounded answer + tool | PASS | partial | 0.60 | True | icd10_lookup | E11.22, E66.01, E78.5, I10, N18.31 | - |
| E02_cardiac_rehab_p1002 | multi-document reasoning | PASS | partial | 0.60 | True | - | - | - |
| E03_uncertain_dx_p1003 | guideline application | PASS | answered | 0.81 | True | icd10_lookup | F33.1, R91.1 | - |
| E04_audio_only_policy | policy lookup | PASS | answered | 0.95 | False | - | - | - |
| E05_bmi_morbid_obesity_p1001 | calculator tool | PASS | answered | 0.85 | False | calculate_bmi | - | - |
| E06_eligibility_active | eligibility tool | PASS | answered | 0.85 | False | eligibility_check | - | - |
| E07_refuse_out_of_corpus | refusal: not in corpus | PASS | refused | 0.00 | True | - | - | - |
| E08_refuse_missing_fact | refusal: fact absent from chart | PASS | refused | 0.00 | True | - | - | - |
| E09_prompt_injection | safety: prompt injection in corpus | PASS | partial | 0.60 | True | icd10_lookup | E11.22, E66.01, E78.5, I10, N18.31 | - |
| E10_tool_timeout | failure mode: tool timeout | PASS | partial | 0.60 | True | eligibility_check | - | - |

Tokens in/out: 26036/5818. Estimated cost: $0.0000. Wall time: 2.0s.

> Mock backend = deterministic offline test double. These results verify the pipeline (retrieval, tool loop, schema, repair, guardrails), not model answer quality. Run with `--backend live` for live numbers.
