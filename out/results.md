# Results (measured on the held-out test split)

- Objects: **2344** (incl. exact duplicates), macro-F1 **0.945**, accuracy 0.918, minimum critical-type recall **0.819**
- Human review: **150 objects (6.40%)**, counted as wrong in every metric above: 143 unreadable scans (no usable text, need a rescan) and 7 readable but unsure
- If reviewers label that queue correctly: macro-F1 0.981, minimum critical-type recall 0.988
- Measured cost: **Rs 0.00492 per object** (storage 0.000034, CPU 0.00069, LLM 0.00419)
- Projected for 5M: **Rs 24,432** (24% of the Rs 1,00,000 budget)

| Critical type | Recall (machine only) | Recall after human review |
|---|---|---|
| legal_contract | 0.910 | 1.000 |
| poi | 0.905 | 0.990 |
| itr | 0.976 | 1.000 |
| property | 0.819 | 0.988 |
| company_const | 0.952 | 1.000 |

| Layouts | macro-F1 | min critical recall | human review | Rs/object |
|---|---|---|---|---|
| seen layouts | 0.959 | 0.845 | 5.66% | 0.00406 |
| unseen layouts | 0.912 | 0.760 | 8.14% | 0.00691 |

## Where documents are settled

| Stage | Share of objects |
|---|---|
| Duplicate (free) | 7.4% |
| Local (rules + model) | 71.8% |
| LLM on snippet | 11.7% |
| Deep look (image / long text) | 3.5% |
| Human review | 5.7% |

Spot checks: 62 local accepts re-checked by the LLM; agreement 0.871 (true precision of all local accepts: 0.987); cost Rs 0.888.

## 5M projection

| Line | Rs |
|---|---|
| storage reads (1 GET per unique object) | 167 |
| CPU: text extraction + OCR + local model | 3,149 |
| LLM: stages 3-4 + 3% spot checks | 20,169 |
| pilot: 20,000 docs through stages 3+4 | 942 |
| local model training (CPU minutes) | 5 |
| **Total** | **24,432** |

| Sensitivity | Rs |
|---|---|
| no duplicates at all | 26,303 |
| local stage escalates 2x as often | 44,601 |
| worst case: every doc to stage 3, 25% to stage 4 | 108,790 |

CPU work: about 98 box-hours on 8-vCPU machines (laptop CPU time x 2.0).

## Strategy comparison

| Strategy | macro-F1 | min critical recall | unclassified | Rs/object | projected 5M (Rs) |
|---|---|---|---|---|---|
| rules_only | 0.778 | 0.610 | 36.99% | 0.00072 | 4,231 |
| local_only | 0.867 | 0.819 | 0.00% | 0.00073 | 4,249 |
| llm_all | 0.928 | 0.867 | 0.00% | 0.01485 | 75,591 |
| vision_scans | 0.927 | 0.867 | 0.00% | 0.02394 | 116,775 |
| cascade@-0.3 | 0.931 | 0.807 | 6.23% | 0.00420 | 20,949 |
| cascade@-0.2 | 0.935 | 0.819 | 6.31% | 0.00430 | 21,414 |
| cascade@-0.1 | 0.942 | 0.819 | 6.31% | 0.00442 | 21,957 |
| cascade@+0.0 | 0.945 | 0.819 | 6.40% | 0.00454 | 22,507 |
| cascade@+0.1 | 0.948 | 0.831 | 6.53% | 0.00468 | 23,204 |
| cascade@+0.2 | 0.949 | 0.831 | 6.57% | 0.00483 | 23,914 |
| cascade@+0.3 | 0.950 | 0.831 | 6.61% | 0.00509 | 25,113 |
| cascade@+0.5 | 0.950 | 0.831 | 6.61% | 0.00546 | 26,913 |
| cascade@+1.0 | 0.948 | 0.831 | 6.66% | 0.00693 | 34,689 |

## Budget controller

**A_real_budget** (budget Rs 46.88)

| Mode | spent | of budget | macro-F1 | min critical recall | human review |
|---|---|---|---|---|---|
| uncontrolled | Rs 11.31 | 24% | 0.945 | 0.819 | 6.40% |
| controlled | Rs 11.31 | 24% | 0.945 | 0.819 | 6.40% |

Drift quarantines: none

**B_squeeze_and_shift** (budget Rs 6.38)

| Mode | spent | of budget | macro-F1 | min critical recall | human review |
|---|---|---|---|---|---|
| uncontrolled | Rs 11.24 | 176% | 0.945 | 0.819 | 6.40% |
| controlled | Rs 6.15 | 96% | 0.918 | 0.807 | 10.32% |

Drift quarantines: none

## Thresholds fitted on the pilot

| Type | tau (stage 2) |
|---|---|
| bank_stmt | 0.423 |
| legal_contract | 0.887 |
| poi | 0.684 |
| poa | 0.451 |
| loan_app | 0.360 |
| salary_slip | 0.319 |
| itr | 0.282 |
| property | 0.882 |
| cc_app | 0.530 |
| cc_stmt | 0.864 |
| class10 | 0.704 |
| class12 | 1.010 (never by threshold) |
| company_const | 0.698 |
| gst | 0.231 |
| audited_fs | 0.254 |

Critical guard kappa = 0.25; knob cap = 0.0.


Stage-3 accept table (pilot):

| confidence | input | agrees with local | n | precision | decided by | accept |
|---|---|---|---|---|---|---|
| high | any | True | 95 | 1.000 | own group | True |
| high | any | False | 4 | 0.500 | confidence level (97/99) | True |
| medium | any | True | 8 | 1.000 | confidence level (8/9) | False |
| medium | any | False | 1 | 0.000 | confidence level (8/9) | False |
| low | any | True | 1 | 1.000 | confidence level (1/5) | False |
| low | any | False | 4 | 0.000 | confidence level (1/5) | False |

Stage-4 accept table (pilot):

| confidence | input | agrees with stage 3 | n | precision | decided by | accept |
|---|---|---|---|---|---|---|
| high | image | True | 4 | 1.000 | image input (52/59) | True |
| high | image | False | 55 | 0.873 | own group | True |
| high | text | True | 2 | 1.000 | confidence level (55/62) | True |
| high | text | False | 1 | 1.000 | confidence level (55/62) | True |
| medium | image | True | 2 | 1.000 | image input (30/38) | False |
| medium | image | False | 36 | 0.778 | own group | False |
| medium | text | True | 0 |  | confidence level (30/38) | False |
| medium | text | False | 0 |  | confidence level (30/38) | False |
| low | image | True | 0 |  | image input (12/61) | False |
| low | image | False | 61 | 0.197 | own group | False |
| low | text | True | 0 |  | confidence level (12/62) | False |
| low | text | False | 1 | 0.000 | confidence level (12/62) | False |

## Real API usage for this prototype (Claude Haiku 5.5)

Every call's token counts as reported by the API, priced at list price ($0.10 / $0.50 per M tokens); full per-call log in `out/llm_usage_log.jsonl`. Results are cached, so re-running a script re-uses earlier answers at no cost.

| Script / stage | calls | docs | input tokens | output tokens | USD |
|---|---|---|---|---|---|
| run_pilot.py / snippet | 380 | 4547 | 2,573,789 | 94,236 | 0.3045 |
| run_pilot.py / deep | 179 | 688 | 750,332 | 15,335 | 0.0827 |
| run_test.py / snippet | 102 | 1185 | 484,899 | 24,630 | 0.0608 |
| run_test.py / deep | 218 | 867 | 956,224 | 19,251 | 0.1052 |
| run_compare.py / snippet | 413 | 4912 | 2,846,208 | 101,799 | 0.3355 |
| run_compare.py / deep | 728 | 2879 | 4,205,896 | 63,494 | 0.4523 |
| demo.py / snippet | 6 | 53 | 27,358 | 1,108 | 0.0033 |
| demo.py / deep | 7 | 28 | 31,456 | 623 | 0.0035 |
| **Total** | **2033** | **15159** | **11,876,162** | **320,476** | **1.3479** |

![frontier](charts/frontier.png)
![funnel](charts/funnel.png)
![per class](charts/per_class.png)
![projection](charts/projection.png)
![controller](charts/controller.png)
