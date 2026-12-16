# Phase 2 Served Model Evaluation

## Overview

The Phase 2 served model was evaluated by replaying 90 days of CVE records through the production API and comparing the latest rankings saved in PostgreSQL with the V0 baseline. The replay covered 12,213 CVE records. The API used model version 1 for all 90 days; no fallback days were recorded.

The daily review capacity was K = 40. Capture@K measures the proportion of labelled CVEs in the relevant severity group that appeared in the first 40 ranked records. The V0 baseline prioritizes never-wait CWE records, then orders by publication time and CVE ID.

## Overall results

| Measure | Served model | V0 baseline | Labelled total |
|---|---:|---:|---:|
| Critical capture@K | 0.632 (787/1,245) | 0.457 (569/1,245) | 1,245 |
| High/Critical capture@K | 0.357 (2,259/6,325) | 0.294 (1,861/6,325) | 6,325 |

The served model exceeded the V0 baseline by 17.5 percentage points for Critical capture@K and 6.3 percentage points for High/Critical capture@K on this replay.

## Interpretation and limitations

These results show improved capture within the configured daily review capacity compared with V0 over the supplied replay period. They are retrospective measurements and depend on the supplied records, available severity labels, replay period, and K = 40 capacity. Capture@K is a triage measure; model scores are prioritization estimates, not CVSS scores, and do not replace analyst review.

## Detailed results

Per-day results, including model version, fallback status, and daily capture counts, are available in [`reports/served_report.md`](../reports/served_report.md).
