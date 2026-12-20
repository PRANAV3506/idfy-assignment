#!/usr/bin/env bash
# Full pipeline, end to end. Needs Tesseract (brew install tesseract) and Claude API access
# (ant auth login, or ANTHROPIC_API_KEY in .env). Set PDC_MOCK_LLM=1 to test without an API.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY gen/build_hard.py       # 1. synthesise the bucket: data/corpus, manifest.csv (free), labels.csv
$PY pipeline/extract.py     # 2. stage 0 (dedupe by checksum) + stage 1 (one read, text / OCR), CPU timed
$PY run_pilot.py --llm      # 3. fit rules, local model, every threshold, LLM accept rules on the pilot
$PY run_test.py             # 4. run the pipeline on the test split: accuracy, cost/object, 5M projection
$PY run_compare.py          # 5. rules-only / local-only / LLM-everything / vision-for-scans / knob sweep
$PY run_controller.py       # 6. budget controller + drift monitor scenarios
$PY report.py               # 7. out/results.md + out/charts/*.png
