# Classifying 5 million bank documents under ₹1,00,000

A working prototype for classifying 5 million bank documents into 15 types (plus "out of scope") for under ₹1,00,000.
Each document goes to the cheapest method whose answers a labelled pilot shows are right:

1. checksum dedupe;
2. one read (built-in text or CPU OCR);
3. Indian-convention rules and a local model;
4. Claude Haiku on a text snippet;
5. Claude Haiku on the page image;
6. a person.

- **Pipeline design (flowchart):** [`docs/flowchart.pdf`](docs/flowchart.pdf)
- **Approach (two pages):** [`docs/approach.pdf`](docs/approach.pdf)
- **Full measured results:** [`out/results.md`](out/results.md)

## Results on the proxy test set

The proxy test set is a synthetic stand-in for the bank's bucket: 4,101 files across all 15 types plus out-of-scope look-alikes. It includes:
- cover pages;
- rotated and cut scans;
- misleading file names;
- duplicates;
- deliberately unreadable scans.

Thresholds are fitted on a 1,757-file pilot. The numbers below are on the other 2,344 files only.

| Measure | Bar | Result |
|---|---|---|
| Macro-F1 | ≥ 0.85 | **0.945** |
| Lowest critical-type recall, machine only | ≥ 0.90 | 0.819 (Property & Collateral): below |
| … on legible files only | ≥ 0.90 | **0.944** |
| … once the review queue is resolved (rescan, then label) | ≥ 0.90 | **0.988** |
| Sent to a person | reported | 150 of 2,344 (6.4%): 143 unreadable, 7 unsure |
| Cost per object (GET + CPU + LLM) | | ₹0.0049 |
| Projected for 5M objects | ≤ ₹1,00,000 | **₹24,432** |

Machine-only critical recall falls short of 0.90 for one type, Property & Collateral, because of unreadable scans: 11 of its 83 test files are deliberately unreadable. On the other files, every critical type is at least 0.944 by machine alone. "Resolved" assumes unreadable scans are rescanned and every queued file is then labelled correctly.

Costs are at the brief's rate card. Every real LLM call is logged in `out/llm_usage_log.jsonl`.

## Run it: the pipeline on real documents, no API key needed

```bash
git clone https://github.com/PRANAV3506/idfy-assignment.git && cd idfy-assignment
brew install tesseract                     # or: apt-get install tesseract-ocr
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python demo.py
```

`demo.py` runs the whole pipeline on the 301 test documents in `data/sample/docs/`. These are PDFs, scans, photos,
Word, Excel, e-mails and more, across all 16 labels, and none of them was used to fit anything. It takes under a
minute on a laptop.

| Stage | Without a key | With `--live` |
|---|---|---|
| 0 · checksum dedupe | runs here | runs here |
| 1 · read the file (built-in text or Tesseract OCR) | runs here, CPU time measured | runs here |
| 2 · rules + local model, per-type thresholds | runs here | runs here |
| 3–4 · Claude Haiku on a snippet / the page image | **replays the answer Claude gave for that document in the recorded run, with its real token count and cost** | asks Claude live |
| 3–4 · accept-or-escalate decision | runs here | runs here |
| 5 · human-review queues | runs here | runs here |

The demo prints macro-F1, accuracy, critical recall, the human-review share, and cost per document
(storage read + CPU measured here + LLM tokens). Per-document results go to `out/demo_results.csv`, including
where each LLM answer came from. On this sample it gives macro-F1 0.948 and ₹0.0050 per document. Its lowest machine-only critical recall is 0.636: Property has 11 files in the sample and 4 of them are unreadable scans sent to a person. Once the queue is resolved it is 1.000. It makes the
same prediction as the full run on all 301 files.

If this machine's OCR reads a scan slightly differently, the input no longer matches the recording exactly.
The demo then reuses the answer recorded for that document and says so in its output.

To check the recorded answers, or to run on your own documents, see *Use your own API key* below.

## All 2,344 test files, and the other experiments (offline, free)

```bash
PDC_LLM_OFFLINE=1 .venv/bin/python run_test.py         # the cascade on every test file → out/summary.json
PDC_LLM_OFFLINE=1 .venv/bin/python run_compare.py      # rules-only / local-only / LLM-everything / vision / cascade
PDC_LLM_OFFLINE=1 .venv/bin/python run_controller.py   # budget controller and drift scenarios
.venv/bin/python report.py                             # out/results.md + charts
.venv/bin/python make_docs.py                          # docs/flowchart.pdf + docs/approach.pdf (needs Google Chrome)
```

These start from the text already extracted from every file (`data/cache/extract.jsonl`), so they need neither the
full document set nor Tesseract. Stages 3–4 replay the recorded answers (`data/cache/llm_*.jsonl`).

## Use your own API key: live answers, and your own documents

1. Copy the template, then paste your Claude API key after `ANTHROPIC_API_KEY=`.
   Git ignores `.env`, and the code never prints the key.
   ```bash
   cp .env.example .env
   ```
   Or run `ant auth login` once instead, which needs no key file.
2. Run any of these:
   ```bash
   .venv/bin/python demo.py --live                                # the sample, every LLM answer asked live (≈ ₹1)
   .venv/bin/python demo.py --verify 12                           # re-ask 12 recorded answers, check they match
   .venv/bin/python demo.py --docs ~/my-documents                 # your own files: type, stage, cost per file
   .venv/bin/python demo.py --docs ~/my-documents --labels my.csv # ... plus accuracy
   ```

**Notes on live runs:**
- **Your own documents:** `--docs` runs any folder of PDFs, scans, photos, Word, Excel, PowerPoint, e-mails or
  text files through the same fitted pipeline. Without a key, it still runs stages 0–2, and whatever the local stage
  cannot settle goes to the review queue.
- **Labels file:** `--labels` takes a CSV with the columns `file,label`. A label can be a number 0–15, a short name
  (`bank_stmt`, `legal_contract`, `poi`, `poa`, `loan_app`, `salary_slip`, `itr`, `property`, `cc_app`, `cc_stmt`,
  `class10`, `class12`, `company_const`, `gst`, `audited_fs`, `out_of_scope`) or the full type name.
- **Recorded answers are never changed.** Live answers are stored apart from them, in `out/live_answers_*`.
- **All 2,344 test files asked live:** rebuild the full document set first (`./run_all.sh`, ≈ 0.9 GB, about
  $1.50 of Claude Haiku). The deep look needs the page images. `run_test.py` on its own reuses the recorded
  answers and asks only for inputs that were not recorded.
- **Spend cap:** a hard cap stops all LLM calls. Set it with `PDC_SPEND_CAP_USD` in `.env` (default $1.50).
  The whole sample asked live costs about ₹1.
- **What is sent:** before any text goes to the LLM, Aadhaar, PAN and account numbers are masked.
  For scans, the deep look sends the page image as it is.
- **No API at all:** `PDC_MOCK_LLM=1` swaps in a simulated LLM so the code paths run. Its numbers are marked as not real.

No credentials are included in this repository.

## Rebuild from scratch

`./run_all.sh` does the following (`python gen/make_sample.py` then redraws the demo sample):
- regenerates the synthetic corpus (seeded);
- extracts text, which needs `brew install tesseract`;
- fits the pilot with real LLM calls;
- reruns every step.

## Layout

| Path | What |
|---|---|
| `pipeline/extract.py` | Stage 0 (checksum dedupe) and stage 1 (one read: built-in text, OCR, e-mail and Office attachments) |
| `pipeline/rules.py`, `pipeline/idnums.py`, `pipeline/local_model.py` | Stage 2: rules (Aadhaar Verhoeff, PAN / GSTIN / CIN / IFSC) and the TF-IDF + logistic-regression model |
| `pipeline/llm.py` | Stages 3–4: batched Claude Haiku calls, ID masking, cache, cost log, spend cap, offline replay |
| `pipeline/cascade.py` | Routing and every accept-versus-escalate rule |
| `pipeline/controller.py` | Budget controller and drift monitor |
| `pipeline/extrapolate.py` | Cost per format, re-weighted to the 5M manifest |
| `run_pilot.py` | Fits thresholds and accept tables on the pilot split (never on test files) |
| `run_test.py` | Scores the test split: accuracy, cost per object, 5M projection, spot checks |
| `gen/` | Synthetic proxy-bucket generator (`build_hard.py`, layered on the base generator `build.py`) |
| `demo.py` | The pipeline run live on the sample documents, or on a folder of your own (`--docs`) |
| `.env.example` | Template for your own API key and spend cap (copy to `.env`) |
| `data/` | Manifest, labels, fitted model, caches, and `sample/`: 301 test documents. The full document set (≈ 0.9 GB) is not included; `run_all.sh` rebuilds it |
| `out/` | Measured results, design comparison, controller test, charts |
