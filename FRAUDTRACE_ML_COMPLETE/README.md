# FRAUDTRACE_ML

Python ML backend for FRAUDTRACE: specialised fraud-screening models, a unified inference function and a FastAPI
service for your Next.js app. **CPU-only** (no PyTorch / CUDA needed), so the RTX 2050 is irrelevant and the whole
thing fits comfortably in 16 GB RAM.

> **Update 3 - Module 07 (document fraud) trained, SYNTHETIC-ONLY.** Trained on the supplied 160-page synthetic receipt set
> (80 pristine / 80 forged, one fixed-position altered-total edit; the dataset's own README says it is for smoke tests and
> pipeline integration only). It is a working, tested pipeline, **not** a real-world forgery detector: its results are
> flagged `reliability: very_low`, `risk_level: unknown`, and are excluded from the overall risk summary. Find it Again!, AIForge-Doc,
> DocTamper etc. could not be downloaded here (hosts blocked / gated); retrain with `python main.py train --only document_fraud --force`
> once a real dataset is available.
>
> **Update (FRAUDTRACE_ML_COMPLETE).** A 4th module is now trained: **deepfake / manipulated face image** (small public
> real/fake face set, see section 3b). **Image forgery (04) and document fraud (07) are STILL untrained**: this build
> environment could only reach GitHub and PyPI (Hugging Face, Kaggle, Zenodo, Mendeley blocked) and every GitHub-hosted
> CASIA 2.0 / CIFAKE copy found was stored in Git LFS, which could not be downloaded; no GitHub repo with bundled labelled
> forgery or document images was found. Nothing was synthesised or faked. Audio (06) was skipped by request.
>
> **Original note.** The dataset ZIP only contained data for **3 of the 7 modules** (URL, SMS, e-mail).
> The image-forgery, deepfake-image, audio-deepfake and document-fraud folders held only `README.txt` stubs
> (the original downloader could not reach Hugging Face from its sandbox). For those four modules the code, trainers
> and API routes exist and are tested, but **no model was trained and none is faked**: the API answers
> `model_unavailable` with no prediction. Section 4 explains how to enable them.

## 1. Module status

| # | Module | Status | Data used | Model |
|---|---|---|---|---|
| 1a | Phishing URL (raw URL) | **Trained** | ESDAUNG PhishDataset (19,643 unique URLs) | char 3-5-gram TF-IDF + logistic regression |
| 1b | Phishing URL (pre-computed features) | **Trained** | Vrbancic *small* (57,405 unique rows, 111 features) | HistGradientBoosting |
| 2 | Scam / spam SMS | **Trained** | UCI SMS Spam Collection (5,134 unique) | word + char TF-IDF + logistic regression |
| 3 | Phishing e-mail | **Trained** (low reliability, see 3) | Nazario (phishing) + SpamAssassin ham | word 1-2-gram TF-IDF + logistic regression |
| 4 | Image manipulation | **No data - not trained** | no downloadable labelled data found (CASIA copies were Git-LFS only) | trainer ready |
| 5 | Deepfake / manipulated face image | **Trained** (low reliability, see 3b) | 1,289 real/fake face JPEGs (GitHub `himanshuarora05/deepfake_detection`, provenance unstated) | forensic features + HistGradientBoosting |
| 6 | Audio deepfake | **No data - not trained** | `06_audio_deepfake/` is empty | trainer ready |
| 7 | Document fraud | **Trained - synthetic data only (very low reliability, see 3c)** | 160 synthetic receipt pages (`07_fake_documents/synthetic_receipts`) | 128px patch forensic features + HistGradientBoosting, page score = max patch |

## 2. Dataset inspection (what is really in the ZIP)

| Dataset | Rows | Labels | Issues found / handled |
|---|---|---|---|
| ESDAUNG URLs (csv = xlsx copy) | 20,000 | 10,000 / 10,000 | 3 exact duplicates; **357 duplicates after normalising** scheme/`www.`/HTML escapes (removed). Collection artefacts: 97% of legit URLs are `https` vs 57% of phishing; legit URLs are mostly short homepages; 7% of phishing URLs contain `&amp;` (feed escaping). Legit URLs come from a domain list, so label noise is possible (stated by the author). Licence not stated. |
| Vrbancic small | 58,645 | 27,998 / 30,647 | 1,240 exact duplicates (removed); no missing values; **no raw URL column** and many features need live DNS/WHOIS/TLS look-ups; `-1` is a sentinel in 66 columns. |
| SMS Spam Collection | 5,574 | 4,827 ham / 747 spam (13% spam) | 403 duplicate texts (+37 after normalisation) removed; 2000s UK/Singapore SMS. |
| Nazario | 1,565 | all phishing | 4 `MAILER-DAEMON` rows removed. Mostly 2016-2022 lures sent to one `monkey.org` mailbox. |
| SpamAssassin | 5,809 | 4,091 label 0 / 1,718 label 1 | Label 0 = ham (mailing-list mail from 2002), 1 = spam (checked by reading samples). **Spam is not phishing, so it is never trained on**; it is only used as an out-of-distribution test. 3 bounce rows removed. |
| 04-07 folders | 0 files | - | Only `README.txt` placeholders. |

Class imbalance: URL balanced; SMS ~7:1 after de-duplication (handled with `class_weight="balanced"` and a validation-tuned threshold);
e-mail 2.7:1 (balanced class weights); tabular roughly balanced.

Datasets used together: the two URL sets are **not** merged (one has raw URLs, the other only precomputed features).
Nazario + SpamAssassin ham are combined into one binary task - which is exactly where the confound below comes from.

## 3. Results and honest caveats

Held-out **test** split (70/15/15; hyper-parameters and the SMS threshold chosen on validation only). Reproduce with
`python main.py train --force`. Training is deterministic (seed 42): I re-trained from scratch into a temp folder and
got identical metrics.

| Module | Test n | Accuracy | Precision | Recall | F1 | Train-test F1 gap | Split |
|---|---|---|---|---|---|---|---|
| URL (raw text) | 2,807 | 0.912 | 0.949 | 0.868 | 0.906 | +0.094 | registered-domain-disjoint |
| URL (111 features) | 8,611 | 0.958 | 0.959 | 0.963 | 0.961 | +0.030 | random (no URL/domain column exists) |
| SMS | 734 | 0.988 | 0.955 | 0.944 | 0.949 | +0.045 | template-disjoint |
| E-mail | 800 | 0.993 | 0.982 | 0.991 | 0.986 | +0.013 | template-disjoint |

**Final verification run (full retrain with `python main.py train --force`, scikit-learn 1.9.1, seed 42)** - the datasets
supplied in this round were byte-identical to the ones already bundled (no new labelled rows), so the retrained models
reproduced the shipped metrics exactly. Test-split metrics to 4 decimals:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| url_text_model | 0.9120 | 0.9485 | 0.8679 | 0.9064 |
| url_tabular_model | 0.9583 | 0.9591 | 0.9626 | 0.9608 |
| sms_model | 0.9877 | 0.9545 | 0.9438 | 0.9492 |
| email_model | 0.9925 | 0.9818 | 0.9908 | 0.9863 |

`pytest`: 37 passed. Modules 4-7 remain untrained because no image/audio/document data exists yet.

**3b. Deepfake / manipulated face image (new).** `python main.py train --only deepfake_image --force`, seed 42, 1,289 images
(589 real / 700 fake), stratified split **grouped by near-duplicate perceptual hash** (1,158 groups, disjointness asserted),
train 920 / val 184 / test 185. Held-out test:

| Module | Test n | Accuracy | Precision | Recall | F1 | ROC-AUC | Train-test F1 gap |
|---|---|---|---|---|---|---|---|
| deepfake_image (faces) | 185 | 0.8865 | 0.8435 | 0.9700 | 0.9023 | 0.953 | +0.081 |

Confusion matrix (test; rows = true real/fake): real 67 correct / 18 flagged fake; fake 97 caught / 3 missed. Biased toward
flagging "fake" (recall high, precision lower). Caveats: tiny test set (wide error bars); the repo author states no original
source, so "fake" may be edited/photoshopped faces rather than GAN faces; identities may overlap across splits; a file-format+size
baseline reaches 0.654 accuracy, so some of the signal may be capture/compression differences. Classical features, not a CNN.
Reliability is therefore marked low and `risk_level` is capped. The model is **not** validated on video frames, face swaps or modern generators.
The shared media trainer now uses this grouped split for all image modules (falls back to a stratified random split if images hash too alike).

**3c. Document fraud (new, synthetic-only).** `python main.py train --only document_fraud --force`, seed 42. Labels: authentic -> pristine,
forged -> forged. Supplied image-level split (112 / 24 / 24 pages; every page appears in exactly one split, asserted). The dataset's masks
label 128 px patches (>=20% overlap = forged, no overlap = pristine); 37,030 text-bearing patches; positives and up to 4x negatives are
used for fitting. A page's score is the maximum patch score over a full-page scan (no centre-crop, no position input); the page threshold
(0.9936) was chosen on the 24 validation pages only. Held-out **test pages** (n = 24):

| Level | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Page (test, 24 pages) | 0.8333 | 0.7333 | 1.0000 | 0.8462 | 0.9860 |
| Patch (test, 5,534 patches) | 0.9910 | 0.6063 | 1.0000 | 0.7549 | 0.9970 |

Test confusion (pages): pristine 9 correct / 4 flagged forged; forged 11 / 11 caught. Baseline using file size alone: accuracy 0.458,
AUC 0.413 (no format shortcut). A first attempt with whole-page global features scored below chance (test acc 0.375, AUC 0.350) because the
single edited box is tiny and the standard loader centre-crops it away; it was replaced by the patch model. **Caveats:** all pages come from
one procedural generator with one kind of edit at one position, the test set is 24 pages (very wide error bars), one near-duplicate hash group
spans train and test, and nothing here shows the model detects real receipts/IDs edited in real software. Do not use for real decisions.

Confusion matrices are in `evaluation/reports/*_confusion.png`, full metrics/diagnostics in `*_report.json`
and `SUMMARY.md`.

**Leakage / overfitting checks performed (and what they showed)**
* All splits are group-disjoint where a group exists (registered domain for URLs, near-duplicate template key for
  SMS/e-mail); disjointness is asserted in code and in `tests/test_data_and_leakage.py`.
* URL: a plain random split scores higher (F1 0.936 vs 0.906) - the gap is domain leakage that the grouped split removes.
  The raw-URL model overfits (train F1 = 1.00): the n-gram space is large. Treat 0.91 as an upper-ish figure.
* **URL shortcut:** a 2-feature baseline (`https` + starts-with-`www.`) reaches **0.929 accuracy**, higher than the model
  (0.912). The dataset is separable by how it was sampled, so the score says little about real phishing. I strip scheme
  and `www.` before the model sees the URL, but other sampling artefacts remain.
* **E-mail confound (important):** every phishing mail is from the Nazario corpus (2016-2022) and every legitimate mail is
  2002 SpamAssassin mailing-list traffic. With no cleaning the model scores F1 0.995 - it was reading `monkey.org`,
  charset strings and `[list]` tags. After scrubbing those it still scores 0.986 because era/style still separate the
  sources. **This number does not measure phishing detection.** Also, 22% of ordinary SpamAssassin *spam* is flagged as phishing.
  Treat the e-mail module as a demo-grade signal until you add modern legitimate mail (receipts, bank notices, newsletters).
* SMS: 618 spam examples after de-duplication; the 734-message test set has only ~89 spam -> wide error bars.

**Known weaknesses (observed, not hypothetical)**
* The URL model **falsely flags legitimate deep-path URLs on major sites** (GitHub issues 0.75, an Amazon product page 0.94,
  Google sign-in 0.97) because legit training URLs are mostly short homepages. I added a transparent guard
  (`inference/url_predictor.py`): on a short list of major domains, or open-publishing platforms like `docs.google.com` /
  `sharepoint.com` / `web.app`, a "phishing" output is downgraded to **"uncertain"** and the raw model probability is kept in
  `supporting_evidence.domain_context`. This is a patch, not a fix; add real top-site/legit-deep-link data.
* On a tiny hand-written probe (`python evaluation/probe_realworld.py`, 16 URLs + 10 modern SMS - illustrative, **not a
  benchmark**) there were no false alarms and no confident misses, but 9 of 26 items came back "uncertain" (incl. a parcel-fee
  smishing text and a WhatsApp job scam), consistent with SMS data being 20 years old.
* SMS data is classic premium-rate/prize spam, not UPI/OTP/KYC/parcel smishing. Add modern labelled data for India.
* The tabular URL model cannot score a raw URL. It needs the dataset's exact 111 features (several from live look-ups) and is
  exposed only at `/predict/url-features`.
* Licences: ESDAUNG (none stated), Nazario/SpamAssassin compilation (unclear) - confirm before commercial use.

**Why `risk_level` is capped:** modules with `reliability.level == "low"` (URL text, e-mail) never return `high`. This is a
deliberate policy in `inference/common.py::risk_from`, so the UI cannot present a weak model's output as certainty.

> **Packaging note (v3):** the 160 synthetic page images (`07_fake_documents/synthetic_receipts/`) are also omitted to fit the
> upload limit; masks, `labels.csv` and the split manifests are kept in `07_fake_documents/_synthetic_receipts_meta/`. Copy the page images
> back into `synthetic_receipts/pristine|forged/` (names are in `labels.csv`) to retrain; the trained model works without them.
>
> **Packaging note:** to fit the upload limit, this ZIP omits three large raw files you already have:
> `01_phishing_urls/vrbancic_dataset_small.csv`, `03_phishing_emails/Nazario.csv`, `03_phishing_emails/SpamAssasin.csv`.
> Trained models, reports and tests do not need them (the tests that do skip or use bundled data); copy them back from your
> earlier FRAUDTRACE_ML ZIP into `datasets/FRAUDTRACE_DATASETS/` before retraining URL-tabular or e-mail models.

## 4. Modules without data (4-7): how to enable them

Nothing was fabricated. To enable a module, put real labelled files in class-named folders and train:

| Module | Folder layout (class folder names are what the trainer reads) | Command |
|---|---|---|
| Image manipulation | `datasets/FRAUDTRACE_DATASETS/04_image_forgery/<any>/{authentic,tampered}/*.jpg\|png\|tif` (e.g. CASIA, COVERAGE - COVERAGE is non-commercial) | `python main.py train --only image_forgery` |
| Deepfake image | `05_deepfake_images/<subset>/{real,fake}/*` - one model per `<subset>`. **`faces_real_fake/` is already trained** (module 5); add e.g. a CIFAKE subset as another folder | `python main.py train --only deepfake_image` |
| Audio deepfake | `06_audio_deepfake/<subset>/{real,fake}/*.wav\|flac` | `python main.py train --only audio_deepfake` |
| Document fraud | `07_fake_documents/<subset>/{pristine,forged}/*` (document **images**; no PDFs) | `python main.py train --only document_fraud` |

The bundled `datasets/FRAUDTRACE_DATASETS/download_datasets.py` writes exactly these layouts for the Hugging Face
sources, but **it was never successfully run** by its author (see `build_download_report.json`); run it on your own
machine and check its output. RealText-V2 is CC BY-NC (non-commercial) and stores pristine as PNG / forged as JPG - the
trainer prints a warning if file format alone predicts the label, which would mean the model learns compression, not forgery.

How these trainers work: lightweight forensic features (ELA, noise residual, FFT spectrum, colour stats for images;
MFCC/LFCC/spectral stats for audio) + HistGradientBoosting. Features are cached in `models/_cache`, a model is never
retrained unless you pass `--force`, 3,000 files/class max by default. The pipeline was **smoke-tested only on tiny synthetic
data in a temp folder** (`tests/test_media_smoke.py`) to prove the code runs; those throw-away models are not shipped
and their scores mean nothing. Expect classical features to be clearly weaker than a fine-tuned CNN; if you later want a
pretrained backbone (e.g. EfficientNet-B0 / MobileNetV3 fit 4 GB VRAM), swap `preprocessing/image_features.py` - the rest
of the pipeline is unchanged. Without data I did not add it (extra dependency, nothing to validate on). Images with
no image model still get descriptive, non-verdict observations (size, EXIF `Software` tag, ELA summary).

## 5. Install, run, test (Windows PowerShell)

```powershell
cd FRAUDTRACE_ML
py -3.12 -m venv .venv            # Python 3.11/3.12 recommended
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py status             # which models exist
python main.py test               # 44 tests (2 skip when the large raw CSVs are absent) (data leakage, inference, API, media smoke tests)
python main.py predict "http://secure-paypa1.verify-login.top/signin.php"
python main.py predict --file suspicious.png
python main.py serve              # http://127.0.0.1:8000  (docs at /docs)
```
Retrain: `python main.py train` (skips models already saved; add `--force`; `--only url sms ...`). Trained models are
included in `models/`. They were built with scikit-learn 1.9.x; `requirements.txt` pins that minor version because
pickled models are version-sensitive (a mismatch produces a warning in `model_used.warnings` or a clear `model_load_failed` error -
fix by running `python main.py train --force`).

**Not verified:** I developed and tested on Linux (Python 3.12). Everything uses `pathlib` and CPU-only libraries, so Windows should
work, but I could not run it on Windows. Install problems will most likely be `soundfile` (audio only).

## 6. API (for your Next.js backend/frontend)

Start: `python main.py serve`. Env: `FRAUDTRACE_CORS_ORIGINS` (default `http://localhost:3000`), `FRAUDTRACE_API_KEY`
(if set, send header `X-API-Key`). **Call it from your Next.js server (route handler), not from the browser, and keep the key server-side.**

| Method & path | Body | Purpose |
|---|---|---|
| `GET /health`, `GET /models` | - | liveness; which modules are trained + test metrics |
| `POST /analyze` | `{"evidence": "<url / sms / email text>", "evidence_type"?: "url\|sms\|email\|url_features"}` | **unified**: detects type, routes to model(s) |
| `POST /analyze/file` | multipart `file`, optional `evidence_type` (`image\|audio`), `image_task` | unified for uploads (type from magic bytes) |
| `POST /predict/{url,sms,email,url-features,image,audio}` | module-specific | direct access to one module |

Limits: 15 MB uploads, 200k chars of text, 4,096 chars per URL. Errors always use one envelope with HTTP 400 (bad evidence),
413 (too large), 422 (unreadable file / validation), 500 (model/internal):
`{"status":"error","error":{"code":"invalid_evidence","message":"..."},"results":[]}`.

Success response (abridged):
```json
{
  "request_id": "56c1eb545ea3", "status": "ok", "evidence_type": "url",
  "type_detection": {"method": "single token with a URL scheme", "confidence": "high"},
  "summary": {"risk_level": "medium", "headline": "...", "disclaimer": "Automated screening result ..."},
  "results": [{
    "module": "phishing_url_text", "category": "phishing_url", "status": "ok",
    "prediction": "phishing",            // phishing | legitimate | uncertain | null when no model
    "confidence": 0.9999,                 // probability of the predicted class; null if uncertain / unavailable
    "probability_positive": 0.9999, "risk_level": "medium",
    "supporting_evidence": {"observations": ["..."], "model_signals": {...}, "linked_urls": [...]},
    "model_used": {"name": "url_text_model", "algorithm": "...", "test_f1": 0.906, "trained_at_utc": "..."},
    "reliability": {"level": "low", "reason": "..."}, "limitations": ["..."]
  }],
  "warnings": []
}
```
`status` per result is `ok` or `model_unavailable` (then `prediction`/`confidence` are `null` and `message` says why).
Predictions in the 0.35-0.65 band (SMS: threshold +/- 0.15) are returned as `uncertain`. Confidence is a raw model
probability, **not** a calibrated guarantee. Supporting evidence mixes rule-based *observations* (e.g. Reply-To mismatch,
raw-IP host, shortener) with the model's top contributing terms; observations are facts about the input, not verdicts.
Links found in SMS/e-mail are scored with the URL model and reported under `linked_urls` but never change the message's own prediction.

Minimal Next.js route handler:
```ts
// app/api/analyze/route.ts
export async function POST(req: Request) {
  const { evidence } = await req.json();
  const r = await fetch(`${process.env.ML_API_URL}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-API-Key": process.env.ML_API_KEY ?? "" },
    body: JSON.stringify({ evidence }),
  });
  return Response.json(await r.json(), { status: r.status });
}
```

Python use without HTTP: `from inference.unified import analyze; analyze("http://...")` (never raises on bad evidence; returns the error envelope).

## 7. Layout

```
FRAUDTRACE_ML/
  main.py  config.py  requirements.txt  README.md  pytest.ini
  datasets/FRAUDTRACE_DATASETS/   copy of the ZIP contents that were used (+ original README/downloader)
  preprocessing/  data_loading.py (dedup, loaders, group-aware splits)  text_cleaning.py  url_features.py
                  image_features.py  audio_features.py
  training/       train_url.py  train_url_tabular.py  train_sms.py  train_email.py
                  train_image_forgery.py  train_deepfake_image.py  train_audio_deepfake.py  train_document_fraud.py
                  media_training.py (shared trainer for modules 4-7)  common.py
  models/         *.joblib + *.meta.json (metrics, versions, limitations)  [_cache/ feature cache]
  inference/      registry.py  common.py  url_predictor.py  text_predictor.py  media_predictor.py  unified.py
  api/app.py      FastAPI service
  evaluation/     metrics.py  summarize.py  probe_realworld.py  reports/ (JSON, confusion PNGs, SUMMARY.md)
  tests/          data/leakage, inference, API and media smoke tests
```
