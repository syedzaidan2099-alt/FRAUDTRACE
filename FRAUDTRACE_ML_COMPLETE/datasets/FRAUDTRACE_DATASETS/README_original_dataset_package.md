# FRAUDTRACE_DATASETS

Small public datasets for the seven FRAUDTRACE ML modules.

## Read this first: what is actually in this package

| # | Module | Status in this ZIP |
|---|--------|--------------------|
| 1 | Phishing URL detection | **Included** - 2 datasets, downloaded and verified |
| 2 | Scam SMS detection | **Included** - 1 dataset, downloaded and verified |
| 3 | Phishing e-mail detection | **Included** - 2 files, downloaded and verified |
| 4 | Image manipulation / forgery | **Not included** - 1 candidate, manual download |
| 5 | Deepfake images | **Not included** - 2 candidates, scripted download (untested) |
| 6 | Audio deepfakes | **Not included** - 1 candidate, scripted download (untested) |
| 7 | Fake documents / certificates | **Not included** - 1 partial-fit candidate, scripted download (untested) |

**Why the gap.** The sandbox that built this package could only reach GitHub and PyPI. Hugging Face, Kaggle, Zenodo, UCI, OneDrive and Mendeley were all blocked, and I found no GitHub repository that actually bundles image, audio or document-forgery data (the repos I inspected held only code, model weights, score files or links). I did **not** substitute made-up or synthetic data.

For modules 5-7, `download_datasets.py` contains code to pull **capped samples** from Hugging Face. That code was run here only far enough to confirm it fails cleanly when the network is blocked (see `build_download_report.json`). It has **never completed a real download**, so treat it as untested: if a column name or file layout differs from the dataset cards I read, it may need a small fix.

Included data: about 40 MB uncompressed (see `datasets.csv` for exact sizes), far below the 500 MB budget, so there is room to enlarge the module 5-7 samples.

## Folder layout

```
FRAUDTRACE_DATASETS/
  01_phishing_urls/     vrbancic_dataset_small.csv, esdaung_phishdataset_balanced_20000.{xlsx,csv}, vrbancic_CITATION.cff
  02_scam_sms/          sms_spam_collection.tsv
  03_phishing_emails/   Nazario.csv, SpamAssasin.csv
  04_image_forgery/     (empty - manual)
  05_deepfake_images/   (empty - run script)
  06_audio_deepfake/    (empty - run script)
  07_fake_documents/    (empty - run script)
  datasets.csv          machine-readable details + links + licences
  download_datasets.py  downloader / validator
  requirements.txt
  build_download_report.json   what happened when the script ran in the build sandbox
```

## Included datasets

### 1. Phishing URLs

**Vrbancic et al. "Datasets for Phishing Websites Detection" - small variant** (`vrbancic_dataset_small.csv`)
- 58,645 rows: 27,998 legitimate (label 0), 30,647 phishing (label 1); 111 numeric features plus `phishing` label; no missing values.
- Licence: MIT (from the repo's `CITATION.cff`). Source: https://github.com/GregaVrbancic/Phishing-Dataset
- **Limitation:** features only, no raw URL strings. Suits gradient-boosting / tabular models, not text models.
- Cite: Vrbancic, Fister Jr., Podgorelec, *Data in Brief* 33 (2020), DOI 10.1016/j.dib.2020.106438.

**ESDAUNG PhishDataset, balanced** (`esdaung_phishdataset_balanced_20000.xlsx`, plus a `.csv` copy I converted: columns `label,url`)
- 20,000 raw URLs: 10,000 legitimate (0) / 10,000 phishing (1); 3 duplicate URLs.
- Phishing URLs from PhishTank (May-Jun 2021); legitimate URLs sampled from IP2Location domains (the author notes some may be unlabelled phishing). Source: https://github.com/ESDAUNG/PhishDataset
- **Licence: none stated** in the repository. Confirm with the author before commercial use.
- Paper: *Segmentation-based Phishing URL Detection*, WI-IAT '21, DOI 10.1145/3486622.3493983.
- Raw strings make it suitable for character-level models or fine-tuning a small text transformer.

### 2. Scam SMS

**SMS Spam Collection v.1** (`sms_spam_collection.tsv`, tab-separated `label<TAB>text`, no header)
- 5,574 messages: 4,827 ham / 747 spam; 403 duplicate texts.
- Licence: CC BY 4.0 (stated on the UCI page https://archive.ics.uci.edu/dataset/228/sms+spam+collection). The file is a GitHub mirror of the UCI data.
- **Limitation:** English SMS from roughly the 2000s (UK/Singapore sources). It is spam-oriented, not modern smishing (parcel, bank, OTP, UPI scams), so expect weak transfer to current scam texts and add newer data later.

### 3. Phishing e-mails

Both files come from https://github.com/rokibulroni/Phishing-Email-Dataset, a compilation of older public corpora. Only the two smaller files were taken (the repo's CEAS/Enron files are 44-66 MB each).

- `Nazario.csv`: 1,565 phishing e-mails (label 1 only). 4 rows are `MAILER-DAEMON` mailbox-metadata messages - drop them.
- `SpamAssasin.csv`: 5,809 e-mails, label 0 = 4,091, label 1 = 1,718. The repo does not document the label meaning in what I read; the counts fit 0 = ham / 1 = spam, but verify.
- Suggested use: Nazario (phishing) + SpamAssassin label-0 mail (legitimate) gives about 1,565 vs 4,091. SpamAssassin "spam" is spam, not phishing, so do not mix it into the phishing class.
- Columns: `sender, receiver, date, subject, body, urls, label` (column order differs between the two files).
- **Licence unclear.** The repo README shows a CC BY-SA 4.0 badge but ships no LICENSE file, and the underlying corpora carry their own terms. Verify before commercial use.

## Not included - candidates (details in `datasets.csv`)

| Module | Candidate | Source | Licence | Notes |
|---|---|---|---|---|
| 4 Image forgery | COVERAGE (copy-move, originals + forgeries) | https://github.com/wenbihan/coverage (data on OneDrive/Baidu) | non-commercial research | Manual download. Count (~100 pairs) is a third-party summary I could not verify. |
| 5 Deepfake image | CIFAKE (HF copy) | https://huggingface.co/datasets/yanbax/CIFAKE_autotrain_compatible | MIT | AI-generated vs real, 32x32, **not faces**. |
| 5 Deepfake image | 140k Real and Fake Faces (HF copy) | https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces | not verified | StyleGAN faces only; full set is huge, script takes a capped sample. |
| 6 Audio | Deepfake Audio Detection v4 | https://huggingface.co/datasets/garystafford/deepfake-audio-detection | CC BY 4.0 | 933 real + 933 synthetic clips; FLAC on the Hub, script converts to WAV. |
| 7 Documents | RealText-V2 (one-shard sample) | https://huggingface.co/datasets/vankey/RealText-V2 | **CC BY-NC 4.0** | Tampered text-in-image documents, not ID cards or certificates specifically. |

Gaps I could not close: a small, clearly licensed **certificate / ID-card forgery** set; a small **face-swap deepfake** set (as opposed to GAN faces); and a verified small copy of **CASIA** for image forgery.

## How to use

```bash
pip install -r requirements.txt
python download_datasets.py --list                 # show dataset ids
python download_datasets.py --skip-hf              # re-verify the GitHub sources only
python download_datasets.py                        # also try the Hugging Face samples
python download_datasets.py --only audio_garystafford --per-class 500
python download_datasets.py --doc-budget-mb 60 --only docs_realtext_v2
```

The script verifies SHA-256 checksums and row counts for the included files, and writes `download_report.json`. It exits non-zero if a download fails; it never reports a dataset as downloaded unless files were written.

## Licence summary

| Dataset | Licence | Commercial use? |
|---|---|---|
| Vrbancic phishing (small) | MIT | Yes |
| ESDAUNG PhishDataset | none stated | Unknown - ask the author |
| SMS Spam Collection | CC BY 4.0 | Yes, with attribution |
| Nazario / SpamAssassin (compilation) | unclear | Unknown - verify |
| COVERAGE | non-commercial research | No |
| CIFAKE | MIT | Yes |
| 140k faces | not verified | Unknown |
| Garystafford audio | CC BY 4.0 | Yes, with attribution |
| RealText-V2 | CC BY-NC 4.0 | **No** |

If FRAUDTRACE is a commercial product, check the "unknown" and non-commercial rows before training on them. This is a summary, not legal advice.

## Responsible use

These datasets are for training and evaluating **detectors**. The phishing URLs and e-mails are real-world malicious samples: do not open the URLs, and handle the e-mail bodies as untrusted content.
