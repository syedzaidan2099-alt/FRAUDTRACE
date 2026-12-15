#!/usr/bin/env python3
"""
FRAUDTRACE dataset downloader.

Two kinds of sources are handled:

  A. Direct HTTPS downloads from GitHub (phishing URLs, SMS, phishing e-mails).
     These were downloaded and verified when this package was built.

  B. Hugging Face downloads (deepfake images, audio deepfakes, fake documents).
     These could NOT be run when the package was built (the build sandbox could
     not reach huggingface.co), so the code below is UNTESTED against the live
     service. It is written to cap what it pulls (samples per class / MB budget)
     so you stay inside the size target, and it reports honestly what it did.

  C. Manual items (COVERAGE image-forgery set) - printed as instructions.

Usage examples
  python download_datasets.py --list
  python download_datasets.py                       # everything reachable
  python download_datasets.py --skip-hf             # only the GitHub sources
  python download_datasets.py --only audio_garystafford,docs_realtext_v2
  python download_datasets.py --per-class 500 --doc-budget-mb 60

A machine-readable run summary is written to download_report.json.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
csv.field_size_limit(sys.maxsize)

# --------------------------------------------------------------------------
# A. Direct downloads (verified at build time; sha256 recorded for integrity)
# --------------------------------------------------------------------------
HTTP_DATASETS = [
    {
        "id": "phish_url_vrbancic",
        "dest": "01_phishing_urls/vrbancic_dataset_small.csv",
        "url": "https://raw.githubusercontent.com/GregaVrbancic/Phishing-Dataset/master/dataset_small.csv",
        "sha256": "2252b0d69252301880b1c87fe34b4f7fa646edaab67e3fc16f7779245085a492",
        "expect_rows": 58645,
        "also": [("01_phishing_urls/vrbancic_CITATION.cff",
                  "https://raw.githubusercontent.com/GregaVrbancic/Phishing-Dataset/master/CITATION.cff")],
    },
    {
        "id": "phish_url_esdaung",
        "dest": "01_phishing_urls/esdaung_phishdataset_balanced_20000.xlsx",
        "url": "https://raw.githubusercontent.com/ESDAUNG/PhishDataset/main/data_bal%20-%2020000.xlsx",
        "sha256": "58e4654e5e10587f297a258d7b7374b609752fabe90668917f511223e8655603",
        "xlsx_to_csv": "01_phishing_urls/esdaung_phishdataset_balanced_20000.csv",
        "expect_rows": 20000,
    },
    {
        "id": "sms_spam_uci",
        "dest": "02_scam_sms/sms_spam_collection.tsv",
        # GitHub mirror of the UCI SMS Spam Collection (5,574 messages)
        "url": "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
        "sha256": "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
        "expect_lines": 5574,
    },
    {
        "id": "email_nazario",
        "dest": "03_phishing_emails/Nazario.csv",
        "url": "https://raw.githubusercontent.com/rokibulroni/Phishing-Email-Dataset/main/Nazario.csv",
        "sha256": "b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184",
        "expect_rows": 1565,
    },
    {
        "id": "email_spamassassin",
        "dest": "03_phishing_emails/SpamAssasin.csv",
        "url": "https://raw.githubusercontent.com/rokibulroni/Phishing-Email-Dataset/main/SpamAssasin.csv",
        "sha256": "3bfe8f8abff89f69a98456be50413c2fcb20a476141116dd84ee1507b980c00e",
        "expect_rows": 5809,
    },
]

# --------------------------------------------------------------------------
# B. Hugging Face sources (UNTESTED at build time - see module docstring)
# --------------------------------------------------------------------------
HF_STREAM_DATASETS = [
    {
        "id": "deepfake_img_cifake",
        "repo": "yanbax/CIFAKE_autotrain_compatible",   # MIT; real CIFAR-10 vs Stable Diffusion fakes
        "kind": "image",
        "dest": "05_deepfake_images/cifake",
    },
    {
        "id": "deepfake_img_faces140k",
        "repo": "TheKernel01/140k-Real-and-Fake-Faces",  # FFHQ real vs StyleGAN fake; check licence
        "kind": "image",
        "dest": "05_deepfake_images/faces_140k_sample",
    },
    {
        "id": "audio_garystafford",
        "repo": "garystafford/deepfake-audio-detection",  # CC-BY-4.0; 933 real + 933 synthetic
        "kind": "audio",
        "dest": "06_audio_deepfake/garystafford_v4",
    },
]

HF_DOC_DATASET = {
    "id": "docs_realtext_v2",
    "repo": "vankey/RealText-V2",          # CC-BY-NC-4.0 (non-commercial!)
    "path_in_repo": "train/image/part000",  # one shard of ~1,000 files
    "dest": "07_fake_documents/realtext_v2_sample",
}

MANUAL = [
    {
        "id": "img_forgery_coverage",
        "text": (
            "COVERAGE (copy-move forgery: originals + forged images, with masks).\n"
            "  Source : https://github.com/wenbihan/coverage  (README links the data)\n"
            "  Data   : hosted on OneDrive / Baidu by the authors - download manually from the link in that README.\n"
            "  Licence: non-commercial research use only; cite Wen et al., ICIP 2016.\n"
            "  Put the unpacked files in 04_image_forgery/coverage/"
        ),
    },
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, retries: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fraudtrace-datasets/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            time.sleep(2 * attempt)
    raise RuntimeError(f"download failed after {retries} tries: {last}")


def count_csv_rows(p: Path) -> int:
    with p.open("r", encoding="utf-8", errors="replace", newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1  # minus header


def count_lines(p: Path) -> int:
    with p.open("rb") as f:
        return sum(1 for _ in f)


# --------------------------------------------------------------------------
# A. direct downloads
# --------------------------------------------------------------------------
def do_http(item: dict, out: Path) -> dict:
    res = {"id": item["id"], "status": "failed", "files": [], "notes": []}
    try:
        dest = out / item["dest"]
        if not dest.exists():
            fetch(item["url"], dest)
        for rel, url in item.get("also", []):
            if not (out / rel).exists():
                fetch(url, out / rel)
        digest = sha256_file(dest)
        if digest != item["sha256"]:
            res["notes"].append("sha256 differs from the build-time copy (upstream file may have changed)")
        if "expect_rows" in item and dest.suffix == ".csv":
            n = count_csv_rows(dest)
            if n != item["expect_rows"]:
                res["notes"].append(f"row count {n} != expected {item['expect_rows']}")
        if "expect_lines" in item:
            n = count_lines(dest)
            if n != item["expect_lines"]:
                res["notes"].append(f"line count {n} != expected {item['expect_lines']}")
        if "xlsx_to_csv" in item:
            try:
                import pandas as pd
                df = pd.read_excel(dest)
                df.columns = ["label", "url"]
                df.to_csv(out / item["xlsx_to_csv"], index=False)
                res["files"].append(item["xlsx_to_csv"])
            except Exception as e:  # noqa: BLE001
                res["notes"].append(f"xlsx->csv conversion skipped: {e}")
        res["files"].append(item["dest"])
        res["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["notes"].append(str(e))
    return res


# --------------------------------------------------------------------------
# B. Hugging Face (untested at build time)
# --------------------------------------------------------------------------
def _sniff_ext(b: bytes) -> str:
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if b[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if b[:4] == b"RIFF":
        return ".wav"
    if b[:4] == b"fLaC":
        return ".flac"
    return ".bin"


def do_hf_stream(item: dict, out: Path, per_class: int, to_wav: bool) -> dict:
    res = {"id": item["id"], "status": "failed", "files": [], "notes": ["UNTESTED at build time"]}
    try:
        from datasets import Audio, ClassLabel, Image, load_dataset
        media_cls = Image if item["kind"] == "image" else Audio

        ds = None
        for split in ("train", None):
            try:
                ds = load_dataset(item["repo"], split=split, streaming=True) if split else None
                if ds is not None:
                    break
            except Exception as e:  # noqa: BLE001
                res["notes"].append(f"split {split!r}: {e}")
        if ds is None:
            raise RuntimeError("could not open dataset (network blocked? repo moved?)")

        feats = ds.features
        media_col = next(k for k, v in feats.items() if isinstance(v, media_cls))
        label_col = "label" if "label" in feats else next(
            k for k, v in feats.items() if isinstance(v, ClassLabel))
        names = feats[label_col].names if isinstance(feats[label_col], ClassLabel) else None
        ds = ds.cast_column(media_col, media_cls(decode=False))
        ds = ds.shuffle(seed=42, buffer_size=5000)

        base = out / item["dest"]
        counts, scanned, max_scan = {}, 0, per_class * 40
        for ex in ds:
            scanned += 1
            lab = ex[label_col]
            lab = names[lab] if names and isinstance(lab, int) else str(lab)
            if counts.get(lab, 0) >= per_class:
                if scanned >= max_scan or (len(counts) >= 2 and all(v >= per_class for v in counts.values())):
                    break
                continue
            blob = ex[media_col]["bytes"]
            ext = _sniff_ext(blob)
            d = base / lab
            d.mkdir(parents=True, exist_ok=True)
            idx = counts.get(lab, 0)
            fn = d / f"{lab}_{idx:05d}{ext}"
            if item["kind"] == "audio" and to_wav:
                try:
                    import soundfile as sf
                    data, sr = sf.read(io.BytesIO(blob))
                    fn = fn.with_suffix(".wav")
                    sf.write(fn, data, sr)
                except Exception as e:  # noqa: BLE001
                    fn.write_bytes(blob)  # keep original container if conversion fails
                    res["notes"].append(f"wav conversion failed for one file, kept original: {e}")
            else:
                fn.write_bytes(blob)
            counts[lab] = idx + 1
            if scanned >= max_scan:
                break
        if not counts:
            raise RuntimeError("no samples written")
        res["files"].append(item["dest"] + "/<class>/*")
        res["notes"].append(f"samples written per class: {counts}")
        if len(counts) < 2:
            res["notes"].append("WARNING: only one class found - dataset order may be sorted; raise --per-class")
        res["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["notes"].append(str(e))
    return res


def do_hf_docs(item: dict, out: Path, budget_mb: float, per_class: int) -> dict:
    res = {"id": item["id"], "status": "failed", "files": [], "notes": ["UNTESTED at build time"]}
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        entries = [e for e in api.list_repo_tree(item["repo"], path_in_repo=item["path_in_repo"],
                                                 repo_type="dataset") if hasattr(e, "size")]
        pristine = [e for e in entries if e.path.lower().endswith(".png")]   # per dataset card: png = pristine
        forged = [e for e in entries if e.path.lower().endswith((".jpg", ".jpeg"))]  # jpg = forged
        res["notes"].append(f"shard lists {len(pristine)} pristine(.png) and {len(forged)} forged(.jpg) files")
        budget, used, got = int(budget_mb * 1024 * 1024), 0, {"pristine": 0, "forged": 0}
        base = out / item["dest"]
        for i in range(max(len(pristine), len(forged))):          # alternate classes
            for cls, pool in (("pristine", pristine), ("forged", forged)):
                if i >= len(pool) or got[cls] >= per_class:
                    continue
                e = pool[i]
                if used + e.size > budget:
                    continue
                p = hf_hub_download(item["repo"], e.path, repo_type="dataset", local_dir=str(base / "_raw"))
                dst = base / cls
                dst.mkdir(parents=True, exist_ok=True)
                Path(p).replace(dst / Path(e.path).name)
                used += e.size
                got[cls] += 1
        if sum(got.values()) == 0:
            raise RuntimeError("nothing downloaded (budget too small, or file layout differs from the card)")
        res["notes"].append(f"downloaded {got} (~{used / 1048576:.1f} MB)")
        res["files"].append(item["dest"] + "/{pristine,forged}/*")
        res["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["notes"].append(str(e))
    return res


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT), help="output root (default: this folder)")
    ap.add_argument("--only", default="", help="comma-separated dataset ids")
    ap.add_argument("--skip-hf", action="store_true", help="skip Hugging Face sources")
    ap.add_argument("--per-class", type=int, default=1000, help="max samples per class for HF image/audio/doc sets")
    ap.add_argument("--doc-budget-mb", type=float, default=80, help="MB budget for the fake-document sample")
    ap.add_argument("--keep-flac", action="store_true", help="keep audio in original format instead of WAV")
    ap.add_argument("--list", action="store_true", help="list dataset ids and exit")
    a = ap.parse_args()
    out = Path(a.out)
    only = {s.strip() for s in a.only.split(",") if s.strip()}

    all_ids = ([d["id"] for d in HTTP_DATASETS] + [d["id"] for d in HF_STREAM_DATASETS]
               + [HF_DOC_DATASET["id"]] + [m["id"] for m in MANUAL])
    if a.list:
        print("\n".join(all_ids))
        return 0

    def wanted(i):  # noqa: ANN001
        return not only or i in only

    report = []
    for d in HTTP_DATASETS:
        if wanted(d["id"]):
            print(f"[A] {d['id']} ...", flush=True)
            report.append(do_http(d, out))
    if not a.skip_hf:
        for d in HF_STREAM_DATASETS:
            if wanted(d["id"]):
                print(f"[B] {d['id']} (Hugging Face, untested) ...", flush=True)
                report.append(do_hf_stream(d, out, a.per_class, to_wav=not a.keep_flac))
        if wanted(HF_DOC_DATASET["id"]):
            print(f"[B] {HF_DOC_DATASET['id']} (Hugging Face, untested) ...", flush=True)
            report.append(do_hf_docs(HF_DOC_DATASET, out, a.doc_budget_mb, a.per_class))
    for m in MANUAL:
        if wanted(m["id"]):
            print(f"[C] {m['id']}: manual download required\n{m['text']}\n")
            report.append({"id": m["id"], "status": "manual", "files": [], "notes": [m["text"]]})

    (out / "download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    for r in report:
        print(f"{r['status'].upper():7s} {r['id']}")
        for n in r["notes"]:
            if r["status"] != "manual":
                print(f"         - {n}")
    bad = [r for r in report if r["status"] == "failed"]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
