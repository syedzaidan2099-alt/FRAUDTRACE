"""Module 1a - phishing URL detection from RAW URL strings (ESDAUNG PhishDataset).

Model: character n-gram TF-IDF + L2 logistic regression (C picked on the validation split).
Primary evaluation uses a registered-domain-disjoint split; a plain random split is also
reported to show how much domain leakage would have inflated the numbers.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score

import config
from evaluation.metrics import classification_summary, save_confusion_png, write_report
from preprocessing.data_loading import load_url_strings, split3, assert_disjoint
from preprocessing.text_cleaning import normalize_url
from training.common import parse_args, already_trained, save_model, print_metrics, file_sha256

NAME = "url_text_model"


def make_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=3, max_features=250_000,
                                  sublinear_tf=True, lowercase=True, dtype=np.float32)),
        ("clf", LogisticRegression(C=C, max_iter=2000, solver="liblinear")),
    ])


def main():
    args = parse_args(__doc__)
    if already_trained(NAME, args.force):
        return
    df = load_url_strings()
    print(f"[data] {len(df)} unique URLs after dedup (dropped {df.attrs['dropped']}), "
          f"labels={df.label.value_counts().to_dict()}")

    tr, va, te = split3(df, "label", group_col="group")
    assert_disjoint(tr, te, "group", "registered domains (train/test)")
    assert_disjoint(tr, va, "group", "registered domains (train/val)")
    assert_disjoint(va, te, "group", "registered domains (val/test)")
    assert_disjoint(tr, te, "norm", "normalised URLs (train/test)")
    print(f"[split] domain-disjoint: train={len(tr)} val={len(va)} test={len(te)}")

    # --- hyper-parameter selection on validation only
    best = None
    for C in (0.5, 2, 8, 32):
        p = make_pipeline(C).fit(tr["norm"], tr["label"])
        f1 = f1_score(va["label"], p.predict(va["norm"]))
        print(f"  C={C:<5} val F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C)
    C = best[1]
    model = make_pipeline(C).fit(tr["norm"], tr["label"])

    def evaluate(part, tag):
        proba = model.predict_proba(part["norm"])[:, 1]
        return classification_summary(part["label"], (proba >= 0.5).astype(int), proba)

    report = {"module": "phishing_url_text", "dataset": "ESDAUNG PhishDataset balanced 20k",
              "chosen_C": C, "split": "registered-domain-disjoint (StratifiedGroupKFold)"}
    report["train"], report["val"], report["test"] = (evaluate(p, t) for p, t in
                                                      ((tr, "train"), (va, "val"), (te, "test")))
    for k in ("train", "val", "test"):
        print_metrics(k, report[k])
    gap = report["train"]["f1"] - report["test"]["f1"]
    report["overfitting_gap_f1_train_minus_test"] = gap
    print(f"[overfit] train-test F1 gap = {gap:.4f}")

    # --- leakage / shortcut diagnostics
    diag = {}
    tr_r, va_r, te_r = split3(df, "label", group_col=None)
    rand_model = make_pipeline(C).fit(tr_r["norm"], tr_r["label"])
    pr = rand_model.predict_proba(te_r["norm"])[:, 1]
    diag["random_split_test"] = classification_summary(te_r["label"], (pr >= .5).astype(int), pr)
    print_metrics("DIAG random (leaky) split", diag["random_split_test"])

    def shortcut(feat_fn, tag):
        from sklearn.linear_model import LogisticRegression as LR
        Xtr = np.c_[[feat_fn(u) for u in tr["url"]]]; Xte = np.c_[[feat_fn(u) for u in te["url"]]]
        m = LR(max_iter=1000).fit(Xtr, tr["label"]); p = m.predict_proba(Xte)[:, 1]
        diag[tag] = classification_summary(te["label"], (p >= .5).astype(int), p)
        print_metrics(f"DIAG {tag}", diag[tag])

    shortcut(lambda u: [len(u)], "baseline_length_only")
    shortcut(lambda u: [u.lower().startswith("https"), u.lower().split("//")[-1].startswith("www.")],
             "baseline_scheme_and_www_only")
    report["diagnostics"] = diag

    # --- top features
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    names = np.array(vec.get_feature_names_out()); coef = clf.coef_[0]
    order = np.argsort(coef)
    report["top_phishing_ngrams"] = names[order[-25:]][::-1].tolist()
    report["top_legit_ngrams"] = names[order[:25]].tolist()
    print("[top phishing n-grams]", report["top_phishing_ngrams"][:12])

    report["limitations"] = [
        "Legitimate URLs were sampled from a domain list (IP2Location) and phishing URLs from PhishTank "
        "(May-Jun 2021); the model learns that sampling distribution, not general web traffic.",
        "Phishing hosted on free/shared platforms is over-represented, so legitimate pages on those "
        "platforms (google.com, sharepoint.com, appspot.com ...) are at elevated false-positive risk.",
        "Lexical only: no page content, WHOIS age, DNS, TLS or reputation lookups.",
        "Dataset author notes some 'legitimate' URLs may be unlabelled phishing (label noise).",
        "Licence of the ESDAUNG data is not stated - confirm before commercial use.",
    ]
    write_report(NAME, report)
    save_confusion_png(report["test"]["confusion_matrix"], ["legit", "phish"],
                       "URL model - test (domain-disjoint)", config.REPORTS_DIR / f"{NAME}_confusion.png")
    save_model(NAME, model, {
        "module": "phishing_url", "algorithm": "char 3-5gram TF-IDF + LogisticRegression",
        "input": "raw URL string", "classes": {"0": "legitimate", "1": "phishing"},
        "threshold": 0.5, "uncertain_band": list(config.UNCERTAIN_BAND), "chosen_C": C,
        "train_rows": len(tr), "val_rows": len(va), "test_rows": len(te),
        "test_metrics": report["test"], "data_sha256": file_sha256(
            config.DATA_DIRS["url"] / "esdaung_phishdataset_balanced_20000.csv"),
        "limitations": report["limitations"],
    })


if __name__ == "__main__":
    main()
