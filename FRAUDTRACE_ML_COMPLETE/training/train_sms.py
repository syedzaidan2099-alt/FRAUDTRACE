"""Module 2 - scam / spam SMS detection (UCI SMS Spam Collection).

Model: word 1-2gram + char_wb 2-4gram TF-IDF -> logistic regression (class-weight balanced).
Decision threshold is tuned on the validation split (max F1), never on test.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.sparse import hstack
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.metrics import f1_score, precision_recall_curve

import config
from evaluation.metrics import classification_summary, save_confusion_png, write_report
from preprocessing.data_loading import load_sms, split3, assert_disjoint
from training.common import parse_args, already_trained, save_model, print_metrics, file_sha256

NAME = "sms_model"


def make_pipeline(C: float) -> Pipeline:
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True,
                                 dtype=np.float32)),
    ])
    return Pipeline([("feats", feats),
                     ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear"))])


def best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-9)
    return float(thr[int(np.argmax(f1))])


def main():
    args = parse_args(__doc__)
    if already_trained(NAME, args.force):
        return
    df = load_sms()
    print(f"[data] {len(df)} unique messages (dropped {df.attrs['dropped']} duplicates), "
          f"labels={df.label.value_counts().to_dict()}")
    tr, va, te = split3(df, "label", group_col="group")
    for a, b, n in ((tr, te, "train/test"), (tr, va, "train/val"), (va, te, "val/test")):
        assert_disjoint(a, b, "clean", f"messages ({n})")
    print(f"[split] train={len(tr)} val={len(va)} test={len(te)}")

    best = None
    for C in (1, 4, 16, 64):
        p = make_pipeline(C).fit(tr["clean"], tr["label"])
        f1 = f1_score(va["label"], p.predict(va["clean"]))
        print(f"  C={C:<4} val F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C, p)
    _, C, model = best
    thr = best_threshold(va["label"], model.predict_proba(va["clean"])[:, 1])
    print(f"[threshold] tuned on validation: {thr:.3f}")

    def ev(part):
        p = model.predict_proba(part["clean"])[:, 1]
        return classification_summary(part["label"], (p >= thr).astype(int), p)
    report = {"module": "scam_sms", "dataset": "UCI SMS Spam Collection v1", "chosen_C": C,
              "threshold": thr, "split": "template-disjoint (digits-normalised text prefix groups)"}
    report["train"], report["val"], report["test"] = ev(tr), ev(va), ev(te)
    for k in ("train", "val", "test"):
        print_metrics(k, report[k])
    report["overfitting_gap_f1_train_minus_test"] = report["train"]["f1"] - report["test"]["f1"]
    print(f"[overfit] train-test F1 gap = {report['overfitting_gap_f1_train_minus_test']:.4f}")

    # transparency: strongest word features
    wv = model.named_steps["feats"].transformer_list[0][1]
    nw = len(wv.get_feature_names_out()); coef = model.named_steps["clf"].coef_[0][:nw]
    names = np.array(wv.get_feature_names_out()); o = np.argsort(coef)
    report["top_spam_terms"] = names[o[-20:]][::-1].tolist()
    report["top_ham_terms"] = names[o[:20]].tolist()
    print("[top spam terms]", report["top_spam_terms"][:12])

    report["limitations"] = [
        "Trained on ~2000s UK/Singapore English SMS. It detects classic premium-rate / prize / "
        "'call now' spam, NOT modern smishing (parcel-fee links, bank KYC, UPI/OTP scams, WhatsApp job scams).",
        "Only 618 spam examples after de-duplication; small test set -> wide confidence intervals.",
        "English only; text is lower-cased and digits are abstracted before scoring.",
        "The dataset labels 'spam', which is broader than 'scam'; a 'ham' result is not proof of safety.",
    ]
    write_report(NAME, report)
    save_confusion_png(report["test"]["confusion_matrix"], ["ham", "spam"], "SMS model - test",
                       config.REPORTS_DIR / f"{NAME}_confusion.png")
    save_model(NAME, model, {
        "module": "scam_sms", "algorithm": "word+char TF-IDF + LogisticRegression(balanced)",
        "input": "SMS text", "classes": {"0": "ham", "1": "spam/scam"}, "threshold": thr,
        "uncertain_band": [max(0.0, thr - 0.15), min(1.0, thr + 0.15)], "chosen_C": C,
        "test_metrics": report["test"],
        "data_sha256": file_sha256(config.DATA_DIRS["sms"] / "sms_spam_collection.tsv"),
        "limitations": report["limitations"],
    })


if __name__ == "__main__":
    main()
