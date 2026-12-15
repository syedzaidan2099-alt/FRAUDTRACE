"""Module 3 - phishing e-mail detection.

Phishing class  = Nazario corpus (label 1, 4 MAILER-DAEMON rows removed).
Legitimate class = SpamAssassin 'ham' (label 0).
SpamAssassin 'spam' is NOT phishing and is never trained on; it is used only as an out-of-distribution
diagnostic ("how often do ordinary spam mails get flagged as phishing?").

Features come from subject + body text ONLY. sender / receiver / date / urls columns are deliberately
excluded because they identify the source corpus (2002 mailing lists vs 2016-2022 phishing feeds).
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
from preprocessing.data_loading import load_emails, split3, assert_disjoint
from training.common import parse_args, already_trained, save_model, print_metrics, file_sha256

NAME = "email_model"


def make_pipeline(C: float) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=150_000,
                                  sublinear_tf=True, dtype=np.float32)),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=3000, solver="liblinear")),
    ])


def main():
    args = parse_args(__doc__)
    if already_trained(NAME, args.force):
        return
    df, ood_spam = load_emails()
    print(f"[data] {len(df)} unique e-mails, labels={df.label.value_counts().to_dict()}; "
          f"{len(ood_spam)} SpamAssassin spam kept aside for OOD diagnostic")
    tr, va, te = split3(df, "label", group_col="group")
    for a, b, n in ((tr, te, "train/test"), (tr, va, "train/val"), (va, te, "val/test")):
        assert_disjoint(a, b, "clean", f"e-mails ({n})")
    print(f"[split] template-disjoint: train={len(tr)} val={len(va)} test={len(te)}")

    best = None
    for C in (0.5, 2, 8, 32):
        p = make_pipeline(C).fit(tr["clean"], tr["label"])
        f1 = f1_score(va["label"], p.predict(va["clean"]))
        print(f"  C={C:<4} val F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, C, p)
    _, C, model = best

    def ev(part):
        p = model.predict_proba(part["clean"])[:, 1]
        return classification_summary(part["label"], (p >= .5).astype(int), p)
    report = {"module": "phishing_email", "chosen_C": C, "threshold": 0.5,
              "dataset": "Nazario (phishing) + SpamAssassin ham (legitimate)",
              "split": "template-disjoint (normalised subject+body prefix groups)"}
    report["train"], report["val"], report["test"] = ev(tr), ev(va), ev(te)
    for k in ("train", "val", "test"):
        print_metrics(k, report[k])
    report["overfitting_gap_f1_train_minus_test"] = report["train"]["f1"] - report["test"]["f1"]
    print(f"[overfit] train-test F1 gap = {report['overfitting_gap_f1_train_minus_test']:.4f}")

    # --- diagnostics
    diag = {}
    p_ood = model.predict_proba(ood_spam["clean"])[:, 1]
    diag["spamassassin_spam_flagged_as_phishing_rate"] = float((p_ood >= .5).mean())
    diag["spamassassin_spam_n"] = int(len(ood_spam))
    print(f"[diag] SpamAssassin SPAM (not phishing) predicted 'phishing': {diag['spamassassin_spam_flagged_as_phishing_rate']:.1%} of {len(ood_spam)}")

    # body-length-only and html-markup shortcut baselines
    from sklearn.linear_model import LogisticRegression as LR
    for tag, fn in (("baseline_log_length_only", lambda s: [np.log1p(len(s))]),
                    ("baseline_has_urltoken_only", lambda s: [float("urltoken" in s)])):
        m = LR(max_iter=500).fit(np.c_[[fn(s) for s in tr["clean"]]], tr["label"])
        p = m.predict_proba(np.c_[[fn(s) for s in te["clean"]]])[:, 1]
        diag[tag] = classification_summary(te["label"], (p >= .5).astype(int), p)
        print_metrics(f"DIAG {tag}", diag[tag])
    # how much of the score came from source artefacts? retrain the same model WITHOUT the scrubbing
    raw_model = make_pipeline(C).fit(tr["clean_unscrubbed"], tr["label"])
    pr = raw_model.predict_proba(te["clean_unscrubbed"])[:, 1]
    diag["without_artefact_scrubbing_test"] = classification_summary(te["label"], (pr >= .5).astype(int), pr)
    print_metrics("DIAG no-scrub (artefacts in)", diag["without_artefact_scrubbing_test"])
    report["diagnostics"] = diag

    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    names = np.array(vec.get_feature_names_out()); o = np.argsort(clf.coef_[0])
    report["top_phishing_terms"] = names[o[-25:]][::-1].tolist()
    report["top_legit_terms"] = names[o[:25]].tolist()
    print("[top phishing terms]", report["top_phishing_terms"][:12])
    print("[top legit terms]   ", report["top_legit_terms"][:12])

    report["limitations"] = [
        "SOURCE CONFOUND: all phishing mails come from the Nazario corpus (2016-2022 era, mostly short "
        "'verify your account' lures) and all legitimate mails are SpamAssassin ham (2002 technical "
        "mailing-list traffic). The model can separate the two sources without understanding phishing, "
        "so the test scores overstate real-world accuracy.",
        "No modern legitimate transactional mail (receipts, bank notices, newsletters) is in the training data, "
        "so such mail may be falsely flagged.",
        "Text only (subject + body). Headers (SPF/DKIM/DMARC, Received chain, Reply-To mismatch), URL "
        "reputation and attachments are not analysed.",
        "Ordinary spam and phishing are different; the model was never trained on spam.",
        "Nazario/SpamAssassin compilation licence is unclear - verify before commercial use.",
    ]
    write_report(NAME, report)
    save_confusion_png(report["test"]["confusion_matrix"], ["legit", "phish"], "E-mail model - test",
                       config.REPORTS_DIR / f"{NAME}_confusion.png")
    save_model(NAME, model, {
        "module": "phishing_email", "algorithm": "word 1-2gram TF-IDF + LogisticRegression(balanced)",
        "input": "e-mail subject + body text", "classes": {"0": "legitimate", "1": "phishing"},
        "threshold": 0.5, "uncertain_band": list(config.UNCERTAIN_BAND), "chosen_C": C,
        "test_metrics": report["test"],
        "data_sha256": file_sha256(config.DATA_DIRS["email"] / "Nazario.csv"),
        "limitations": report["limitations"],
    })


if __name__ == "__main__":
    main()
