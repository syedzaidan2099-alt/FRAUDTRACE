"""Module 1b - phishing detection from PRE-COMPUTED URL/web features (Vrbancic et al., 2020).

IMPORTANT: this dataset ships 111 numeric features and NO raw URLs, and many features come from live
network look-ups (DNS, WHOIS age, TLS certificate, Google index, response time). A raw URL string
therefore cannot be scored by this model without re-implementing the authors' extractor and doing the
network look-ups. The model is exposed only through an endpoint that accepts the feature vector.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

import config
from evaluation.metrics import classification_summary, save_confusion_png, write_report
from preprocessing.data_loading import load_url_tabular, split3
from training.common import parse_args, already_trained, save_model, print_metrics, file_sha256

NAME = "url_tabular_model"


def main():
    args = parse_args(__doc__)
    if already_trained(NAME, args.force):
        return
    df = load_url_tabular()
    feats = [c for c in df.columns if c != "phishing"]
    print(f"[data] {len(df)} rows after removing {df.attrs['dropped']} exact duplicates; {len(feats)} features; "
          f"labels={df.phishing.value_counts().to_dict()}")
    tr, va, te = split3(df, "phishing")   # no domain info exists -> random stratified split only

    best = None
    for lr, leaves in ((0.1, 31), (0.05, 63), (0.1, 15)):
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=600,
                                           early_stopping=True, validation_fraction=0.1,
                                           n_iter_no_change=25, l2_regularization=1.0,
                                           random_state=config.SEED).fit(tr[feats], tr["phishing"])
        f1 = f1_score(va["phishing"], m.predict(va[feats]))
        print(f"  lr={lr} leaves={leaves} iters={m.n_iter_} val F1={f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, m, (lr, leaves))
    model = best[1]

    def ev(part):
        p = model.predict_proba(part[feats])[:, 1]
        return classification_summary(part["phishing"], (p >= .5).astype(int), p)
    report = {"module": "phishing_url_tabular", "dataset": "Vrbancic small (111 features)",
              "hyperparams": {"learning_rate": best[2][0], "max_leaf_nodes": best[2][1],
                              "n_iter": int(model.n_iter_)},
              "split": "random stratified (no domain/URL column available for grouping)"}
    report["train"], report["val"], report["test"] = ev(tr), ev(va), ev(te)
    for k in ("train", "val", "test"):
        print_metrics(k, report[k])
    report["overfitting_gap_f1_train_minus_test"] = report["train"]["f1"] - report["test"]["f1"]
    print(f"[overfit] train-test F1 gap = {report['overfitting_gap_f1_train_minus_test']:.4f}")

    # which features drive it? (permutation importance on validation) - also a leakage smell test
    sub = va.sample(min(3000, len(va)), random_state=config.SEED)
    pi = permutation_importance(model, sub[feats], sub["phishing"], n_repeats=3, scoring="f1",
                                random_state=config.SEED, n_jobs=1)
    order = np.argsort(pi.importances_mean)[::-1][:15]
    report["top_features_permutation"] = [(feats[i], round(float(pi.importances_mean[i]), 4)) for i in order]
    print("[top features]", report["top_features_permutation"][:8])

    net = [c for c in feats if any(k in c for k in ("ttl", "asn", "time_", "spf", "tls", "qty_nameservers",
                                                    "qty_mx", "google_index", "domain_google", "url_google",
                                                    "response", "qty_redirects", "ip"))]
    report["network_dependent_feature_examples"] = net[:20]
    report["limitations"] = [
        "Input must be the dataset's 111 pre-computed features; raw URLs cannot be scored.",
        "Several features need live DNS/WHOIS/TLS/Google-index lookups at inference time.",
        "No URL/domain column, so a domain-disjoint split was impossible; near-duplicate pages "
        "from the same site may sit on both sides of the split and inflate test scores.",
        "-1 is used by the dataset as 'unavailable' for some features; inputs must follow that convention.",
    ]
    write_report(NAME, report)
    save_confusion_png(report["test"]["confusion_matrix"], ["legit", "phish"],
                       "URL tabular - test", config.REPORTS_DIR / f"{NAME}_confusion.png")
    save_model(NAME, model, {
        "module": "phishing_url_tabular", "algorithm": "HistGradientBoostingClassifier",
        "input": "dict of 111 numeric features", "features": feats,
        "classes": {"0": "legitimate", "1": "phishing"}, "threshold": 0.5,
        "uncertain_band": list(config.UNCERTAIN_BAND), "test_metrics": report["test"],
        "data_sha256": file_sha256(config.DATA_DIRS["url"] / "vrbancic_dataset_small.csv"),
        "limitations": report["limitations"],
    })


if __name__ == "__main__":
    main()
