"""Data-integrity and leakage tests (run against the shipped dataset folder)."""
import pandas as pd
import pytest

from preprocessing.data_loading import (load_emails, load_sms, load_url_strings, load_url_tabular, split3)


def _disjoint(a, b, col):
    return not (set(a[col]) & set(b[col]))


def test_url_split_is_domain_disjoint_and_deduplicated():
    df = load_url_strings()
    assert df["norm"].is_unique
    tr, va, te = split3(df, "label", group_col="group")
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert _disjoint(a, b, "group") and _disjoint(a, b, "norm")
    assert abs(len(te) / len(df) - 0.15) < 0.04
    assert te["label"].nunique() == 2 and tr["label"].nunique() == 2


def _need(*rel):
    import config
    root = config.DATA_DIRS["url"].parent if "url" in config.DATA_DIRS else None
    return [r for r in rel if root is None or not (root / r).exists()]


@pytest.mark.skipif(bool(_need("01_phishing_urls/vrbancic_dataset_small.csv")), reason="raw Vrbancic CSV omitted from ZIP (see README)")
def test_tabular_duplicates_removed():
    df = load_url_tabular()
    assert not df.duplicated().any()
    assert df["phishing"].isin([0, 1]).all() and df.isna().sum().sum() == 0


def test_sms_unique_and_template_disjoint():
    df = load_sms()
    assert df["clean"].is_unique
    tr, va, te = split3(df, "label", group_col="group")
    assert _disjoint(tr, te, "group") and _disjoint(tr, va, "group")


@pytest.mark.skipif(bool(_need("03_phishing_emails/Nazario.csv", "03_phishing_emails/SpamAssasin.csv")), reason="raw e-mail CSVs omitted from ZIP (see README)")
def test_email_classes_come_from_the_documented_sources_only():
    both, spam = load_emails()
    assert set(both["label"]) == {0, 1}
    # SpamAssassin *spam* must never be inside the training frame
    assert not (set(both["clean"]) & set(spam["clean"]))
    assert not both["sender"].astype(str).str.contains("MAILER-DAEMON").any()


def test_email_artefact_scrubbing_removes_source_tokens():
    from preprocessing.text_cleaning import clean_email_text
    t = clean_email_text('Hi jose@monkey.org Content-Type: text/html; charset="UTF-8" [SAtalk] hello')
    for bad in ("monkey", "utf", "charset", "satalk", "text/html"):
        assert bad not in t
