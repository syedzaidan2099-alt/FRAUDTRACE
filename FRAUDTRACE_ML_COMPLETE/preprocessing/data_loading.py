"""Dataset loaders, de-duplication and leakage-aware train/val/test splitting."""
from __future__ import annotations
import csv
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import config
from preprocessing.text_cleaning import (normalize_url, registered_domain, template_key, clean_text,
                                         clean_email_text)

csv.field_size_limit(sys.maxsize)


# ----------------------------------------------------------------------------- splitting
def split3(df: pd.DataFrame, label_col: str, group_col: str | None = None, seed: int = config.SEED):
    """Return (train, val, test) DataFrames, ~70/15/15.

    With ``group_col`` the split is group-disjoint (no group appears in two partitions) and
    approximately stratified (StratifiedGroupKFold, 7 folds: 1 test, 1 val, 5 train).
    """
    df = df.reset_index(drop=True)
    if group_col is None:
        tr, rest = train_test_split(df, test_size=config.VAL_FRAC + config.TEST_FRAC,
                                    stratify=df[label_col], random_state=seed)
        va, te = train_test_split(rest, test_size=0.5, stratify=rest[label_col], random_state=seed)
        return tr, va, te
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1)
    for k, (_, idx) in enumerate(sgkf.split(df, df[label_col], df[group_col])):
        folds[idx] = k
    return df[folds >= 2], df[folds == 1], df[folds == 0]


def assert_disjoint(a: pd.DataFrame, b: pd.DataFrame, col: str, what: str):
    overlap = set(a[col]) & set(b[col])
    if overlap:
        raise AssertionError(f"LEAKAGE: {len(overlap)} shared {what} between partitions")


# ----------------------------------------------------------------------------- URLs
def load_url_strings() -> pd.DataFrame:
    """ESDAUNG PhishDataset (balanced 20k). Columns: url, label (1 = phishing)."""
    p = config.DATA_DIRS["url"] / "esdaung_phishdataset_balanced_20000.csv"
    df = pd.read_csv(p)
    raw_n = len(df)
    df["norm"] = df["url"].map(normalize_url)
    # conflicting labels for the same normalised URL -> drop entirely; otherwise keep one copy
    conflict = df.groupby("norm")["label"].nunique()
    df = df[~df["norm"].isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates("norm").reset_index(drop=True)
    df["group"] = df["url"].map(registered_domain)
    df.attrs["dropped"] = raw_n - len(df)
    return df


def load_url_tabular() -> pd.DataFrame:
    """Vrbancic 'small' dataset: 111 precomputed numeric features + `phishing` label. No raw URLs."""
    p = config.DATA_DIRS["url"] / "vrbancic_dataset_small.csv"
    df = pd.read_csv(p)
    raw_n = len(df)
    df = df.drop_duplicates().reset_index(drop=True)   # 1,240 exact duplicate rows
    df.attrs["dropped"] = raw_n - len(df)
    return df


# ----------------------------------------------------------------------------- SMS
def load_sms() -> pd.DataFrame:
    p = config.DATA_DIRS["sms"] / "sms_spam_collection.tsv"
    df = pd.read_csv(p, sep="\t", header=None, names=["label_str", "text"],
                     quoting=csv.QUOTE_NONE, encoding="utf-8")
    raw_n = len(df)
    df["label"] = (df["label_str"] == "spam").astype(int)
    df["clean"] = df["text"].map(clean_text)
    df = df.drop_duplicates("clean").reset_index(drop=True)
    df["group"] = df["text"].map(template_key)
    df.attrs["dropped"] = raw_n - len(df)
    return df


# ----------------------------------------------------------------------------- Email
def _read_email_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIRS["email"] / name, engine="python")


def load_emails(include_spam_as_ood: bool = False):
    """Phishing = Nazario (label 1). Legitimate = SpamAssassin label 0 ('ham').

    SpamAssassin label 1 is *spam*, not phishing, so it is never used as a training class; it is
    returned separately (second value) purely as an out-of-distribution diagnostic.
    """
    def drop_bounces(d: pd.DataFrame) -> pd.DataFrame:   # mailbox metadata, neither ham nor phishing
        return d[~d["sender"].astype(str).str.contains("MAILER-DAEMON", na=False)].copy()

    naz = drop_bounces(_read_email_csv("Nazario.csv"))
    naz["label"] = 1
    sa = drop_bounces(_read_email_csv("SpamAssasin.csv"))
    ham = sa[sa["label"] == 0].copy()
    spam = sa[sa["label"] == 1].copy()
    ham["label"] = 0

    def prep(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["subject"] = d["subject"].fillna("").astype(str)
        d["body"] = d["body"].fillna("").astype(str)
        d["raw_text"] = d["subject"] + " \n " + d["body"].str[:20_000]
        d["clean_unscrubbed"] = d["raw_text"].map(clean_text)      # kept only for the leakage diagnostic
        d["clean"] = d["raw_text"].map(clean_email_text)
        d = d[d["clean"].str.len() > 20]
        d = d.drop_duplicates("clean").reset_index(drop=True)
        d["group"] = d["raw_text"].map(template_key)
        return d

    both = prep(pd.concat([naz, ham], ignore_index=True))
    return both, prep(spam)
