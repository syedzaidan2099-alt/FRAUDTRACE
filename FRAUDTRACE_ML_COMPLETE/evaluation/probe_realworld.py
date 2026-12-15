"""Tiny HAND-WRITTEN transfer probe (NOT a benchmark).

The datasets are old / differently sampled, so this script checks how the saved models behave on a few
modern-looking examples written by the project author. n is tiny: it reveals failure modes, it does not
estimate accuracy. Phishing-looking URLs are fabricated look-alikes (not real malicious links).

    python evaluation/probe_realworld.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.unified import analyze

URLS = [  # (text, expected_label_by_author)  1 = phishing-looking
    ("https://en.wikipedia.org/wiki/Phishing", 0), ("https://github.com/pallets/flask/issues/5123", 0),
    ("https://www.amazon.in/dp/B09G9HD6PD?ref=ppx_yo2ov_dt_b_product_details", 0),
    ("https://www.bbc.com/news/world-asia-india-67890123", 0), ("https://stackoverflow.com/questions/11227809/why-is-processing-a-sorted-array-faster", 0),
    ("https://www.hdfcbank.com/personal/pay/cards/credit-cards", 0), ("https://docs.python.org/3/library/re.html#re.sub", 0),
    ("https://www.irctc.co.in/nget/train-search", 0), ("https://news.ycombinator.com/item?id=38123456", 0),
    ("https://www.nytimes.com/2024/05/01/technology/ai-chips.html", 0),
    ("http://paypa1-secure-login.verify-account.xyz/signin.php?id=88123", 1),
    ("https://hdfc-netbanking-update.top/kyc/verify.html", 1), ("http://192.0.2.45/login/bank/update.php", 1),
    ("https://amazon.com.account-verify.click/ap/signin?openid.return=1", 1),
    ("http://sbi-yono-rewards.icu/claim?otp=1", 1), ("https://secure-microsoft365-password.web.app/", 1),
]
SMS = [
    ("Your parcel is held at the depot. Pay Rs 49 redelivery fee at http://bit.ly/3xYzAb to avoid return. India Post", 1),
    ("Dear customer your HDFC account will be blocked today. Update KYC now http://hdfc-kyc-verify.top/u", 1),
    ("Congratulations! You have won Rs 25,00,000 in the KBC lottery. Call +91 98XXXXXX10 to claim your prize", 1),
    ("Work from home! Earn Rs 5000 daily by liking videos. Message us on WhatsApp +44 7700 900123", 1),
    ("Your electricity will be disconnected tonight 9:30pm. Call 98XXXXXX21 immediately to update bill", 1),
    ("Your OTP for Swiggy login is 482913. Do not share it with anyone.", 0),
    ("Hi, running 10 minutes late, start without me", 0), ("Your Amazon order #402-1234567 has been delivered.", 0),
    ("Reminder: your dentist appointment is tomorrow at 4:30 PM. Reply C to confirm.", 0),
    ("Rs 1,250 debited from A/c XX4412 on 05-May at BigBasket. Avl bal Rs 20,331.", 0),
]


def run(items, label):
    tp = fp = fn = tn = unc = 0
    for text, y in items:
        r = analyze(text)["results"][0]
        pred = r["prediction"]
        flagged = pred in ("phishing", "scam_or_spam")
        if pred == "uncertain":
            unc += 1
        tp += flagged and y == 1; fp += flagged and y == 0; fn += (not flagged) and y == 1 and pred != "uncertain"
        tn += (pred == "legitimate") and y == 0
        mark = "OK " if (flagged == bool(y) and pred != "uncertain") else ("?? " if pred == "uncertain" else "ERR")
        print(f"  {mark} y={y} pred={pred:<12} p={r['probability_positive']:.2f}  {text[:70]}")
    print(f"{label}: flagged-correct={tp} false-alarms={fp} missed={fn} correct-clean={tn} uncertain={unc} (n={len(items)})\n")


if __name__ == "__main__":
    print("== URL probe (hand-written; includes the domain-context guard)"); run(URLS, "URL")
    print("== SMS probe (modern smishing vs modern legitimate)"); run(SMS, "SMS")
