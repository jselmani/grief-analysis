"""
Clean raw r/GriefSupport posts and emit a tidy CSV for analysis.

Input:  data/raw/grief_support_posts.json
Output: data/processed/grief_posts_clean.csv
"""

import csv
import json
import os
import re
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
RAW_FILE = os.path.join(PROJECT_DIR, "data", "raw", "grief_support_posts.json")
OUTPUT_FILE = os.path.join(PROJECT_DIR, "data", "processed", "grief_posts_clean.csv")


def clean_text(text):
    if not text:
        return ""

    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"www\.\S+", "", text)

    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&#x200B;", "", text)

    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r">\s?", "", text)

    text = re.sub(r"(?i)edit\s*\d*\s*:", "", text)
    text = re.sub(r"(?i)eta:", "", text)
    text = re.sub(r"(?i)tldr:?", "", text)
    text = re.sub(r"(?i)tl;dr:?", "", text)

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def categorize_loss_type(flair):
    if not flair:
        return "Unknown"
    f = flair.lower()

    if any(x in f for x in ["dad", "mom", "parent"]):
        return "Parent Loss"
    if any(x in f for x in ["child", "infant", "pregnancy", "infertility"]):
        return "Child/Pregnancy Loss"
    if "sibling" in f:
        return "Sibling Loss"
    if "grandparent" in f:
        return "Grandparent Loss"
    if any(x in f for x in ["partner", "spouse"]):
        return "Partner Loss"
    if any(x in f for x in ["aunt", "uncle", "cousin", "niece", "nephew"]):
        return "Extended Family Loss"
    if "friend" in f:
        return "Friend Loss"
    if "pet" in f:
        return "Pet Loss"
    if "anticipatory" in f:
        return "Anticipatory Grief"
    if "ambiguous" in f:
        return "Ambiguous Grief"
    if "delayed" in f:
        return "Delayed Grief"
    if "multiple" in f:
        return "Multiple Losses"

    post_type_terms = [
        "advice", "vent", "anger", "guilt", "comfort", "void", "does anyone",
        "thoughts", "support", "memoriam", "relationship", "trauma", "suicide",
        "complicated", "estrangement", "violence", "covid", "illness",
        "anniversary", "other",
    ]
    if any(x in f for x in post_type_terms):
        return "General/Other"

    return "Unknown"


def process_posts():
    print("Loading raw data...")
    with open(RAW_FILE, "r", encoding="utf-8") as f:
        raw_posts = json.load(f)
    print(f"Raw posts loaded: {len(raw_posts)}")

    cleaned = []
    for post in raw_posts:
        selftext = post.get("selftext", "")
        title = post.get("title", "")
        if not selftext or selftext in ("[removed]", "[deleted]"):
            continue

        body = clean_text(selftext)
        clean_title = clean_text(title)
        if len(body) < 50:
            continue

        created_utc = post.get("created_utc", 0)
        created_dt = datetime.fromtimestamp(created_utc, tz=timezone.utc)
        flair = post.get("link_flair_text")

        cleaned.append({
            "id": post.get("id", ""),
            "title": clean_title,
            "text": body,
            "full_text": f"{clean_title}. {body}",
            "score": post.get("score", 0),
            "num_comments": post.get("num_comments", 0),
            "created_utc": created_utc,
            "created_date": created_dt.strftime("%Y-%m-%d"),
            "created_year_month": created_dt.strftime("%Y-%m"),
            "day_of_week": created_dt.strftime("%A"),
            "hour_of_day": created_dt.hour,
            "flair": flair or "",
            "loss_category": categorize_loss_type(flair),
            "author": post.get("author", "[deleted]"),
            "upvote_ratio": post.get("upvote_ratio", 0),
            "word_count": len(body.split()),
            "char_count": len(body),
        })

    cleaned.sort(key=lambda x: x["created_utc"], reverse=True)
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    fieldnames = list(cleaned[0].keys()) if cleaned else []
    with open(OUTPUT_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cleaned)

    print(f"\nPosts retained: {len(cleaned)} (dropped {len(raw_posts) - len(cleaned)})")

    word_counts = [p["word_count"] for p in cleaned]
    print(f"Word counts: mean={sum(word_counts)/len(word_counts):.0f}, "
          f"median={sorted(word_counts)[len(word_counts)//2]}, "
          f"min={min(word_counts)}, max={max(word_counts)}")

    categories = {}
    for p in cleaned:
        categories[p["loss_category"]] = categories.get(p["loss_category"], 0) + 1
    print("\nLoss category distribution:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count} ({count / len(cleaned) * 100:.1f}%)")

    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    process_posts()
