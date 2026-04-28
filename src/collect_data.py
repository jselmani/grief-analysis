"""
Collect posts from r/GriefSupport via the Arctic Shift archival API.

Output: data/raw/grief_support_posts.json
"""

import json
import os
import time

import requests

SUBREDDIT = "GriefSupport"
API_BASE = "https://arctic-shift.photon-reddit.com/api/posts/search"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
OUTPUT_FILE = os.path.join(PROJECT_DIR, "data", "raw", "grief_support_posts.json")
BATCH_SIZE = 100
REQUEST_DELAY = 1.5
TARGET_POSTS = 3000


def fetch_batch(before=None):
    params = {"subreddit": SUBREDDIT, "limit": BATCH_SIZE, "sort": "desc"}
    if before:
        params["before"] = str(int(before))
    try:
        resp = requests.get(API_BASE, params=params, timeout=30)
        if resp.status_code != 200:
            print(f"  HTTP {resp.status_code}: {resp.text[:300]}")
            return []
        return resp.json().get("data", [])
    except Exception as e:
        print(f"  request failed: {e}")
        return []


def collect_all_posts():
    all_posts = {}
    before = None
    page = 0

    print(f"Collecting from r/{SUBREDDIT} (target ~{TARGET_POSTS} posts)")
    while len(all_posts) < TARGET_POSTS:
        page += 1
        print(f"  page {page}: ", end="", flush=True)
        posts = fetch_batch(before=before)
        if not posts:
            print("no more data.")
            break

        new_count = 0
        for post in posts:
            post_id = post.get("id")
            selftext = post.get("selftext", "")
            if not selftext or selftext in ("[removed]", "[deleted]"):
                continue
            if len(selftext.strip()) < 50:
                continue
            if post_id and post_id not in all_posts:
                all_posts[post_id] = post
                new_count += 1

        timestamps = [p.get("created_utc", 0) for p in posts if p.get("created_utc")]
        if timestamps:
            before = min(timestamps)

        print(f"{new_count} new (total {len(all_posts)})")
        if new_count == 0:
            print("  no new posts; stopping.")
            break
        time.sleep(REQUEST_DELAY)

    return list(all_posts.values())


def print_summary(posts):
    from datetime import datetime, timezone

    print(f"\nCollection complete: {len(posts)} posts")
    if not posts:
        return

    timestamps = [p.get("created_utc", 0) for p in posts]
    min_date = datetime.fromtimestamp(min(timestamps), tz=timezone.utc).strftime("%Y-%m-%d")
    max_date = datetime.fromtimestamp(max(timestamps), tz=timezone.utc).strftime("%Y-%m-%d")
    print(f"Date range: {min_date} to {max_date}")

    lengths = [len(p.get("selftext", "")) for p in posts]
    print(f"Text length: mean={sum(lengths)/len(lengths):.0f}, min={min(lengths)}, max={max(lengths)} chars")

    flairs = {}
    for p in posts:
        flair = p.get("link_flair_text") or "No Flair"
        flairs[flair] = flairs.get(flair, 0) + 1
    print("\nTop 15 flairs:")
    for flair, count in sorted(flairs.items(), key=lambda x: -x[1])[:15]:
        print(f"  {flair}: {count} ({count / len(posts) * 100:.1f}%)")

    scores = [p.get("score", 0) for p in posts]
    print(f"\nScore: mean={sum(scores)/len(scores):.1f}, median={sorted(scores)[len(scores)//2]}, max={max(scores)}")
    print(f"Saved to {OUTPUT_FILE}")


def main():
    print(f"Source: r/{SUBREDDIT} via Arctic Shift")
    print("Testing API connection...", end=" ", flush=True)
    try:
        resp = requests.get(API_BASE, params={"subreddit": SUBREDDIT, "limit": 1}, timeout=15)
        if resp.status_code != 200:
            print(f"failed (HTTP {resp.status_code})")
            return
        print("ok.")
    except Exception as e:
        print(f"failed: {e}")
        return

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    posts = collect_all_posts()
    posts.sort(key=lambda x: x.get("created_utc", 0), reverse=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(posts, f, indent=2, ensure_ascii=False)

    print_summary(posts)


if __name__ == "__main__":
    main()
