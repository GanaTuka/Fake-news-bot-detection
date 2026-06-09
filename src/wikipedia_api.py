from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
import requests


class WikipediaApiError(RuntimeError):
    pass


@dataclass
class WikipediaApiClient:
    endpoint: str = "https://en.wikipedia.org/w/api.php"

    def search(self, query: str, limit: int = 50) -> pd.DataFrame:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": max(10, min(limit, 50)),
            "prop": "extracts|info",
            "exintro": "1",
            "explaintext": "1",
            "inprop": "url",
        }
        headers = {"User-Agent": "fake-news-bot-detection/1.0 academic-dashboard"}

        try:
            response = requests.get(self.endpoint, params=params, headers=headers, timeout=20)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise WikipediaApiError(str(exc)) from exc

        pages = payload.get("query", {}).get("pages", {})
        rows = []
        for page_id, page in pages.items():
            title = page.get("title", "Untitled")
            extract = page.get("extract", "")
            url = page.get("fullurl", f"https://en.wikipedia.org/?curid={page_id}")
            text = " ".join(part for part in [title, extract] if part).strip()
            rows.append(
                {
                    "tweet_id": f"wiki-{page_id}",
                    "author_id": "wikipedia.org",
                    "author_username": "Wikipedia",
                    "text": text,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "retweet_count": 0,
                    "reply_count": 0,
                    "like_count": 0,
                    "quote_count": 0,
                    "followers_count": 0,
                    "following_count": 0,
                    "tweet_count": 0,
                    "verified": True,
                    "account_created_at": "2001-01-15T00:00:00Z",
                    "referenced_author_id": "encyclopedia-source",
                    "url": url,
                }
            )

        return pd.DataFrame(rows, columns=[
            "tweet_id",
            "author_id",
            "author_username",
            "text",
            "created_at",
            "retweet_count",
            "reply_count",
            "like_count",
            "quote_count",
            "followers_count",
            "following_count",
            "tweet_count",
            "verified",
            "account_created_at",
            "referenced_author_id",
            "url",
        ])
