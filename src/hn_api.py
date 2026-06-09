from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests


class HackerNewsApiError(RuntimeError):
    pass


@dataclass
class HackerNewsApiClient:
    endpoint: str = "https://hn.algolia.com/api/v1/search_by_date"

    def search(self, query: str, limit: int = 50) -> pd.DataFrame:
        params = {"query": query, "hitsPerPage": max(10, min(limit, 100))}
        try:
            response = requests.get(self.endpoint, params=params, timeout=20)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise HackerNewsApiError(str(exc)) from exc

        rows = []
        for hit in payload.get("hits", []):
            object_id = str(hit.get("objectID", "unknown"))
            author = hit.get("author") or "unknown"
            title = hit.get("title") or hit.get("story_title") or ""
            comment = hit.get("comment_text") or ""
            text = _strip_html(" ".join(part for part in [title, comment] if part))
            url = hit.get("url") or hit.get("story_url") or f"https://news.ycombinator.com/item?id={object_id}"
            domain = urlparse(url).netloc or "news.ycombinator.com"
            points = int(hit.get("points") or 0)
            comments = int(hit.get("num_comments") or 0)
            created_at = hit.get("created_at") or datetime.now(timezone.utc).isoformat()

            rows.append(
                {
                    "tweet_id": f"hn-{object_id}",
                    "author_id": author,
                    "author_username": f"hn/{author}",
                    "text": text,
                    "created_at": created_at,
                    "retweet_count": max(points, 0),
                    "reply_count": max(comments, 0),
                    "like_count": 0,
                    "quote_count": 0,
                    "followers_count": 0,
                    "following_count": 0,
                    "tweet_count": 0,
                    "verified": False,
                    "account_created_at": None,
                    "referenced_author_id": domain,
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


def _strip_html(value: str) -> str:
    return (
        value.replace("<p>", " ")
        .replace("</p>", " ")
        .replace("<i>", " ")
        .replace("</i>", " ")
        .replace("&quot;", '"')
        .replace("&#x27;", "'")
        .replace("&amp;", "&")
    )
