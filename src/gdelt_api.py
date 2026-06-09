from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests


class GdeltApiError(RuntimeError):
    pass


@dataclass
class GdeltApiClient:
    endpoint: str = "https://api.gdeltproject.org/api/v2/doc/doc"

    def search(self, query: str, limit: int = 50) -> pd.DataFrame:
        params = {
            "query": query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": max(10, min(limit, 250)),
            "sort": "HybridRel",
            "sourcelang": "english",
        }

        try:
            response = requests.get(self.endpoint, params=params, timeout=25)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise GdeltApiError(str(exc)) from exc

        rows = []
        for index, article in enumerate(payload.get("articles", []), start=1):
            url = article.get("url") or ""
            domain = article.get("domain") or urlparse(url).netloc or "unknown-source"
            title = article.get("title") or ""
            snippet = article.get("seendate") or ""
            text = " ".join(part for part in [title, article.get("sourcecountry", ""), article.get("language", "")] if part)
            seen_date = article.get("seendate")
            created_at = _parse_gdelt_date(seen_date)
            social_image = 1 if article.get("socialimage") else 0

            # GDELT article lists do not expose social metrics; these proxy values keep the
            # shared dashboard schema meaningful for article propagation/amplification analysis.
            source_repetition = max(1, int(article.get("domainrank") or 0))
            rows.append(
                {
                    "tweet_id": f"gdelt-{index}-{abs(hash(url)) % 1000000}",
                    "author_id": domain,
                    "author_username": domain,
                    "text": text,
                    "created_at": created_at,
                    "retweet_count": max(0, 100 - min(source_repetition, 100)),
                    "reply_count": social_image,
                    "like_count": 0,
                    "quote_count": 0,
                    "followers_count": 0,
                    "following_count": 0,
                    "tweet_count": 0,
                    "verified": False,
                    "account_created_at": None,
                    "referenced_author_id": article.get("sourcecountry") or "global-news",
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


def _parse_gdelt_date(value: str | None) -> str:
    if not value:
        return datetime.now(timezone.utc).isoformat()
    try:
        return datetime.strptime(value[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).isoformat()
    except ValueError:
        return datetime.now(timezone.utc).isoformat()
