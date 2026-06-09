from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os

import pandas as pd
import requests
from requests.auth import HTTPBasicAuth


class RedditApiError(RuntimeError):
    pass


@dataclass
class RedditApiClient:
    user_agent: str = "fake-news-bot-detection-dashboard/1.0 by student"

    def __post_init__(self) -> None:
        self.client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
        self.client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
        self.user_agent = os.getenv("REDDIT_USER_AGENT", self.user_agent).strip() or self.user_agent

    def _oauth_token(self) -> str | None:
        if not self.client_id or not self.client_secret:
            return None

        response = requests.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=HTTPBasicAuth(self.client_id, self.client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": self.user_agent},
            timeout=20,
        )
        response.raise_for_status()
        return response.json().get("access_token")

    def search(self, query: str, subreddit: str = "all", limit: int = 50) -> pd.DataFrame:
        clean_subreddit = (subreddit or "all").strip().strip("/")
        if clean_subreddit.startswith("r/"):
            clean_subreddit = clean_subreddit[2:]

        token = self._oauth_token()
        if token:
            url = f"https://oauth.reddit.com/r/{clean_subreddit}/search"
            headers = {"User-Agent": self.user_agent, "Authorization": f"Bearer {token}"}
        else:
            url = f"https://www.reddit.com/r/{clean_subreddit}/search.json"
            headers = {"User-Agent": self.user_agent}

        params = {
            "q": query,
            "restrict_sr": "false" if clean_subreddit == "all" else "true",
            "sort": "new",
            "limit": max(10, min(limit, 100)),
        }

        try:
            response = requests.get(url, params=params, headers=headers, timeout=20)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            raise RedditApiError(str(exc)) from exc

        children = payload.get("data", {}).get("children", [])
        rows = []
        for child in children:
            post = child.get("data", {})
            created = datetime.fromtimestamp(post.get("created_utc", 0), tz=timezone.utc)
            author = post.get("author") or "unknown"
            subreddit_name = post.get("subreddit") or clean_subreddit
            text = " ".join(
                part for part in [post.get("title", ""), post.get("selftext", "")] if part
            ).strip()
            permalink = post.get("permalink") or ""
            score = int(post.get("score", 0) or 0)
            comments = int(post.get("num_comments", 0) or 0)
            upvote_ratio = float(post.get("upvote_ratio", 0) or 0)
            rows.append(
                {
                    "tweet_id": post.get("id", "unknown"),
                    "author_id": author,
                    "author_username": f"u/{author}",
                    "text": text,
                    "created_at": created.isoformat(),
                    "retweet_count": max(score, 0),
                    "reply_count": comments,
                    "like_count": max(int(score * max(upvote_ratio, 0)), 0),
                    "quote_count": 0,
                    "followers_count": 0,
                    "following_count": 0,
                    "tweet_count": 0,
                    "verified": False,
                    "account_created_at": None,
                    "referenced_author_id": f"r/{subreddit_name}",
                    "url": f"https://www.reddit.com{permalink}",
                }
            )

        return pd.DataFrame(rows)
