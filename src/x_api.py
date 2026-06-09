from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import tweepy


class XApiError(RuntimeError):
    pass


@dataclass
class XApiClient:
    bearer_token: str

    def __post_init__(self) -> None:
        self.client = tweepy.Client(bearer_token=self.bearer_token, wait_on_rate_limit=True)

    def search_recent(self, query: str, max_results: int = 50) -> pd.DataFrame:
        try:
            response = self.client.search_recent_tweets(
                query=query,
                max_results=max(10, min(max_results, 100)),
                tweet_fields=["created_at", "public_metrics", "author_id", "referenced_tweets"],
                user_fields=["created_at", "public_metrics", "verified", "username"],
                expansions=["author_id", "referenced_tweets.id.author_id"],
            )
        except Exception as exc:  # Tweepy wraps several HTTP exceptions differently by version.
            raise XApiError(str(exc)) from exc

        users = {str(user.id): user for user in response.includes.get("users", [])} if response.includes else {}
        referenced_tweets = {
            str(tweet.id): tweet for tweet in response.includes.get("tweets", [])
        } if response.includes else {}
        rows = []
        for tweet in response.data or []:
            metrics = tweet.public_metrics or {}
            author = users.get(str(tweet.author_id))
            user_metrics = getattr(author, "public_metrics", {}) or {}
            referenced_author_id = None
            for ref in getattr(tweet, "referenced_tweets", []) or []:
                referenced_tweet = referenced_tweets.get(str(getattr(ref, "id", "")))
                referenced_author_id = getattr(referenced_tweet, "author_id", None)

            username = getattr(author, "username", f"user_{tweet.author_id}")
            rows.append(
                {
                    "tweet_id": str(tweet.id),
                    "author_id": str(tweet.author_id),
                    "author_username": username,
                    "text": tweet.text,
                    "created_at": tweet.created_at,
                    "retweet_count": metrics.get("retweet_count", 0),
                    "reply_count": metrics.get("reply_count", 0),
                    "like_count": metrics.get("like_count", 0),
                    "quote_count": metrics.get("quote_count", 0),
                    "followers_count": user_metrics.get("followers_count", 0),
                    "following_count": user_metrics.get("following_count", 0),
                    "tweet_count": user_metrics.get("tweet_count", 0),
                    "verified": bool(getattr(author, "verified", False)),
                    "account_created_at": getattr(author, "created_at", None),
                    "referenced_author_id": str(referenced_author_id) if referenced_author_id else None,
                    "url": f"https://x.com/{username}/status/{tweet.id}",
                }
            )
        return pd.DataFrame(rows)
