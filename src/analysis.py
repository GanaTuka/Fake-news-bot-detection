from __future__ import annotations

from datetime import datetime, timezone
from math import log10

import networkx as nx
import pandas as pd
import plotly.graph_objects as go


PROPAGANDA_TERMS = [
    "breaking",
    "shocking",
    "secret",
    "hidden",
    "wake up",
    "they are hiding",
    "mainstream media",
    "anonymous source",
    "before deleted",
    "leaked",
    "conspiracy",
]

SENSATIONAL_TERMS = ["shocking", "secret", "leaked", "exposed", "truth", "cover up", "wake up", "they don't want"]
UNCERTAIN_SOURCE_TERMS = ["anonymous", "insider", "rumor", "unconfirmed", "people say", "sources claim"]
CONSPIRACY_TERMS = ["hidden", "agenda", "deep state", "mainstream media", "censored", "before deleted"]


def _to_utc(value: object) -> pd.Timestamp:
    if pd.isna(value):
        return pd.Timestamp(datetime.now(timezone.utc))
    return pd.to_datetime(value, utc=True)


def score_posts(posts: pd.DataFrame, detector) -> pd.DataFrame:
    df = posts.copy()
    if "text" not in df:
        df["text"] = ""
    required_numeric = ["retweet_count", "reply_count", "like_count", "quote_count", "followers_count", "following_count", "tweet_count"]
    for column in required_numeric:
        if column not in df:
            df[column] = 0
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

    df["text"] = df["text"].fillna("").astype(str)
    df["fake_news_risk"] = detector.risk_scores(df["text"])
    df["model_terms"] = df["text"].apply(lambda text: ", ".join(detector.top_model_terms(text)) or "none")
    df["propaganda_terms"] = df["text"].str.lower().apply(
        lambda text: ", ".join(term for term in PROPAGANDA_TERMS if term in text) or "none"
    )
    df["propaganda_score"] = df["propaganda_terms"].apply(lambda terms: 0 if terms == "none" else min(25, 8 * len(terms.split(", "))))
    df["engagement"] = df["retweet_count"] + df["reply_count"] + df["like_count"] + df["quote_count"]
    df["fake_news_risk"] = (df["fake_news_risk"] + df["propaganda_score"]).clip(0, 100).round(1)
    df["review_priority"] = df["fake_news_risk"].apply(_review_priority)
    df["risk_reasons"] = df.apply(_risk_reasons, axis=1)
    return df


def _review_priority(score: float) -> str:
    if score >= 70:
        return "Likely fake / urgent review"
    if score >= 50:
        return "Suspicious / verify"
    if score >= 35:
        return "Watchlist"
    return "Low risk"


def _risk_reasons(row: pd.Series) -> str:
    text = str(row.get("text", "")).lower()
    reasons = []
    if row.get("model_terms") and row.get("model_terms") != "none":
        reasons.append(f"ML terms: {row['model_terms']}")
    matched_sensational = [term for term in SENSATIONAL_TERMS if term in text]
    if matched_sensational:
        reasons.append("sensational language: " + ", ".join(matched_sensational[:3]))
    matched_uncertain = [term for term in UNCERTAIN_SOURCE_TERMS if term in text]
    if matched_uncertain:
        reasons.append("weak/uncertain sourcing: " + ", ".join(matched_uncertain[:3]))
    matched_conspiracy = [term for term in CONSPIRACY_TERMS if term in text]
    if matched_conspiracy:
        reasons.append("conspiracy framing: " + ", ".join(matched_conspiracy[:3]))
    if float(row.get("engagement", 0)) >= 100:
        reasons.append("high amplification/engagement")
    if not reasons:
        reasons.append("low-risk wording; no strong propaganda cue")
    return " | ".join(reasons)


def score_accounts(posts: pd.DataFrame) -> pd.DataFrame:
    grouped = posts.groupby(["author_id", "author_username"], dropna=False)
    rows = []
    now = pd.Timestamp(datetime.now(timezone.utc))
    for (author_id, username), group in grouped:
        first = group.iloc[0]
        account_created = _to_utc(first.get("account_created_at"))
        account_age_days = max((now - account_created).days, 1)
        followers = float(first.get("followers_count", 0) or 0)
        following = float(first.get("following_count", 0) or 0)
        tweet_count = float(first.get("tweet_count", 0) or 0)
        duplicate_ratio = 1 - (group["text"].nunique() / max(len(group), 1))
        follower_following_ratio = followers / max(following, 1)
        posts_per_day = tweet_count / account_age_days

        bot_risk = 0
        bot_risk += min(30, posts_per_day * 1.5)
        bot_risk += 25 if account_age_days < 45 else 0
        bot_risk += 18 if follower_following_ratio < 0.15 and following > 1000 else 0
        bot_risk += min(20, duplicate_ratio * 35)
        bot_risk += 12 if not bool(first.get("verified", False)) and followers < 1000 else 0
        bot_risk += min(12, log10(max(float(group["engagement"].sum()), 1)))

        rows.append(
            {
                "author_id": author_id,
                "author_username": username,
                "posts_seen": len(group),
                "avg_fake_news_risk": round(float(group["fake_news_risk"].mean()), 1),
                "bot_risk": round(min(bot_risk, 100), 1),
                "posts_per_day": round(posts_per_day, 1),
                "account_age_days": account_age_days,
                "followers_count": int(followers),
                "following_count": int(following),
                "duplicate_ratio": round(duplicate_ratio, 2),
                "verified": bool(first.get("verified", False)),
            }
        )

    accounts = pd.DataFrame(rows)
    bot_lookup = accounts.set_index("author_id")["bot_risk"].to_dict()
    posts["bot_amplified"] = posts["author_id"].map(lambda author_id: "high bot risk" if bot_lookup.get(author_id, 0) >= 70 else "normal")
    return accounts


def build_propagation_graph(posts: pd.DataFrame, accounts: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    risk_lookup = accounts.set_index("author_id")["bot_risk"].to_dict() if not accounts.empty else {}
    name_lookup = accounts.set_index("author_id")["author_username"].to_dict() if not accounts.empty else {}
    fake_lookup = accounts.set_index("author_id")["avg_fake_news_risk"].to_dict() if not accounts.empty else {}
    posts_seen_lookup = accounts.set_index("author_id")["posts_seen"].to_dict() if not accounts.empty else {}

    for _, post in posts.iterrows():
        source = str(post["author_id"])
        graph.add_node(
            source,
            label=post.get("author_username", source),
            bot_risk=risk_lookup.get(source, 0),
            fake_news_risk=fake_lookup.get(source, float(post.get("fake_news_risk", 0))),
            posts_seen=posts_seen_lookup.get(source, 1),
        )
        target = post.get("referenced_author_id")
        if pd.notna(target) and target:
            target = str(target)
            graph.add_node(
                target,
                label=name_lookup.get(target, target),
                bot_risk=risk_lookup.get(target, 0),
                fake_news_risk=fake_lookup.get(target, 0),
                posts_seen=posts_seen_lookup.get(target, 0),
            )
            graph.add_edge(source, target, weight=max(float(post.get("engagement", 1)), 1))
    return graph


def summarize_network(graph: nx.DiGraph) -> dict:
    figure = _build_interactive_network_figure(graph)

    undirected = graph.to_undirected()
    components = list(nx.connected_components(undirected)) if graph.number_of_nodes() else []
    return {
        "figure": figure,
        "density": nx.density(graph) if graph.number_of_nodes() > 1 else 0,
        "largest_component": max((len(component) for component in components), default=0),
        "edges": graph.number_of_edges(),
    }


def _build_interactive_network_figure(graph: nx.DiGraph) -> go.Figure:
    if graph.number_of_nodes() == 0:
        return go.Figure()

    pos = nx.spring_layout(graph, seed=7, k=1.3, iterations=120)
    edge_x = []
    edge_y = []
    for source, target in graph.edges():
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line={"width": 1.2, "color": "rgba(148, 163, 184, 0.42)"},
        hoverinfo="none",
        mode="lines",
        name="amplification link",
    )

    node_x = []
    node_y = []
    colors = []
    sizes = []
    labels = []
    hover = []
    text_positions = []
    for node, attrs in graph.nodes(data=True):
        x, y = pos[node]
        fake_risk = float(attrs.get("fake_news_risk", 0) or 0)
        bot_risk = float(attrs.get("bot_risk", 0) or 0)
        combined_risk = max(fake_risk, bot_risk)
        label = str(attrs.get("label", node))
        node_x.append(x)
        node_y.append(y)
        colors.append(combined_risk)
        sizes.append(18 + min(combined_risk, 100) * 0.32 + min(graph.degree(node), 12) * 1.5)
        labels.append(_short_label(label))
        text_positions.append("top center")
        hover.append(
            f"<b>{label}</b><br>"
            f"Fake-news risk: {fake_risk:.1f}/100<br>"
            f"Bot/amplifier risk: {bot_risk:.1f}/100<br>"
            f"Connections: {graph.degree(node)}<br>"
            f"Posts seen: {attrs.get('posts_seen', 0)}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=labels,
        textposition=text_positions,
        hovertext=hover,
        hoverinfo="text",
        marker={
            "showscale": True,
            "colorscale": [[0, "#22c55e"], [0.5, "#facc15"], [1, "#ef4444"]],
            "reversescale": False,
            "color": colors,
            "cmin": 0,
            "cmax": 100,
            "size": sizes,
            "line": {"width": 1.4, "color": "#e2e8f0"},
            "colorbar": {
                "title": "Risk",
                "tickmode": "array",
                "tickvals": [0, 35, 50, 70, 100],
                "ticktext": ["Normal", "Watch", "Suspicious", "High", "Severe"],
            },
        },
        textfont={"size": 10, "color": "#e5eefb"},
        name="accounts/sources",
    )

    figure = go.Figure(data=[edge_trace, node_trace])
    figure.update_layout(
        height=760,
        margin={"l": 10, "r": 10, "t": 35, "b": 10},
        paper_bgcolor="rgba(15, 23, 42, 0)",
        plot_bgcolor="rgba(15, 23, 42, 0.88)",
        showlegend=False,
        title={"text": "Interactive Propagation Network: green normal -> red suspicious", "font": {"color": "#e5eefb"}},
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False, "fixedrange": False},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False, "fixedrange": False},
        hovermode="closest",
        dragmode="pan",
    )
    return figure


def _short_label(label: str) -> str:
    return label if len(label) <= 18 else f"{label[:15]}..."


def compute_campaign_risk(posts: pd.DataFrame, accounts: pd.DataFrame, network_summary: dict) -> dict:
    avg_fake = float(posts["fake_news_risk"].mean()) if not posts.empty else 0
    avg_bot = float(accounts["bot_risk"].mean()) if not accounts.empty else 0
    high_risk_share = float((posts["fake_news_risk"] >= 70).mean() * 100) if not posts.empty else 0
    density_score = min(network_summary.get("density", 0) * 130, 20)
    campaign_risk = min(100, avg_fake * 0.45 + avg_bot * 0.35 + high_risk_share * 0.15 + density_score)

    signals = []
    if high_risk_share >= 30:
        signals.append(f"{high_risk_share:.0f}% of posts are high misinformation risk.")
    if avg_bot >= 55:
        signals.append("Account behavior suggests coordinated automation or mass amplification.")
    if network_summary.get("edges", 0) >= 3:
        signals.append("Propagation links show repost/reply chains instead of isolated posts.")
    if not signals:
        signals.append("No single severe campaign signal dominates this sample.")

    if campaign_risk >= 72:
        label = "High: likely coordinated misleading campaign"
    elif campaign_risk >= 45:
        label = "Medium: suspicious narrative needs review"
    else:
        label = "Low: limited coordinated-risk evidence"

    return {
        "campaign_risk": round(campaign_risk, 1),
        "avg_fake_news_risk": round(avg_fake, 1),
        "avg_bot_risk": round(avg_bot, 1),
        "signals": signals,
        "label": label,
    }
