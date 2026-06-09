from __future__ import annotations

import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.analysis import (
    build_propagation_graph,
    compute_campaign_risk,
    score_accounts,
    score_posts,
    summarize_network,
)
from src.demo_data import load_demo_posts
from src.fake_news_model import FakeNewsDetector
from src.gdelt_api import GdeltApiClient, GdeltApiError
from src.hn_api import HackerNewsApiClient, HackerNewsApiError
from src.reddit_api import RedditApiClient, RedditApiError
from src.wikipedia_api import WikipediaApiClient, WikipediaApiError
from src.x_api import XApiClient, XApiError


ROOT = Path(__file__).parent
DEFAULT_QUERY = '(misinformation OR "fake news" OR propaganda OR hoax) lang:en -is:retweet'
DEFAULT_REDDIT_QUERY = 'misinformation OR "fake news" OR propaganda OR hoax'
DEFAULT_GDELT_QUERY = 'misinformation OR "fake news" OR propaganda OR hoax OR disinformation'
DEFAULT_HN_QUERY = 'fake news'
DEFAULT_WIKIPEDIA_QUERY = 'fake news misinformation propaganda'


st.set_page_config(
    page_title="Propaganda & Bot Network Intelligence",
    page_icon="",
    layout="wide",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 12% 18%, rgba(56, 189, 248, .14), transparent 24%),
                radial-gradient(circle at 88% 8%, rgba(244, 63, 94, .14), transparent 30%),
                linear-gradient(135deg, #07111f 0%, #0d1628 46%, #101827 100%);
            color: #eef6ff;
        }
        [data-testid="stSidebar"] {
            background: rgba(8, 15, 29, .92);
            border-right: 1px solid rgba(148, 163, 184, .2);
        }
        .hero {
            padding: 1.25rem 1.4rem;
            border: 1px solid rgba(148, 163, 184, .22);
            border-radius: 24px;
            background: linear-gradient(135deg, rgba(15, 23, 42, .96), rgba(30, 41, 59, .72));
            box-shadow: 0 24px 80px rgba(0, 0, 0, .28);
        }
        .hero h1 { font-size: 2.6rem; margin-bottom: .15rem; letter-spacing: -.04em; }
        .hero p { color: #b8c6d9; font-size: 1.04rem; margin: 0; }
        .risk-card {
            padding: 1rem;
            border-radius: 20px;
            background: rgba(15, 23, 42, .82);
            border: 1px solid rgba(148, 163, 184, .18);
        }
        .risk-number { font-size: 2.4rem; font-weight: 800; line-height: 1; }
        .muted { color: #94a3b8; font-size: .9rem; }
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, .78);
            border: 1px solid rgba(148, 163, 184, .18);
            border-radius: 18px;
            padding: .9rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_detector() -> FakeNewsDetector:
    detector = FakeNewsDetector(ROOT / "data" / "fake_news.csv")
    detector.train()
    return detector


@st.cache_data(show_spinner=False)
def get_demo_data() -> pd.DataFrame:
    return load_demo_posts()


def load_posts(source: str, query: str, max_results: int, subreddit: str, use_demo: bool, request_delay: float) -> tuple[pd.DataFrame, str]:
    if use_demo:
        return get_demo_data(), "Demo intelligence feed"

    if request_delay > 0:
        time.sleep(request_delay)

    if source == "GDELT Live News":
        try:
            client = GdeltApiClient()
            posts = client.search(query=query, limit=max_results)
            if posts.empty:
                return get_demo_data(), "GDELT returned no articles; showing demo feed"
            return posts, "Live GDELT global news feed, no API key required"
        except GdeltApiError as exc:
            return get_demo_data(), f"Demo mode: GDELT API error: {exc}"

    if source == "Hacker News Live":
        try:
            client = HackerNewsApiClient()
            posts = client.search(query=query, limit=max_results)
            if posts.empty:
                return get_demo_data(), "Hacker News returned no posts; showing demo feed"
            return posts, "Live Hacker News Algolia feed, no API key required"
        except HackerNewsApiError as exc:
            return get_demo_data(), f"Demo mode: Hacker News API error: {exc}"

    if source == "Wikipedia Live":
        try:
            client = WikipediaApiClient()
            posts = client.search(query=query, limit=max_results)
            if posts.empty:
                return get_demo_data(), "Wikipedia returned no pages; showing demo feed"
            return posts, "Live Wikipedia MediaWiki API feed, no API key required"
        except WikipediaApiError as exc:
            return get_demo_data(), f"Demo mode: Wikipedia API error: {exc}"

    if source == "Reddit API":
        try:
            client = RedditApiClient()
            posts = client.search(query=query, subreddit=subreddit, limit=max_results)
            if posts.empty:
                return get_demo_data(), "Reddit API returned no posts; showing demo feed"
            return posts, f"Live Reddit API feed from r/{subreddit or 'all'}"
        except RedditApiError as exc:
            return get_demo_data(), f"Demo mode: Reddit API error: {exc}"

    token = os.getenv("X_BEARER_TOKEN", "").strip()
    if not token:
        return get_demo_data(), "Demo mode: add X_BEARER_TOKEN to .env for live API calls"

    try:
        client = XApiClient(token)
        posts = client.search_recent(query=query, max_results=max_results)
        if posts.empty:
            return get_demo_data(), "Live API returned no posts; showing demo feed"
        return posts, "Live X API feed"
    except XApiError as exc:
        return get_demo_data(), f"Demo mode: X API error: {exc}"


def risk_color(score: float) -> str:
    if score >= 72:
        return "#fb7185"
    if score >= 45:
        return "#facc15"
    return "#34d399"


def render_risk_card(title: str, score: float, caption: str) -> None:
    color = risk_color(score)
    st.markdown(
        f"""
        <div class="risk-card">
          <div class="muted">{title}</div>
          <div class="risk-number" style="color:{color}">{score:.0f}/100</div>
          <div class="muted">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    load_dotenv(ROOT / ".env")
    inject_css()

    st.markdown(
        """
        <div class="hero">
          <h1>Fake News, Propaganda & Bot Network Detection</h1>
          <p>Live X API collection, misinformation scoring, bot-risk profiling, and propagation graph analysis in one investigation dashboard.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Investigation Controls")
        source = st.selectbox("Live data source", ["Hacker News Live", "Wikipedia Live", "GDELT Live News", "Reddit API", "X API"], index=0)
        if source == "Hacker News Live":
            query = st.text_area("Hacker News search query", DEFAULT_HN_QUERY, height=90)
            subreddit = ""
            max_results = st.slider("Live HN posts to collect", min_value=10, max_value=100, value=50, step=10)
            use_demo = st.toggle("Force demo mode", value=False)
            request_delay = st.slider("API request delay seconds", min_value=0.0, max_value=10.0, value=0.0, step=0.5)
            st.caption("Most reliable no-key live source: current Hacker News stories/comments via Algolia API.")
        elif source == "Wikipedia Live":
            query = st.text_area("Wikipedia search query", DEFAULT_WIKIPEDIA_QUERY, height=90)
            subreddit = ""
            max_results = st.slider("Wikipedia pages to collect", min_value=10, max_value=50, value=25, step=5)
            use_demo = st.toggle("Force demo mode", value=False)
            request_delay = st.slider("API request delay seconds", min_value=0.0, max_value=10.0, value=0.5, step=0.5)
            st.caption("No-key live source: Wikipedia pages through the MediaWiki API.")
        elif source == "GDELT Live News":
            query = st.text_area("GDELT news query", DEFAULT_GDELT_QUERY, height=95)
            subreddit = ""
            max_results = st.slider("Live articles to collect", min_value=10, max_value=250, value=75, step=5)
            use_demo = st.toggle("Force demo mode", value=False)
            request_delay = st.slider("API request delay seconds", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
            st.caption("Recommended for presentation: real live global news, free, no key, no approval.")
            st.caption("GDELT asks users to limit requests to one every 5 seconds. Keep this at 5 seconds or higher for safe use.")
        elif source == "Reddit API":
            query = st.text_area("Reddit search query", DEFAULT_REDDIT_QUERY, height=95)
            subreddit = st.text_input("Subreddit", value="all", help="Use `all` for site-wide search or a subreddit name like news.")
            max_results = st.slider("Reddit posts to collect", min_value=10, max_value=100, value=50, step=10)
            use_demo = st.toggle("Force demo mode", value=False)
            request_delay = st.slider("API request delay seconds", min_value=0.0, max_value=10.0, value=1.0, step=0.5)
            st.caption("Reddit mode supports free Reddit app credentials in `.env`; without them it tries public JSON and falls back to demo if blocked.")
        else:
            query = st.text_area("X recent-search query", DEFAULT_QUERY, height=105)
            subreddit = ""
            max_results = st.slider("X posts to collect", min_value=10, max_value=100, value=40, step=10)
            use_demo = st.toggle("Force demo mode", value=not bool(os.getenv("X_BEARER_TOKEN", "").strip()))
            request_delay = st.slider("API request delay seconds", min_value=0.0, max_value=10.0, value=1.0, step=0.5)
            st.caption("For X live data, create `.env` with `X_BEARER_TOKEN=...` and restart Streamlit.")

        fetch_col, clear_col = st.columns(2)
        start_fetch = fetch_col.button("Start Fetch", type="primary", use_container_width=True)
        clear_fetch = clear_col.button("Stop/Clear", use_container_width=True)

    if "raw_posts" not in st.session_state:
        st.session_state.raw_posts = get_demo_data()
        st.session_state.source_label = "Demo intelligence feed. Choose a source and press Start Fetch for live data."

    if clear_fetch:
        st.session_state.raw_posts = get_demo_data()
        st.session_state.source_label = "Fetch stopped/cleared. Showing demo intelligence feed."

    if start_fetch:
        with st.spinner(f"Fetching {source} data after {request_delay:.1f}s delay..."):
            raw_posts, source_label = load_posts(source, query, max_results, subreddit, use_demo, request_delay)
        st.session_state.raw_posts = raw_posts
        st.session_state.source_label = source_label

    detector = get_detector()
    raw_posts = st.session_state.raw_posts
    source_label = st.session_state.source_label
    posts = score_posts(raw_posts, detector)
    accounts = score_accounts(posts)
    graph = build_propagation_graph(posts, accounts)
    network_summary = summarize_network(graph)
    campaign = compute_campaign_risk(posts, accounts, network_summary)

    st.info(source_label)
    st.caption(
        f"ML model trained on {detector.metrics.get('training_rows', 0):,} benchmark/local statements "
        f"| training accuracy {detector.metrics.get('accuracy', 0):.3f} "
        f"| F1 {detector.metrics.get('f1', 0):.3f}"
    )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Posts Analyzed", f"{len(posts):,}")
    metric_cols[1].metric("Accounts", f"{accounts['author_id'].nunique():,}")
    metric_cols[2].metric("High-Risk Posts", f"{int((posts['fake_news_risk'] >= 70).sum()):,}")
    metric_cols[3].metric("Likely Bots", f"{int((accounts['bot_risk'] >= 70).sum()):,}")

    st.subheader("Campaign Risk Snapshot")
    risk_cols = st.columns(3)
    with risk_cols[0]:
        render_risk_card("Campaign Risk", campaign["campaign_risk"], campaign["label"])
    with risk_cols[1]:
        render_risk_card("Average Fake-News Risk", campaign["avg_fake_news_risk"], "Text credibility and propaganda cues")
    with risk_cols[2]:
        render_risk_card("Average Bot Risk", campaign["avg_bot_risk"], "Automation and amplification behavior")

    tab_overview, tab_posts, tab_accounts, tab_network, tab_method = st.tabs(
        ["Overview", "Posts", "Accounts", "Network", "Method"]
    )

    with tab_overview:
        left, right = st.columns([1.15, .85])
        with left:
            st.subheader("Risk Distribution")
            chart_data = posts[["author_username", "fake_news_risk", "engagement", "bot_amplified"]].copy()
            st.scatter_chart(
                chart_data,
                x="engagement",
                y="fake_news_risk",
                color="bot_amplified",
                size="fake_news_risk",
            )
        with right:
            st.subheader("Top Signals")
            for signal in campaign["signals"]:
                st.write(f"- {signal}")

    with tab_posts:
        st.subheader("Highest Risk Posts")
        st.warning("High risk does not mean automatically false. It means the text matches fake-news and propaganda patterns strongly enough for human review.")
        columns = [
            "created_at",
            "author_username",
            "text",
            "fake_news_risk",
            "review_priority",
            "risk_reasons",
            "model_terms",
            "propaganda_terms",
            "engagement",
            "url",
        ]
        st.dataframe(
            posts.sort_values("fake_news_risk", ascending=False)[columns],
            use_container_width=True,
            hide_index=True,
        )

    with tab_accounts:
        st.subheader("Bot & Amplifier Ranking")
        st.dataframe(
            accounts.sort_values("bot_risk", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

    with tab_network:
        st.subheader("Propagation Graph")
        st.caption("Zoom with mouse wheel or toolbar, pan by dragging, and hover nodes for risk details. Green is normal, yellow is watchlist, red is suspicious/high risk.")
        st.plotly_chart(network_summary["figure"], use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
        st.write(
            f"Network density: `{network_summary['density']:.3f}` | "
            f"Largest component: `{network_summary['largest_component']}` nodes | "
            f"Edges: `{network_summary['edges']}`"
        )

    with tab_method:
        st.subheader("How The Detection Works")
        st.write(
            "The system combines four interpretable layers: TF-IDF logistic fake-news scoring, "
            "propaganda phrase detection, account automation heuristics, and graph centrality analysis. "
            "It is presentation-safe because every risk number is explainable and visible in the tables."
        )
        st.code("streamlit run app.py", language="bash")
        st.write("Live mode requires an X Developer bearer token in `.env` as `X_BEARER_TOKEN=...`.")
        st.write("Reddit mode supports official free Reddit app credentials: `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and `REDDIT_USER_AGENT`.")
        st.write("GDELT mode is the easiest real live dataset source because it is public and requires no API key.")
        st.write("Hacker News mode is another no-key live source and is the default because it is usually not approval-gated.")


if __name__ == "__main__":
    main()
