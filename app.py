from __future__ import annotations

import os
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
from src.x_api import XApiClient, XApiError


ROOT = Path(__file__).parent
DEFAULT_QUERY = '(misinformation OR "fake news" OR propaganda OR hoax) lang:en -is:retweet'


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


def load_posts(query: str, max_results: int, use_demo: bool) -> tuple[pd.DataFrame, str]:
    if use_demo:
        return get_demo_data(), "Demo intelligence feed"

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
        query = st.text_area("X recent-search query", DEFAULT_QUERY, height=105)
        max_results = st.slider("Live posts to collect", min_value=10, max_value=100, value=40, step=10)
        use_demo = st.toggle("Force demo mode", value=not bool(os.getenv("X_BEARER_TOKEN", "").strip()))
        st.caption("For live data, create `.env` with `X_BEARER_TOKEN=...` and restart Streamlit.")

    detector = get_detector()
    raw_posts, source_label = load_posts(query, max_results, use_demo)
    posts = score_posts(raw_posts, detector)
    accounts = score_accounts(posts)
    graph = build_propagation_graph(posts, accounts)
    network_summary = summarize_network(graph)
    campaign = compute_campaign_risk(posts, accounts, network_summary)

    st.info(source_label)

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
        columns = [
            "created_at",
            "author_username",
            "text",
            "fake_news_risk",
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
        st.pyplot(network_summary["figure"], clear_figure=True)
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


if __name__ == "__main__":
    main()
