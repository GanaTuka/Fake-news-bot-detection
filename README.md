# Fake News, Propaganda & Bot Network Detection

An investigation dashboard that collects live articles/posts from Hacker News, Wikipedia, GDELT, Reddit, or X APIs, scores misinformation risk, detects bot-like amplification, and visualizes propagation networks.

## What It Shows

- Live Hacker News Algolia search with no API key or approval
- Live Wikipedia MediaWiki search with no API key or approval
- Live GDELT global news search with no API key or approval
- Live Reddit search using free Reddit app credentials, with public JSON fallback
- Optional live X recent-search collection with `X_BEARER_TOKEN`
- Demo mode when no API key is available, so the project still works immediately
- Calibrated Linear SVM + TF-IDF fake-news model trained from the LIAR benchmark dataset plus local examples
- Propaganda keyword signals such as `hidden`, `leaked`, `mainstream media`, and `before deleted`
- Bot-risk scoring using posting rate, account age, follower/following ratio, duplicates, and engagement
- Network graph of amplification relationships
- Clear tables and risk cards for presentation

## Run

```bash
cd /home/ganaa/Downloads/fake-news-bot-detection
.venv/bin/streamlit run app.py
```

## Best Live Dataset Option: Hacker News

Hacker News is the default source because it is real, live, free, and does not require registration. It searches current public stories and comments through Algolia's public API.

Use this query in the sidebar:

```text
fake news
```

For a presentation, say: "The live dataset is collected from Hacker News Algolia Search in real time. GDELT, Reddit, and X integrations are also supported."

The dashboard includes an `API request delay seconds` control. GDELT asks users to limit requests to one every 5 seconds, so the GDELT source defaults to a 5-second delay before each request.

The app does not fetch automatically when you change source/query settings. Change the controls first, then press `Start Fetch`. Use `Stop/Clear` to return to the demo feed.

## Alternative Live Dataset Option: GDELT

GDELT is the default source because it is real, live, free, and does not require registration. It searches current global news coverage and returns live article data.

Use this query in the sidebar:

```text
misinformation OR "fake news" OR propaganda OR hoax OR disinformation
```

For a presentation, say: "The live dataset is collected from GDELT's public global news API in real time. Reddit and X integrations are also supported but require platform credentials."

If `.venv` is missing, create it first:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Use Real Reddit API Data

Reddit is the default source in the dashboard. Public JSON sometimes works without credentials, but Reddit may return `403 Blocked`. The reliable free method is to create a Reddit app and use official OAuth credentials.

Create a free Reddit app:

1. Open `https://www.reddit.com/prefs/apps`
2. Click `create another app`
3. Choose `script`
4. Name it `fake-news-bot-detection`
5. Put `http://localhost:8501` as the redirect URI
6. Copy the short client ID under the app name
7. Copy the secret

Put them in `.env`:

```bash
REDDIT_CLIENT_ID=your_client_id
REDDIT_CLIENT_SECRET=your_client_secret
REDDIT_USER_AGENT=fake-news-bot-detection/1.0 by your_reddit_username
```

Try queries like:

```text
misinformation OR "fake news" OR propaganda OR hoax
```

Suggested subreddits:

```text
all
news
worldnews
technology
politics
```

## Optional: Use Real X API Data

Create a `.env` file:

```bash
X_BEARER_TOKEN=your_real_bearer_token_here
```

Restart Streamlit, choose `X API`, and turn off `Force demo mode` in the sidebar.

## Suggested Query

```text
(misinformation OR "fake news" OR propaganda OR hoax) lang:en -is:retweet
```

## Project Structure

- `app.py` - Streamlit dashboard
- `src/hn_api.py` - live no-key Hacker News client
- `src/wikipedia_api.py` - live no-key Wikipedia client
- `src/gdelt_api.py` - live no-key GDELT global news client
- `src/reddit_api.py` - live Reddit search client
- `src/x_api.py` - optional real X API recent-search client
- `src/fake_news_model.py` - local fake-news classifier
- `src/analysis.py` - post, account, campaign, and graph scoring
- `src/demo_data.py` - polished demo investigation feed
- `data/fake_news.csv` - training data
- `data/liar/*.tsv` - benchmark fake-news training/validation/test data

## Important Note

The detector is an explainable academic prototype, not a final moderation system. Treat high-risk outputs as leads for human review, not automatic proof.
