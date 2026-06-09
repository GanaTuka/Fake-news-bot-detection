# Fake News, Propaganda & Bot Network Detection

An investigation dashboard that collects posts from the real X API, scores misinformation risk, detects bot-like accounts, and visualizes propagation networks.

## What It Shows

- Live X recent-search collection with `X_BEARER_TOKEN`
- Demo mode when no API key is available, so the project still works immediately
- TF-IDF + Logistic Regression fake-news risk model trained from `data/fake_news.csv`
- Propaganda keyword signals such as `hidden`, `leaked`, `mainstream media`, and `before deleted`
- Bot-risk scoring using posting rate, account age, follower/following ratio, duplicates, and engagement
- Network graph of amplification relationships
- Clear tables and risk cards for presentation

## Run

```bash
cd /home/ganaa/Downloads/fake-news-bot-detection
.venv/bin/streamlit run app.py
```

If `.venv` is missing, create it first:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Use Real X API Data

Create a `.env` file:

```bash
X_BEARER_TOKEN=your_real_bearer_token_here
```

Restart Streamlit and turn off `Force demo mode` in the sidebar.

## Suggested Query

```text
(misinformation OR "fake news" OR propaganda OR hoax) lang:en -is:retweet
```

## Project Structure

- `app.py` - Streamlit dashboard
- `src/x_api.py` - real X API recent-search client
- `src/fake_news_model.py` - local fake-news classifier
- `src/analysis.py` - post, account, campaign, and graph scoring
- `src/demo_data.py` - polished demo investigation feed
- `data/fake_news.csv` - training data

## Important Note

The detector is an explainable academic prototype, not a final moderation system. Treat high-risk outputs as leads for human review, not automatic proof.
# Fake-news-bot-detection
