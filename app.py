import streamlit as st
import praw
import ollama
from typing import List, Dict
from operator import itemgetter
import math
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter
import re
import pandas as pd

## ── Credentials ──────────────────────────────────────────────────────────────
APP_ID     = "GBFYIgcOttkM61vPhlztqw"
APP_SECRET = "bODxWCRaXKxX71yey5JrOzlIBZrxeg"
USER_AGENT = "testingLangchain"

st.set_page_config(page_title="Reddit Topic Analyzer", layout="wide", page_icon="📊")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap');
html, body, [class*="css"]  { font-family: 'Syne', sans-serif; }
.stApp                       { background: #0d0d14; color: #e8e6f0; }
h1,h2,h3                     { font-family:'Syne',sans-serif!important; font-weight:800; }
.metric-card {
    background: linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);
    border:1px solid #2d2d4e; border-radius:12px;
    padding:22px; text-align:center;
    box-shadow:0 4px 20px rgba(100,80,255,.15);
    margin-bottom: 12px;
}
.metric-card .value { font-size:2rem; font-weight:800; color:#a78bfa; }
.metric-card .label { font-size:.75rem; color:#888; text-transform:uppercase; letter-spacing:2px; }
.section-header {
    font-size:1rem; font-weight:700; color:#a78bfa;
    text-transform:uppercase; letter-spacing:3px;
    margin:2.5rem 0 1rem; padding-bottom:.5rem;
    border-bottom:1px solid #2d2d4e;
}
</style>
""", unsafe_allow_html=True)

## ── Shared Plotly theme ───────────────────────────────────────────────────────
BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e8e6f0", family="Syne", size=12),
    title_font=dict(size=15, color="#c4b5fd"),
    legend=dict(font=dict(color="#e8e6f0"), bgcolor="rgba(0,0,0,0)"),
)
GRID    = dict(showgrid=True, gridcolor="#1e1e3a", zeroline=False)
NO_GRID = dict(showgrid=False, zeroline=False)

COLORS = [
    "#7c3aed","#a78bfa","#c4b5fd","#6d28d9","#4c1d95",
    "#8b5cf6","#ddd6fe","#5b21b6","#ede9fe","#2e1065",
]

## ── Data helpers ─────────────────────────────────────────────────────────────

def get_available_models() -> List[str]:
    try:
        return [m.model for m in ollama.list().models]
    except Exception as e:
        st.error(f"Ollama error: {e}")
        return []


def search_reddit_posts(reddit, topic: str, n: int) -> List[Dict]:
    rows = []
    try:
        for post in reddit.subreddit("all").search(topic, limit=n):
            rows.append({
                "title":        post.title,
                "score":        post.score,
                "url":          post.url,
                "subreddit":    post.subreddit.display_name,
                "num_comments": post.num_comments,
                "upvote_ratio": post.upvote_ratio,
                "created_utc":  post.created_utc,
            })
        return sorted(rows, key=itemgetter("score"), reverse=True)
    except Exception as e:
        st.error(f"Reddit error: {e}")
        return []


def calc_weight(score: int) -> float:
    return math.log10(score + 1) + 1


def extract_keywords(posts: List[Dict]) -> List[tuple]:
    stop = {
        "the","a","an","and","or","but","in","on","at","to","for","of","with",
        "by","from","is","it","this","that","are","was","were","be","been",
        "being","have","has","had","do","does","did","will","would","could",
        "should","may","might","not","no","so","i","my","we","our","you",
        "your","he","she","they","their","its","what","how","why","when",
        "where","who","which","about","up","out","into","than","then","more",
        "just","like","get","got","one","new","now","can","all","use","if",
        "also","here","there","some","any","after","other","need","want",
    }
    words = []
    for p in posts:
        words += [w for w in re.findall(r'\b[a-zA-Z]{3,}\b', p["title"].lower()) if w not in stop]
    return Counter(words).most_common(20)


def generate_analysis_prompt(topic: str, posts: List[Dict]) -> str:
    tw = sum(calc_weight(p["score"]) for p in posts)
    descs = []
    for p in posts:
        pct = calc_weight(p["score"]) / tw * 100
        descs.append(
            f"Title: {p['title']}\nSubreddit: r/{p['subreddit']}\n"
            f"Score: {p['score']} ({pct:.1f}% weight)  Comments: {p['num_comments']}\n"
        )
    return (
        f"Analyze Reddit posts about '{topic}'. Posts sorted highest to lowest score.\n\n"
        + "\n".join(descs)
        + "\nProvide:\n1. Weighted summary of main insights\n"
          "2. Notable outliers / unique angles\n"
          "3. Overall community sentiment\n"
          "4. Key recurring themes"
    )


## ── Dynamic height helper ────────────────────────────────────────────────────

def _h(n: int, per_row: int = 38, base: int = 160) -> int:
    """Scale chart height so bars/rows never squish together."""
    return max(420, base + n * per_row)


## ── Chart builders ───────────────────────────────────────────────────────────

def chart_score_line(posts: List[Dict]) -> go.Figure:
    """Line chart: score by rank — the trend drop-off."""
    ranks  = list(range(1, len(posts) + 1))
    scores = [p["score"] for p in posts]
    hover  = [f"#{i}  {p['title'][:45]}" for i, p in enumerate(posts, 1)]

    fig = go.Figure()
    # Filled area beneath
    fig.add_trace(go.Scatter(
        x=ranks, y=scores, fill="tozeroy",
        fillcolor="rgba(124,58,237,0.12)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    # Trend line
    fig.add_trace(go.Scatter(
        x=ranks, y=scores,
        mode="lines+markers",
        line=dict(color="#a78bfa", width=3, shape="spline"),
        marker=dict(color="#c4b5fd", size=10, line=dict(color="#7c3aed", width=2)),
        text=hover,
        hovertemplate="<b>%{text}</b><br>Score: %{y:,}<extra></extra>",
        name="Score",
    ))
    fig.update_layout(
        **BASE,
        title="📈 Score Drop-off by Rank  (higher rank = lower score)",
        height=400,
        margin=dict(l=30, r=30, t=55, b=50),
        xaxis=dict(**GRID, title="Post Rank", dtick=1, tickmode="linear"),
        yaxis=dict(**GRID, title="Score"),
        showlegend=False,
    )
    return fig


def chart_cumulative_line(posts: List[Dict]) -> go.Figure:
    """Line chart: cumulative % of total score — shows top-post dominance."""
    scores = [p["score"] for p in posts]
    total  = sum(scores)
    cumul  = []
    run    = 0
    for s in scores:
        run += s
        cumul.append(round(run / total * 100, 1) if total else 0)

    ranks = list(range(1, len(posts) + 1))
    hover = [f"Top {i} posts hold {c:.1f}% of total score" for i, c in zip(ranks, cumul)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ranks, y=cumul, fill="tozeroy",
        fillcolor="rgba(52,211,153,0.10)",
        line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=ranks, y=cumul,
        mode="lines+markers",
        line=dict(color="#34d399", width=3, shape="spline"),
        marker=dict(color="#6ee7b7", size=9, line=dict(color="#059669", width=2)),
        text=hover,
        hovertemplate="%{text}<extra></extra>",
        name="Cumulative %",
    ))
    fig.add_hline(
        y=80, line=dict(color="#f59e0b", dash="dot", width=1.5),
        annotation_text="  80% mark", annotation_font_color="#f59e0b",
        annotation_position="right",
    )
    fig.update_layout(
        **BASE,
        title="📉 Cumulative Score Share  (how many posts dominate the total?)",
        height=400,
        margin=dict(l=30, r=60, t=55, b=50),
        xaxis=dict(**GRID, title="Post Rank", dtick=1, tickmode="linear"),
        yaxis=dict(**GRID, title="Cumulative Score %", range=[0, 105]),
        showlegend=False,
    )
    return fig


def chart_score_bar(posts: List[Dict]) -> go.Figure:
    n      = len(posts)
    labels = [f"#{i}  {p['title'][:55]}…" if len(p["title"]) > 55
              else f"#{i}  {p['title']}" for i, p in enumerate(posts, 1)]
    scores = [p["score"] for p in posts]
    mx     = max(scores) or 1
    colors = [f"rgba({int(80+175*(s/mx))},60,237,0.85)" for s in scores]

    fig = go.Figure(go.Bar(
        x=scores, y=labels, orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(167,139,250,.4)", width=1)),
        text=[f"{s:,}" for s in scores],
        textposition="outside",
        textfont=dict(color="#c4b5fd", size=11),
        hovertemplate="<b>%{y}</b><br>Score: %{x:,}<extra></extra>",
    ))
    fig.update_layout(
        **BASE,
        title="📊 Post Scores — Ranked Highest to Lowest",
        height=_h(n, per_row=45, base=140),
        margin=dict(l=10, r=90, t=55, b=30),
        xaxis=dict(**GRID, title="Score", range=[0, mx * 1.20]),
        yaxis=dict(**NO_GRID, autorange="reversed", tickfont=dict(size=11)),
    )
    return fig


def chart_subreddit_pie(posts: List[Dict]) -> go.Figure:
    counts = Counter(p["subreddit"] for p in posts)
    fig = go.Figure(go.Pie(
        labels=[f"r/{k}" for k in counts.keys()],
        values=list(counts.values()),
        hole=0.48,
        marker=dict(colors=COLORS, line=dict(color="#0d0d14", width=2)),
        textfont=dict(color="#e8e6f0", size=12),
        insidetextorientation="radial",
        hovertemplate="<b>%{label}</b><br>%{value} posts (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        **BASE, title="🍩 Subreddit Split",
        height=440, margin=dict(l=20, r=20, t=55, b=20),
    )
    return fig


def chart_engagement_scatter(posts: List[Dict]) -> go.Figure:
    scores   = [p["score"] for p in posts]
    comments = [p["num_comments"] for p in posts]
    ratios   = [p["upvote_ratio"] for p in posts]
    subs     = [f"r/{p['subreddit']}" for p in posts]
    titles   = [p["title"][:50] + "…" if len(p["title"]) > 50 else p["title"] for p in posts]

    fig = go.Figure(go.Scatter(
        x=scores, y=comments,
        mode="markers",          # labels OFF — hover only to prevent overlap
        marker=dict(
            size=[max(16, r * 45) for r in ratios],
            color=ratios,
            colorscale="Purples",
            showscale=True,
            colorbar=dict(
                title=dict(text="Upvote Ratio", font=dict(color="#e8e6f0")),
                tickfont=dict(color="#e8e6f0"), len=0.75,
            ),
            line=dict(color="rgba(167,139,250,.7)", width=1.5),
            opacity=0.85,
        ),
        text=titles,
        customdata=subs,
        hovertemplate=(
            "<b>%{text}</b><br>"
            "%{customdata}<br>"
            "Score: %{x:,}  ·  Comments: %{y:,}<br>"
            "Upvote ratio: %{marker.color:.0%}<extra></extra>"
        ),
    ))
    fig.update_layout(
        **BASE,
        title="🔵 Score vs. Comments  (bubble size = upvote ratio — hover for details)",
        height=520,
        margin=dict(l=30, r=30, t=60, b=60),
        xaxis=dict(**GRID, title="Score"),
        yaxis=dict(**GRID, title="Number of Comments"),
    )
    return fig


def chart_upvote_gauge(posts: List[Dict]) -> go.Figure:
    avg = sum(p["upvote_ratio"] for p in posts) / len(posts) * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(avg, 1),
        delta=dict(reference=75, suffix="%", font=dict(color="#e8e6f0")),
        number=dict(suffix="%", font=dict(color="#a78bfa", size=48)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#e8e6f0", dtick=25),
            bar=dict(color="#7c3aed", thickness=0.25),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[
                dict(range=[0, 50],   color="#1a1a2e"),
                dict(range=[50, 75],  color="#2d1b69"),
                dict(range=[75, 100], color="#3b0764"),
            ],
            threshold=dict(line=dict(color="#a78bfa", width=4), thickness=0.75, value=90),
        ),
        title=dict(text="Average Upvote Ratio", font=dict(color="#e8e6f0", size=14)),
    ))
    fig.update_layout(**BASE, height=380, margin=dict(l=40, r=40, t=60, b=30))
    return fig


def chart_keyword_treemap(posts: List[Dict]):
    kw = extract_keywords(posts)
    if not kw:
        return None
    words, counts = zip(*kw)
    fig = go.Figure(go.Treemap(
        labels=list(words), values=list(counts),
        parents=[""] * len(words),
        marker=dict(
            colors=list(counts), colorscale="Purples",
            showscale=False, line=dict(color="#0d0d14", width=2),
        ),
        textfont=dict(size=13, color="#e8e6f0"),
        hovertemplate="<b>%{label}</b><br>Mentions: %{value}<extra></extra>",
    ))
    fig.update_layout(
        **BASE, title="🗺️ Keyword Frequency Treemap",
        height=440, margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


def chart_keyword_bar(posts: List[Dict]):
    kw = extract_keywords(posts)
    if not kw:
        return None
    words  = [k for k, _ in kw][:15]
    counts = [v for _, v in kw][:15]

    fig = go.Figure(go.Bar(
        x=counts, y=words, orientation="h",
        marker=dict(
            color=counts, colorscale="Purples",
            line=dict(color="rgba(167,139,250,.4)", width=1),
        ),
        text=counts, textposition="outside",
        textfont=dict(color="#c4b5fd"),
        hovertemplate="<b>%{y}</b>  ×%{x}<extra></extra>",
    ))
    fig.update_layout(
        **BASE,
        title="🔤 Top Keywords in Post Titles",
        height=_h(15, per_row=30, base=100),
        margin=dict(l=10, r=60, t=55, b=30),
        xaxis=dict(**GRID, title="Mentions"),
        yaxis=dict(**NO_GRID, autorange="reversed", tickfont=dict(size=12)),
    )
    return fig


def chart_score_histogram(posts: List[Dict]) -> go.Figure:
    fig = go.Figure(go.Histogram(
        x=[p["score"] for p in posts],
        nbinsx=min(10, len(posts)),
        marker=dict(
            color="rgba(124,58,237,.75)",
            line=dict(color="rgba(167,139,250,.5)", width=1),
        ),
        hovertemplate="Score range: %{x}<br>Posts: %{y}<extra></extra>",
    ))
    fig.update_layout(
        **BASE, title="📊 Score Distribution Histogram",
        height=380, margin=dict(l=30, r=30, t=55, b=50),
        xaxis=dict(**GRID, title="Score"),
        yaxis=dict(**GRID, title="# Posts"),
        bargap=0.08,
    )
    return fig


def chart_comments_bar(posts: List[Dict]) -> go.Figure:
    n  = len(posts)
    sp = sorted(posts, key=lambda p: p["num_comments"], reverse=True)
    labels   = [f"{p['title'][:55]}…" if len(p["title"]) > 55 else p["title"] for p in sp]
    comments = [p["num_comments"] for p in sp]
    mx       = max(comments) or 1
    colors   = [f"rgba({int(60+195*(c/mx))},40,200,.8)" for c in comments]

    fig = go.Figure(go.Bar(
        x=comments, y=labels, orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(167,139,250,.4)", width=1)),
        text=[f"{c:,}" for c in comments],
        textposition="outside",
        textfont=dict(color="#c4b5fd", size=11),
        hovertemplate="<b>%{y}</b><br>Comments: %{x:,}<extra></extra>",
    ))
    fig.update_layout(
        **BASE,
        title="💬 Comment Count per Post",
        height=_h(n, per_row=45, base=140),
        margin=dict(l=10, r=80, t=55, b=30),
        xaxis=dict(**GRID, title="Comments", range=[0, mx * 1.20]),
        yaxis=dict(**NO_GRID, autorange="reversed", tickfont=dict(size=11)),
    )
    return fig


def chart_weight_funnel(posts: List[Dict]) -> go.Figure:
    tw     = sum(calc_weight(p["score"]) for p in posts)
    wts    = [round(calc_weight(p["score"]) / tw * 100, 1) for p in posts]
    labels = [f"#{i}  {p['title'][:45]}…" if len(p["title"]) > 45
              else f"#{i}  {p['title']}" for i, p in enumerate(posts, 1)]
    mx     = max(wts) or 1
    colors = [f"rgba({int(80+175*(v/mx))},55,237,.82)" for v in wts]

    fig = go.Figure(go.Funnel(
        y=labels, x=wts,
        textinfo="value+percent initial",
        textfont=dict(color="#e8e6f0"),
        marker=dict(color=colors, line=dict(color="rgba(167,139,250,.3)", width=1)),
        hovertemplate="<b>%{y}</b><br>Influence: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        **BASE,
        title="🔺 Post Influence Weight  (log-scaled by score)",
        height=_h(len(posts), per_row=42, base=120),
        margin=dict(l=10, r=20, t=55, b=30),
    )
    return fig


## ── Main ─────────────────────────────────────────────────────────────────────

def main():
    st.title("📊 Reddit Topic Analyzer")
    st.markdown("*AI-powered insights weighted by community engagement*")

    with st.sidebar:
        st.header("⚙️ Settings")
        num_posts = st.slider("Posts to analyze", 5, 25, 10)
        models = get_available_models()
        if not models:
            st.error("No Ollama models found. Is Ollama running?")
            st.stop()
        selected_model = st.selectbox("Ollama Model", models)

    topic = st.text_input("🔍 Enter a topic", placeholder="e.g. artificial intelligence")

    if not st.button("Analyze", use_container_width=True):
        return
    if not topic:
        st.warning("Please enter a topic.")
        return

    with st.spinner("Fetching Reddit posts…"):
        reddit = praw.Reddit(client_id=APP_ID, client_secret=APP_SECRET, user_agent=USER_AGENT)
        posts  = search_reddit_posts(reddit, topic, num_posts)

    if not posts:
        st.error("No posts found.")
        return

    ## ── Metrics ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Key Metrics</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    avg_ratio = round(sum(p["upvote_ratio"] for p in posts) / len(posts) * 100, 1)
    for col, val, lbl in zip(
        [c1, c2, c3, c4],
        [len(posts), f"{sum(p['score'] for p in posts):,}",
         f"{sum(p['num_comments'] for p in posts):,}", f"{avg_ratio}%"],
        ["Posts Analyzed", "Total Score", "Total Comments", "Avg Upvote Ratio"],
    ):
        col.markdown(
            f'<div class="metric-card"><div class="value">{val}</div>'
            f'<div class="label">{lbl}</div></div>',
            unsafe_allow_html=True,
        )

    ## ── LINE CHARTS (full width) ─────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Line Charts — Score Trends</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_score_line(posts),      use_container_width=True)
    st.plotly_chart(chart_cumulative_line(posts), use_container_width=True)

    ## ── Score bar (full width — needs all vertical space) ───────────────────
    st.markdown('<div class="section-header">Score Ranking</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_score_bar(posts), use_container_width=True)

    ## ── Subreddit pie ────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Subreddit Distribution</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_subreddit_pie(posts), use_container_width=True)

    ## ── Engagement scatter (full width) ─────────────────────────────────────
    st.markdown('<div class="section-header">Engagement — Score vs. Comments</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_engagement_scatter(posts), use_container_width=True)
    st.plotly_chart(chart_upvote_gauge(posts),       use_container_width=True)

    ## ── Keywords ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Content Patterns — Keywords</div>', unsafe_allow_html=True)
    kw_tree = chart_keyword_treemap(posts)
    if kw_tree:
        st.plotly_chart(kw_tree, use_container_width=True)
    kw_bar = chart_keyword_bar(posts)
    if kw_bar:
        st.plotly_chart(kw_bar, use_container_width=True)

    ## ── Comments + histogram ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">Discussion & Score Spread</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_comments_bar(posts),    use_container_width=True)
    st.plotly_chart(chart_score_histogram(posts), use_container_width=True)

    ## ── Funnel ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Influence Weight</div>', unsafe_allow_html=True)
    st.plotly_chart(chart_weight_funnel(posts), use_container_width=True)

    ## ── AI Analysis ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🤖 AI Analysis</div>', unsafe_allow_html=True)
    with st.spinner("Generating AI insights…"):
        prompt       = generate_analysis_prompt(topic, posts)
        response     = ollama.generate(model=selected_model, prompt=prompt)
        summary_text = response.response
    st.markdown(summary_text)

    ## ── Raw table ────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Raw Post Data</div>', unsafe_allow_html=True)
    df = pd.DataFrame(posts)[["title","subreddit","score","num_comments","upvote_ratio","url"]]
    df.columns = ["Title","Subreddit","Score","Comments","Upvote Ratio","URL"]
    st.dataframe(df, use_container_width=True, height=420)

    ## ── Download ─────────────────────────────────────────────────────────────
    st.download_button(
        "⬇️ Download Analysis (Markdown)",
        data=f"# Reddit Analysis: {topic}\n\n{summary_text}",
        file_name=f"reddit_analysis_{topic.replace(' ','_')}.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()