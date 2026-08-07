"""Creator Idea Validator - Streamlit app.

Idea -> Search current evidence -> Analyze comparable content
     -> Score trend potential -> Critique -> Improve -> Recommend
"""
import logging
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import analyzer
from qwen_client import QwenClient, QwenConfigError
from youtube_client import YouTubeClient

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    for _key, _value in st.secrets.items():
        os.environ.setdefault(_key, str(_value))
except Exception:
    pass  # no Streamlit secrets configured (e.g. running locally with only .env)

st.set_page_config(page_title="Creator Idea Validator", page_icon="🎬", layout="wide")

SUB_SCORE_LABELS = {
    "popularity": "Popularity (30%)",
    "momentum": "Momentum (25%)",
    "engagement": "Engagement (20%)",
    "novelty": "Novelty (15%)",
    "competition_opportunity": "Competition Opp. (10%)",
}
SUB_SCORE_ORDER = ["popularity", "momentum", "engagement", "novelty", "competition_opportunity"]


def fmt_num(x):
    if x is None:
        return "N/A"
    return f"{x:,.0f}"


def fmt_pct(x):
    if x is None:
        return "N/A"
    return f"{x:.1%}"


def score_badge(total: int):
    if total >= 80:
        return "Strong", "🟢"
    if total >= 60:
        return "Promising", "🟡"
    if total >= 40:
        return "Moderate", "🟠"
    return "Low", "🔴"


@st.cache_resource
def get_youtube_client():
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip() or None
    return YouTubeClient(api_key)


def get_qwen_client():
    try:
        return QwenClient(), None
    except QwenConfigError as e:
        return None, str(e)


def render_score_section(score):
    label, emoji = score_badge(score.total)
    st.markdown("## Trend Potential")
    col1, col2 = st.columns([1, 3])
    with col1:
        st.markdown(f"# {score.total} / 100")
        st.markdown(f"### {emoji} {label}")
    with col2:
        st.caption("This score reflects current evidence and is not a probability of going viral.")
        st.caption(
            "Trend Potential is a heuristic based on currently observable social and web signals. "
            "It is not a prediction or guarantee of future performance."
        )
        cols = st.columns(5)
        for col, name in zip(cols, SUB_SCORE_ORDER):
            sub = getattr(score, name)
            with col:
                st.metric(SUB_SCORE_LABELS[name], f"{sub.score:.0f}")
                if sub.insufficient_data:
                    st.caption("⚠️ limited evidence")

    st.markdown("## Why?")
    for name in SUB_SCORE_ORDER:
        sub = getattr(score, name)
        st.markdown(f"- **{SUB_SCORE_LABELS[name]}:** {sub.note}")


def render_market_evidence(result, youtube_available: bool):
    st.markdown("## Market Evidence")
    agg = result["aggregate"]
    if agg.video_count == 0:
        if youtube_available:
            st.info("No comparable YouTube videos were found for this idea's search queries.")
        else:
            st.info("YouTube metrics are unavailable because YOUTUBE_API_KEY is not set.")
        return

    st.caption(
        f"{agg.video_count} comparable videos found · median views {fmt_num(agg.median_views)} · "
        f"median views/day {fmt_num(agg.median_views_per_day)} · "
        f"median engagement {fmt_pct(agg.median_engagement_rate)}"
    )
    if agg.top_video is not None:
        st.caption(f"Highest-performing comparable video: **{agg.top_video.title}** ({fmt_num(agg.top_video.views)} views)")
    if agg.recent_count or agg.previous_count:
        st.caption(
            f"Recent period (last 30d): {agg.recent_count} videos, median views/day "
            f"{fmt_num(agg.recent_median_views_per_day)}. Previous period (31-60d): "
            f"{agg.previous_count} videos, median views/day {fmt_num(agg.previous_median_views_per_day)}."
        )

    top_videos = sorted([v for v in agg.videos if v.views is not None], key=lambda v: v.views, reverse=True)[:10]
    if top_videos:
        df = pd.DataFrame([{
            "Title": v.title,
            "Channel": v.channel,
            "Published": v.published_at[:10] if v.published_at else "Unknown",
            "Views": v.views,
            "Views/day": round(v.views_per_day) if v.views_per_day is not None else None,
            "Engagement": fmt_pct(v.engagement_rate),
            "Link": v.url,
        } for v in top_videos])
        st.dataframe(
            df, width="stretch", hide_index=True,
            column_config={"Link": st.column_config.LinkColumn(display_text="Watch")},
        )


def render_web_signals(result):
    st.markdown("## Current Web Signals")
    findings = (result.get("web_signals") or {}).get("findings") or []
    if not findings:
        st.caption("No current web signals were found.")
        return
    for f in findings[:5]:
        text = f.get("finding", "")
        source = f.get("source")
        st.markdown(f"- {text}" + (f" _(source: {source})_" if source else ""))


def render_critique(result):
    critique = result.get("critique") or {}
    st.markdown("## What Works About Your Idea")
    for s in critique.get("strengths") or []:
        st.markdown(f"- {s}")
    if not critique.get("strengths"):
        st.caption("No specific strengths returned.")

    st.markdown("## What Could Hold It Back")
    for w in critique.get("weaknesses") or []:
        st.markdown(f"- {w}")
    if critique.get("saturation_risks"):
        st.markdown("**Saturation risks:**")
        for r in critique["saturation_risks"]:
            st.markdown(f"- {r}")
    if critique.get("opportunities"):
        st.markdown("**Opportunities:**")
        for o in critique["opportunities"]:
            st.markdown(f"- {o}")


def render_variants(result, key_prefix: str):
    st.markdown("## How I Would Improve It")
    variants = (result.get("variants") or {}).get("variants") or []
    if not variants:
        st.caption("No variants were generated.")
        return

    cols = st.columns(len(variants))
    for i, (col, variant) in enumerate(zip(cols, variants)):
        with col:
            with st.container(border=True):
                st.markdown(f"**{variant.get('title', '')}**")
                st.write(variant.get("concept", ""))
                st.caption(f"Hook: {variant.get('hook', '')}")
                st.caption(f"Novelty angle: {variant.get('novelty_angle', '')}")
                st.markdown(f"_{variant.get('why_better', '')}_")
                st.metric("Estimated score", variant.get("estimated_trend_score", "?"))
                st.caption("Estimated score based on existing evidence")
                if st.button("Re-analyze this version", key=f"{key_prefix}_reanalyze_{i}"):
                    st.session_state.reanalyze_request = {
                        "idea": f"{variant.get('title', '')} - {variant.get('concept', '')}",
                        "original_total": result["score"].total,
                    }

    rec_idx = (result.get("variants") or {}).get("recommended_index", 0)
    if isinstance(rec_idx, int) and 0 <= rec_idx < len(variants):
        rec = variants[rec_idx]
        st.markdown("## Recommended Direction")
        with st.container(border=True):
            st.markdown(f"### 🏆 {rec.get('title', '')}")
            st.write(rec.get("concept", ""))
            st.markdown((result.get("variants") or {}).get("recommended_reason", ""))


def render_creator_fit(result):
    creator = result.get("creator")
    if not creator:
        return
    st.markdown("## Fit For Your Channel")
    fit = creator.get("fit") or {}
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Market Potential", f"{result['score'].total}/100")
    with c2:
        st.metric("Creator Fit", f"{fit.get('creator_fit_score', 'N/A')}/100")
    if fit.get("explanation"):
        st.markdown(fit["explanation"])
    if fit.get("reframed_idea"):
        st.markdown(f"**Suggested reframing for your channel:** {fit['reframed_idea']}")


def render_transparency(result):
    with st.expander("How the agent reached this conclusion"):
        trace = result["trace"]
        agg = result["aggregate"]

        st.markdown("**1. Concepts extracted**")
        st.json(result["breakdown"])

        st.markdown("**2. Search queries generated**")
        st.write(trace.get("queries", []))

        st.markdown("**3. Videos retrieved**")
        if trace.get("youtube_available"):
            st.write(f"{trace.get('videos_retrieved', 0)} unique comparable videos retrieved.")
        else:
            st.write("YouTube API unavailable - no quantitative video evidence retrieved.")

        st.markdown("**4. Quantitative signals calculated**")
        st.json({
            "video_count": agg.video_count,
            "median_views": agg.median_views,
            "median_views_per_day": agg.median_views_per_day,
            "median_engagement_rate": agg.median_engagement_rate,
            "recent_30d_count": agg.recent_count,
            "previous_31_60d_count": agg.previous_count,
            "momentum_ratio": agg.momentum_ratio,
        })

        st.markdown("**5. Web signals retrieved**")
        st.write((result.get("web_signals") or {}).get("findings", []))

        st.markdown("**6. Scoring formula**")
        st.code(
            "Trend Potential = 0.30*popularity + 0.25*momentum + 0.20*engagement "
            "+ 0.15*novelty + 0.10*competition_opportunity",
            language="text",
        )

        st.markdown("**7. Final reasoning**")
        st.write((result.get("critique") or {}).get("recommendation_summary", ""))


def render_result(result, key_prefix: str, youtube_available: bool):
    render_score_section(result["score"])
    render_market_evidence(result, youtube_available)
    render_web_signals(result)
    render_critique(result)
    render_variants(result, key_prefix)
    render_creator_fit(result)
    render_transparency(result)


def main():
    st.title("Creator Idea Validator")
    st.markdown(
        "**Test your next content idea against current social and web signals "
        "before you spend time creating it.**"
    )

    qwen, qwen_error = get_qwen_client()
    youtube = get_youtube_client()

    if qwen_error:
        st.error("Alibaba Cloud Model Studio / Qwen is not configured.")
        st.code(
            "DASHSCOPE_API_KEY=your-model-studio-api-key\n"
            "ALIBABA_WORKSPACE_ID=your-singapore-workspace-id\n"
            "# or set ALIBABA_BASE_URL directly\n"
            "QWEN_MODEL=qwen3.7-plus",
            language="bash",
        )
        st.caption(qwen_error)
        st.stop()

    if not youtube.available:
        st.warning(
            "YOUTUBE_API_KEY is not set - the app will still run using Qwen web-search evidence, "
            "but quantitative YouTube metrics will be unavailable."
        )

    for key, default in [("result", None), ("inputs", None), ("reanalyze_request", None)]:
        if key not in st.session_state:
            st.session_state[key] = default

    st.markdown("### What's your content idea?")
    idea = st.text_area(
        "content idea", label_visibility="collapsed", height=100,
        placeholder="I want to let AI choose everything I eat for seven days.",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Target platform")
        platform = st.selectbox("platform", ["YouTube", "YouTube Shorts"], label_visibility="collapsed")
        st.markdown("### Creator channel")
        channel_ref = st.text_input(
            "channel", label_visibility="collapsed",
            placeholder="Optional: YouTube channel URL, @handle, or channel ID",
        )
    with col2:
        st.markdown("### Target audience / niche")
        niche = st.text_input(
            "niche", label_visibility="collapsed",
            placeholder="Optional, e.g. AI and productivity, fitness, college students",
        )

    analyze_clicked = st.button("Analyze Idea", type="primary")

    if analyze_clicked:
        if not idea.strip():
            st.error("Please enter a content idea.")
        else:
            with st.spinner("Researching evidence and evaluating your idea..."):
                try:
                    result = analyzer.run_analysis(idea.strip(), platform, channel_ref.strip(), niche.strip(), qwen, youtube)
                except QwenConfigError as e:
                    result = None
                    st.error(f"Alibaba/Qwen error: {e}")
                except Exception:
                    result = None
                    logger.exception("Analysis failed")
                    st.error("Something went wrong while analyzing your idea. Please try again.")
            if result:
                st.session_state.result = result
                st.session_state.inputs = {"platform": platform, "channel_ref": channel_ref.strip(), "niche": niche.strip()}
                st.session_state.reanalyze_request = None

    if st.session_state.result:
        st.divider()
        render_result(st.session_state.result, key_prefix="orig", youtube_available=youtube.available)

    if st.session_state.reanalyze_request:
        req = st.session_state.reanalyze_request
        inputs = st.session_state.inputs or {"platform": platform, "channel_ref": "", "niche": ""}
        st.divider()
        st.markdown("## Re-Analysis")
        with st.spinner("Re-analyzing improved version..."):
            try:
                new_result = analyzer.run_analysis(
                    req["idea"], inputs["platform"], inputs["channel_ref"], inputs["niche"], qwen, youtube,
                )
            except QwenConfigError as e:
                new_result = None
                st.error(f"Alibaba/Qwen error: {e}")
            except Exception:
                new_result = None
                logger.exception("Re-analysis failed")
                st.error("Something went wrong while re-analyzing. Please try again.")

        if new_result:
            orig_total = req["original_total"]
            new_total = new_result["score"].total
            delta = new_total - orig_total
            c1, c2, c3 = st.columns(3)
            c1.metric("Original idea", f"{orig_total}/100")
            c2.metric("Improved idea", f"{new_total}/100")
            c3.metric("Change", f"{delta:+d} points")
            render_result(new_result, key_prefix="reanalysis", youtube_available=youtube.available)

        st.session_state.reanalyze_request = None


if __name__ == "__main__":
    main()
