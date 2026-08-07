"""Orchestrates the Creator Idea Validator workflow.

Idea -> Qwen concept extraction -> YouTube search + Qwen web search
     -> Python metrics/scoring -> Qwen critique -> improved concepts
     -> optional creator-fit analysis
"""
import logging
from datetime import datetime, timezone

import scoring
from qwen_client import QwenClient, QwenConfigError
from youtube_client import YouTubeClient

logger = logging.getLogger(__name__)

MAX_RESULTS_PER_QUERY = 15
COMPARABLE_WINDOW_DAYS = 60


def _aggregate_for_prompt(agg) -> dict:
    return {
        "comparable_video_count": agg.video_count,
        "median_views": agg.median_views,
        "median_views_per_day": agg.median_views_per_day,
        "median_engagement_rate": agg.median_engagement_rate,
        "recent_30d_video_count": agg.recent_count,
        "previous_31_60d_video_count": agg.previous_count,
        "recent_30d_median_views_per_day": agg.recent_median_views_per_day,
        "previous_31_60d_median_views_per_day": agg.previous_median_views_per_day,
        "momentum_ratio_recent_vs_previous": agg.momentum_ratio,
    }


def _top_videos_for_prompt(agg, limit: int = 10) -> list:
    with_views = [v for v in agg.videos if v.views is not None]
    top = sorted(with_views, key=lambda v: v.views, reverse=True)[:limit]
    return [
        {
            "title": v.title,
            "channel": v.channel,
            "published_at": v.published_at,
            "views": v.views,
            "views_per_day": round(v.views_per_day) if v.views_per_day is not None else None,
            "engagement_rate": v.engagement_rate,
        }
        for v in top
    ]


def run_creator_section(idea: str, breakdown: dict, channel_ref: str, youtube: YouTubeClient,
                         qwen: QwenClient, now: datetime):
    if not channel_ref or not youtube.available:
        return None
    raw_videos = youtube.get_channel_recent_videos(channel_ref, max_results=20)
    if not raw_videos:
        return None

    creator_agg = scoring.aggregate_metrics(raw_videos, now)
    top_titles = [
        v.title for v in sorted(
            [v for v in creator_agg.videos if v.views is not None],
            key=lambda v: v.views, reverse=True,
        )[:5]
    ]
    summary = {
        "video_count": creator_agg.video_count,
        "median_views": creator_agg.median_views,
        "median_views_per_day": creator_agg.median_views_per_day,
        "top_recent_titles_by_views": top_titles,
    }

    try:
        fit = qwen.creator_fit(idea, breakdown, summary)
    except QwenConfigError as e:
        logger.warning("Creator fit analysis skipped: %s", e)
        return None

    return {"aggregate": creator_agg, "summary": summary, "fit": fit}


def run_analysis(idea: str, platform: str, channel_ref: str, niche: str,
                  qwen: QwenClient, youtube: YouTubeClient) -> dict:
    trace = {}
    now = datetime.now(timezone.utc)

    # Step 1: Qwen decomposes the idea into researchable concepts.
    breakdown = qwen.understand_idea(idea, platform=platform, niche=niche)
    queries = [q for q in (breakdown.get("search_queries") or []) if isinstance(q, str) and q.strip()]
    trace["queries"] = queries

    # Step 2: YouTube evidence gathering (deduplicated across queries).
    all_videos = {}
    if youtube.available:
        for q in queries:
            for v in youtube.search_videos(q, days_back=COMPARABLE_WINDOW_DAYS, max_results=MAX_RESULTS_PER_QUERY):
                all_videos[v["video_id"]] = v
    videos = list(all_videos.values())
    trace["videos_retrieved"] = len(videos)
    trace["youtube_available"] = youtube.available

    aggregate = scoring.aggregate_metrics(videos, now)

    # Step 3: Qwen web search for supplementary current signals.
    try:
        web_signals = qwen.web_search_signals(idea, breakdown.get("topics", []))
    except QwenConfigError as e:
        web_signals = {"findings": [], "error": str(e)}
    trace["web_signals_error"] = web_signals.get("error")

    # Step 4: Critique, grounded in the collected evidence.
    critique_context = {
        "idea": idea,
        "platform": platform,
        "niche": niche or None,
        "breakdown": breakdown,
        "youtube_evidence_available": youtube.available,
        "aggregate_metrics": _aggregate_for_prompt(aggregate),
        "top_comparable_videos": _top_videos_for_prompt(aggregate),
        "web_signals": web_signals.get("findings", []),
    }
    critique = qwen.critique_idea(critique_context)

    novelty_score = critique.get("novelty_score")
    if not isinstance(novelty_score, (int, float)):
        novelty_score = None

    score = scoring.compute_trend_score(aggregate, novelty_score)

    # Step 5: Improved variants, grounded in the same evidence + critique.
    variant_context = dict(critique_context)
    variant_context["critique"] = critique
    variant_context["current_trend_potential_score"] = score.total
    variants_result = qwen.generate_variants(variant_context)

    # Step 6 (optional, P2): creator-specific fit if a channel was supplied.
    creator = run_creator_section(idea, breakdown, channel_ref, youtube, qwen, now)

    return {
        "idea": idea,
        "platform": platform,
        "niche": niche,
        "breakdown": breakdown,
        "aggregate": aggregate,
        "score": score,
        "web_signals": web_signals,
        "critique": critique,
        "variants": variants_result,
        "creator": creator,
        "trace": trace,
    }
