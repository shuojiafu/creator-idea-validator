"""Transparent, deterministic scoring logic for the Trend Potential Score.

All numeric, data-driven sub-scores are computed here in plain Python from
YouTube metrics. The only sub-score that depends on an LLM judgement is
novelty (Qwen compares the idea's angle against comparable video titles).
When evidence is insufficient for a component, a neutral score of 50 is
used and the component is flagged so the UI can tell the user what happened.
"""
import math
import statistics
from datetime import datetime
from typing import Optional

from models import AggregateMetrics, SubScore, TrendScore, Video

WEIGHTS = {
    "popularity": 0.30,
    "momentum": 0.25,
    "engagement": 0.20,
    "novelty": 0.15,
    "competition_opportunity": 0.10,
}

NEUTRAL_SCORE = 50.0


def _median(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return statistics.median(vals)


def _clip(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, x))


def build_video(raw: dict, now: datetime) -> Video:
    published_at = raw.get("published_at")
    age_days = None
    if published_at:
        try:
            pub_dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            age_days = max((now - pub_dt).days, 1)
        except ValueError:
            age_days = None

    views = raw.get("views")
    views_per_day = None
    if views is not None and age_days:
        views_per_day = views / age_days

    likes = raw.get("likes")
    comments = raw.get("comments")
    engagement_rate = None
    if likes is not None and comments is not None and views:
        engagement_rate = (likes + comments) / views

    return Video(
        video_id=raw.get("video_id", ""),
        title=raw.get("title", ""),
        channel=raw.get("channel", ""),
        published_at=published_at,
        views=views,
        likes=likes,
        comments=comments,
        url=raw.get("url", ""),
        age_days=age_days,
        views_per_day=views_per_day,
        engagement_rate=engagement_rate,
    )


def aggregate_metrics(raw_videos: list, now: datetime) -> AggregateMetrics:
    videos = [build_video(v, now) for v in raw_videos]

    if not videos:
        return AggregateMetrics(
            video_count=0,
            median_views=None,
            median_views_per_day=None,
            median_engagement_rate=None,
            top_video=None,
            recent_count=0,
            previous_count=0,
            recent_median_views_per_day=None,
            previous_median_views_per_day=None,
            momentum_ratio=None,
            videos=[],
        )

    median_views = _median([v.views for v in videos])
    median_vpd = _median([v.views_per_day for v in videos])
    median_eng = _median([v.engagement_rate for v in videos])

    with_views = [v for v in videos if v.views is not None]
    top_video = max(with_views, key=lambda v: v.views) if with_views else None

    recent = [v for v in videos if v.age_days is not None and v.age_days <= 30]
    previous = [v for v in videos if v.age_days is not None and 31 <= v.age_days <= 60]
    recent_vpd = _median([v.views_per_day for v in recent])
    previous_vpd = _median([v.views_per_day for v in previous])

    momentum_ratio = None
    if recent_vpd is not None and previous_vpd is not None and previous_vpd > 0:
        momentum_ratio = recent_vpd / previous_vpd

    return AggregateMetrics(
        video_count=len(videos),
        median_views=median_views,
        median_views_per_day=median_vpd,
        median_engagement_rate=median_eng,
        top_video=top_video,
        recent_count=len(recent),
        previous_count=len(previous),
        recent_median_views_per_day=recent_vpd,
        previous_median_views_per_day=previous_vpd,
        momentum_ratio=momentum_ratio,
        videos=videos,
    )


def score_popularity(agg: AggregateMetrics) -> SubScore:
    if agg.video_count == 0 or agg.median_views_per_day is None:
        return SubScore(
            "popularity", NEUTRAL_SCORE, True,
            "No comparable YouTube videos with view data were found; using a neutral score.",
        )
    vpd = agg.median_views_per_day
    raw = 100 * math.log10(vpd + 1) / math.log10(50_000)
    return SubScore(
        "popularity", _clip(raw), False,
        f"Based on median views/day across comparable videos ({vpd:,.0f}/day).",
    )


def score_momentum(agg: AggregateMetrics) -> SubScore:
    if agg.momentum_ratio is None:
        return SubScore(
            "momentum", NEUTRAL_SCORE, True,
            "Not enough videos in both the last-30-day and prior 31-60-day windows to measure "
            "momentum; using a neutral score.",
        )
    raw = 50 + (agg.momentum_ratio - 1) * 50
    return SubScore(
        "momentum", _clip(raw), False,
        f"Recent 30-day median views/day are {agg.momentum_ratio:.2f}x the prior 31-60-day period.",
    )


def score_engagement(agg: AggregateMetrics) -> SubScore:
    if agg.median_engagement_rate is None:
        return SubScore(
            "engagement", NEUTRAL_SCORE, True,
            "Like/comment counts were unavailable for comparable videos; using a neutral score.",
        )
    rate = agg.median_engagement_rate
    raw = (rate / 0.08) * 100
    return SubScore(
        "engagement", _clip(raw), False,
        f"Based on median (likes+comments)/views of {rate:.1%} across comparable videos.",
    )


def score_competition_opportunity(agg: AggregateMetrics) -> SubScore:
    n = agg.video_count
    if n == 0:
        return SubScore(
            "competition_opportunity", 30.0, True,
            "No comparable videos were found, so there is little evidence of demand; opportunity is capped.",
        )
    if n <= 3:
        val, note = 45.0, f"Only {n} comparable video(s) found - limited demonstrated demand."
    elif n <= 10:
        val, note = 85.0, f"{n} comparable videos found - healthy demonstrated demand with room to differentiate."
    elif n <= 20:
        val, note = 65.0, f"{n} comparable videos found - demand exists but the space is getting crowded."
    else:
        val, note = 40.0, f"{n} comparable videos found - this exact idea space looks heavily saturated."
    return SubScore("competition_opportunity", val, False, note)


def score_novelty(novelty_score: Optional[float]) -> SubScore:
    if novelty_score is None:
        return SubScore(
            "novelty", NEUTRAL_SCORE, True,
            "Qwen did not return a novelty assessment; using a neutral score.",
        )
    return SubScore(
        "novelty", _clip(float(novelty_score)), False,
        "Based on Qwen's comparison of this idea's specific angle against comparable video titles/formats.",
    )


def compute_trend_score(agg: AggregateMetrics, novelty_score: Optional[float]) -> TrendScore:
    popularity = score_popularity(agg)
    momentum = score_momentum(agg)
    engagement = score_engagement(agg)
    novelty = score_novelty(novelty_score)
    competition = score_competition_opportunity(agg)

    total = (
        WEIGHTS["popularity"] * popularity.score
        + WEIGHTS["momentum"] * momentum.score
        + WEIGHTS["engagement"] * engagement.score
        + WEIGHTS["novelty"] * novelty.score
        + WEIGHTS["competition_opportunity"] * competition.score
    )
    total = round(_clip(total))

    return TrendScore(
        popularity=popularity,
        momentum=momentum,
        engagement=engagement,
        novelty=novelty,
        competition_opportunity=competition,
        total=total,
        weights=WEIGHTS,
    )
