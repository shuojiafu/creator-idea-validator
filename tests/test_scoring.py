import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import scoring

NOW = datetime(2026, 8, 6, tzinfo=timezone.utc)


def make_video(days_ago, views=1000, likes=50, comments=10, video_id="v1"):
    published = (NOW - timedelta(days=days_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "video_id": video_id,
        "title": f"Video {video_id}",
        "channel": "Some Channel",
        "published_at": published,
        "views": views,
        "likes": likes,
        "comments": comments,
        "url": f"https://www.youtube.com/watch?v={video_id}",
    }


def test_normal_metrics():
    videos = [make_video(10, views=10000, likes=500, comments=100, video_id="a"),
              make_video(45, views=5000, likes=200, comments=50, video_id="b")]
    agg = scoring.aggregate_metrics(videos, NOW)
    assert agg.video_count == 2
    assert agg.median_views == 7500
    assert agg.recent_count == 1
    assert agg.previous_count == 1
    assert agg.median_engagement_rate is not None
    assert agg.momentum_ratio is not None


def test_zero_views_no_crash_no_engagement():
    videos = [make_video(5, views=0, likes=0, comments=0, video_id="z")]
    agg = scoring.aggregate_metrics(videos, NOW)
    v = agg.videos[0]
    assert v.views_per_day == 0
    assert v.engagement_rate is None  # avoid division by zero


def test_missing_likes_comments():
    raw = make_video(5, views=1000, video_id="m")
    raw["likes"] = None
    raw["comments"] = None
    agg = scoring.aggregate_metrics([raw], NOW)
    assert agg.videos[0].engagement_rate is None
    assert agg.median_engagement_rate is None
    engagement_sub = scoring.score_engagement(agg)
    assert engagement_sub.insufficient_data is True
    assert engagement_sub.score == scoring.NEUTRAL_SCORE


def test_no_previous_period_videos():
    videos = [make_video(5, video_id="r1"), make_video(15, video_id="r2")]
    agg = scoring.aggregate_metrics(videos, NOW)
    assert agg.previous_count == 0
    momentum_sub = scoring.score_momentum(agg)
    assert momentum_sub.insufficient_data is True
    assert momentum_sub.score == scoring.NEUTRAL_SCORE


def test_empty_results():
    agg = scoring.aggregate_metrics([], NOW)
    assert agg.video_count == 0
    assert agg.median_views is None
    assert agg.top_video is None

    score = scoring.compute_trend_score(agg, novelty_score=None)
    assert score.popularity.insufficient_data is True
    assert score.momentum.insufficient_data is True
    assert score.engagement.insufficient_data is True
    assert score.novelty.insufficient_data is True
    assert score.competition_opportunity.insufficient_data is True
    assert 0 <= score.total <= 100


def test_scores_clip_to_0_100():
    videos = [make_video(5, views=10_000_000, likes=5_000_000, comments=1_000_000, video_id="huge")]
    agg = scoring.aggregate_metrics(videos, NOW)
    pop = scoring.score_popularity(agg)
    eng = scoring.score_engagement(agg)
    assert 0 <= pop.score <= 100
    assert 0 <= eng.score <= 100

    novelty_sub = scoring.score_novelty(500)
    assert novelty_sub.score == 100

    novelty_sub_neg = scoring.score_novelty(-50)
    assert novelty_sub_neg.score == 0


def test_compute_trend_score_total_rounded_and_bounded():
    videos = [make_video(5, views=50000, likes=2000, comments=500, video_id="a"),
              make_video(50, views=20000, likes=500, comments=100, video_id="b")]
    agg = scoring.aggregate_metrics(videos, NOW)
    score = scoring.compute_trend_score(agg, novelty_score=70)
    assert isinstance(score.total, int)
    assert 0 <= score.total <= 100
