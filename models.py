"""Shared data structures used across the Creator Idea Validator."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Video:
    video_id: str
    title: str
    channel: str
    published_at: Optional[str]
    views: Optional[int]
    likes: Optional[int]
    comments: Optional[int]
    url: str
    age_days: Optional[int] = None
    views_per_day: Optional[float] = None
    engagement_rate: Optional[float] = None


@dataclass
class SubScore:
    name: str
    score: float  # 0-100, neutral (50) when evidence is insufficient
    insufficient_data: bool
    note: str


@dataclass
class TrendScore:
    popularity: SubScore
    momentum: SubScore
    engagement: SubScore
    novelty: SubScore
    competition_opportunity: SubScore
    total: int
    weights: dict


@dataclass
class AggregateMetrics:
    video_count: int
    median_views: Optional[float]
    median_views_per_day: Optional[float]
    median_engagement_rate: Optional[float]
    top_video: Optional[Video]
    recent_count: int
    previous_count: int
    recent_median_views_per_day: Optional[float]
    previous_median_views_per_day: Optional[float]
    momentum_ratio: Optional[float]
    videos: list = field(default_factory=list)
