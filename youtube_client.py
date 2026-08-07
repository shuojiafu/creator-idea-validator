"""Thin wrapper around the YouTube Data API v3.

Never raises on network/API errors - all methods degrade to empty results so the
app can keep running on Qwen web-search evidence alone when YouTube is unavailable.
"""
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
CHANNELS_URL = "https://www.googleapis.com/youtube/v3/channels"

REQUEST_TIMEOUT = 15


def _safe_int(value) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class YouTubeClient:
    def __init__(self, api_key: Optional[str]):
        self.api_key = api_key or None

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def search_videos(self, query: str, days_back: int = 60, max_results: int = 15) -> list:
        if not self.available:
            return []
        published_after = datetime.now(timezone.utc) - timedelta(days=days_back)
        params = {
            "key": self.api_key,
            "q": query,
            "part": "snippet",
            "type": "video",
            "order": "relevance",
            "maxResults": max_results,
            "relevanceLanguage": "en",
            "publishedAfter": published_after.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        try:
            resp = requests.get(SEARCH_URL, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.warning("YouTube search failed for %r: %s", query, e)
            return []

        items = resp.json().get("items", [])
        video_ids = [i["id"]["videoId"] for i in items if i.get("id", {}).get("videoId")]
        if not video_ids:
            return []
        return self._get_video_details(video_ids)

    def _get_video_details(self, video_ids: list) -> list:
        results = []
        for i in range(0, len(video_ids), 50):
            batch = video_ids[i:i + 50]
            params = {"key": self.api_key, "id": ",".join(batch), "part": "snippet,statistics"}
            try:
                resp = requests.get(VIDEOS_URL, params=params, timeout=REQUEST_TIMEOUT)
                resp.raise_for_status()
            except requests.RequestException as e:
                logger.warning("YouTube video details lookup failed: %s", e)
                continue
            for item in resp.json().get("items", []):
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})
                video_id = item.get("id")
                results.append({
                    "video_id": video_id,
                    "title": snippet.get("title", ""),
                    "channel": snippet.get("channelTitle", ""),
                    "published_at": snippet.get("publishedAt"),
                    "views": _safe_int(stats.get("viewCount")),
                    "likes": _safe_int(stats.get("likeCount")),
                    "comments": _safe_int(stats.get("commentCount")),
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                })
        return results

    def resolve_channel_id(self, channel_ref: str) -> Optional[str]:
        if not self.available or not channel_ref:
            return None
        ref = channel_ref.strip()

        if "youtube.com" in ref:
            m = re.search(r"youtube\.com/channel/([A-Za-z0-9_-]+)", ref)
            if m:
                return m.group(1)
            m = re.search(r"youtube\.com/@([A-Za-z0-9_.\-]+)", ref)
            if m:
                ref = "@" + m.group(1)
            else:
                m = re.search(r"youtube\.com/(?:c|user)/([A-Za-z0-9_-]+)", ref)
                if m:
                    ref = m.group(1)

        if re.fullmatch(r"UC[A-Za-z0-9_-]{22}", ref):
            return ref

        try:
            if ref.startswith("@"):
                resp = requests.get(
                    CHANNELS_URL,
                    params={"key": self.api_key, "part": "id", "forHandle": ref},
                    timeout=REQUEST_TIMEOUT,
                )
                resp.raise_for_status()
                items = resp.json().get("items", [])
                if items:
                    return items[0]["id"]

            resp = requests.get(
                CHANNELS_URL,
                params={"key": self.api_key, "part": "id", "forUsername": ref.lstrip("@")},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])
            if items:
                return items[0]["id"]

            resp = requests.get(
                SEARCH_URL,
                params={"key": self.api_key, "part": "snippet", "type": "channel", "q": ref, "maxResults": 1},
                timeout=REQUEST_TIMEOUT,
            )
            resp.raise_for_status()
            items = resp.json().get("items", [])
            if items:
                return items[0]["snippet"]["channelId"]
        except requests.RequestException as e:
            logger.warning("YouTube channel resolution failed for %r: %s", channel_ref, e)
        return None

    def get_channel_recent_videos(self, channel_ref: str, max_results: int = 20) -> list:
        if not self.available:
            return []
        channel_id = self.resolve_channel_id(channel_ref)
        if not channel_id:
            return []
        params = {
            "key": self.api_key,
            "channelId": channel_id,
            "part": "snippet",
            "type": "video",
            "order": "date",
            "maxResults": max_results,
        }
        try:
            resp = requests.get(SEARCH_URL, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.warning("YouTube channel video listing failed: %s", e)
            return []
        items = resp.json().get("items", [])
        video_ids = [i["id"]["videoId"] for i in items if i.get("id", {}).get("videoId")]
        if not video_ids:
            return []
        return self._get_video_details(video_ids)
