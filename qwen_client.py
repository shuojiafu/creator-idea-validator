"""Client for Alibaba Cloud Model Studio (Qwen) via the OpenAI-compatible API.

This is the ONLY LLM used at runtime. It never falls back to another provider.

Configuration (see .env.example):
  DASHSCOPE_API_KEY    - Model Studio / DashScope API key (required)
  ALIBABA_WORKSPACE_ID - workspace id, used to build the base URL
  ALIBABA_REGION       - region for the workspace URL (default: ap-southeast-1;
                         Model Studio accounts provisioned under other regions,
                         e.g. us-east-1, must set this to match)
  ALIBABA_BASE_URL     - overrides the constructed base URL entirely if set
  QWEN_MODEL           - defaults to qwen3.7-plus

Note: Alibaba's OpenAI-compatible endpoint currently documents the Chat
Completions API (with `enable_search` for built-in web search), which is
what this client uses. Swap in the Responses API here if/when it becomes
available for the compatible-mode endpoint.
"""
import json
import logging
import os
import re

from openai import APIError, OpenAI, RateLimitError

logger = logging.getLogger(__name__)


class QwenConfigError(Exception):
    """Raised when Alibaba/Qwen credentials are missing/invalid or a call fails."""


def _try_parse_json(text):
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None


class QwenClient:
    def __init__(self):
        api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            raise QwenConfigError(
                "DASHSCOPE_API_KEY is not set. Add your Alibaba Cloud Model Studio API key "
                "to a .env file (see .env.example)."
            )

        base_url = os.environ.get("ALIBABA_BASE_URL", "").strip()
        if not base_url:
            workspace_id = os.environ.get("ALIBABA_WORKSPACE_ID", "").strip()
            if not workspace_id:
                raise QwenConfigError(
                    "Set ALIBABA_WORKSPACE_ID (your Model Studio workspace id) or "
                    "provide ALIBABA_BASE_URL directly in your .env file."
                )
            region = os.environ.get("ALIBABA_REGION", "ap-southeast-1").strip() or "ap-southeast-1"
            base_url = f"https://{workspace_id}.{region}.maas.aliyuncs.com/compatible-mode/v1"

        self.model = os.environ.get("QWEN_MODEL", "qwen3.7-plus").strip() or "qwen3.7-plus"
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def _chat(self, messages, enable_search=False, temperature=0.4):
        try:
            kwargs = {}
            if enable_search:
                kwargs["extra_body"] = {"enable_search": True}
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                **kwargs,
            )
            return response.choices[0].message.content
        except RateLimitError as e:
            raise QwenConfigError(
                "Alibaba/Qwen rate limit reached. Wait a moment and try again."
            ) from e
        except APIError as e:
            raise QwenConfigError(f"Alibaba/Qwen API error: {e}") from e

    def _chat_json(self, system_prompt: str, user_prompt: str, enable_search: bool = False) -> dict:
        messages = [
            {
                "role": "system",
                "content": system_prompt + "\nRespond with ONLY valid JSON. No markdown, no commentary.",
            },
            {"role": "user", "content": user_prompt},
        ]
        raw = self._chat(messages, enable_search=enable_search)
        parsed = _try_parse_json(raw)
        if parsed is not None:
            return parsed

        messages.append({"role": "assistant", "content": raw or ""})
        messages.append({
            "role": "user",
            "content": (
                "Your previous response was not valid JSON. Respond again with ONLY a single "
                "valid JSON object - no markdown fences, no explanation."
            ),
        })
        raw_retry = self._chat(messages, enable_search=enable_search)
        parsed_retry = _try_parse_json(raw_retry)
        if parsed_retry is not None:
            return parsed_retry

        raise QwenConfigError("Qwen did not return valid JSON after a retry. Please try again.")

    def understand_idea(self, idea: str, platform: str = "", niche: str = "") -> dict:
        system = (
            "You are a content strategy assistant for social media creators. You break down "
            "a raw content idea into structured concepts so it can be researched on YouTube."
        )
        context_lines = []
        if platform:
            context_lines.append(f"Target platform: {platform}")
        if niche:
            context_lines.append(f"Target audience/niche: {niche}")
        context = ("\n".join(context_lines) + "\n") if context_lines else ""

        user = f"""{context}Content idea: "{idea}"

Return a JSON object with exactly these keys:
{{
  "core_concept": "one sentence summary of the idea",
  "topics": ["3 to 6 underlying topics/themes"],
  "format": "short label for the video format (e.g. challenge, experiment, vlog, tutorial)",
  "target_audience": "likely target audience",
  "search_queries": ["3 to 5 short YouTube search queries that would surface comparable EXISTING videos - identify the underlying concept, do NOT just repeat the original sentence"],
  "distinctive_elements": ["elements that make this specific idea distinctive"]
}}"""
        return self._chat_json(system, user)

    def web_search_signals(self, idea: str, topics: list) -> dict:
        system = (
            "You are a research assistant with access to live web search. Find current, real "
            "online discussion related to a content idea."
        )
        topics_str = ", ".join(topics) if topics else "N/A"
        user = f"""Content idea: "{idea}"
Related topics: {topics_str}

Use web search to find current evidence about this topic online: recent news, discussion, adjacent
trending concepts, or relevant cultural events/trends.

Return a JSON object with exactly this key:
{{
  "findings": [
    {{"finding": "short factual finding", "source": "source name or URL if known"}}
  ]
}}

Include 3 to 5 findings. If nothing current is found, return an empty list rather than inventing findings."""
        return self._chat_json(system, user, enable_search=True)

    def critique_idea(self, context: dict) -> dict:
        system = (
            "You are an expert YouTube content strategist. Give specific, evidence-based critique "
            "grounded in the data provided - never generic platitudes like 'AI is popular'."
        )
        user = f"""Here is everything known about a proposed content idea:

{json.dumps(context, indent=2, default=str)}

Return a JSON object with exactly these keys:
{{
  "strengths": ["specific strengths grounded in the evidence above"],
  "weaknesses": ["specific weaknesses grounded in the evidence above"],
  "saturation_risks": ["specific risks that the idea is too similar to existing content"],
  "opportunities": ["specific, concrete opportunities to differentiate"],
  "recommendation_summary": "2-3 sentence overall assessment",
  "novelty_score": 0,
  "novelty_reason": "1-2 sentences explaining novelty_score (0-100) by comparing this idea's specific angle to the comparable videos listed above"
}}

Reference actual formats/themes seen in the comparable videos when relevant."""
        return self._chat_json(system, user)

    def generate_variants(self, context: dict) -> dict:
        system = (
            "You are an expert YouTube content strategist who improves content ideas while "
            "preserving their core intent."
        )
        user = f"""Here is everything known about a proposed content idea and its evaluation:

{json.dumps(context, indent=2, default=str)}

Generate exactly 3 improved variants of the ORIGINAL idea. Each variant MUST preserve the basic
intent/premise of the original idea - do not replace it with an unrelated idea.

Return a JSON object with exactly this key:
{{
  "variants": [
    {{
      "title": "punchy video title",
      "concept": "1-2 sentence description",
      "why_better": "specific reason grounded in the evidence above",
      "hook": "suggested opening hook line",
      "novelty_angle": "what makes this specific variant distinctive vs comparable videos",
      "estimated_trend_score": 0
    }}
  ],
  "recommended_index": 0,
  "recommended_reason": "2-3 sentences explaining which variant is recommended and why"
}}

estimated_trend_score is a 0-100 ESTIMATE based on the existing evidence (not newly measured data)."""
        return self._chat_json(system, user)

    def creator_fit(self, idea: str, breakdown: dict, creator_summary: dict) -> dict:
        system = (
            "You are a YouTube channel strategist evaluating whether a proposed idea fits a "
            "specific creator's historical strengths."
        )
        user = f"""Proposed idea: "{idea}"
Idea breakdown: {json.dumps(breakdown, default=str)}

Creator's recent channel performance summary (up to last 20 videos):
{json.dumps(creator_summary, indent=2, default=str)}

Return a JSON object with exactly these keys:
{{
  "creator_fit_score": 0,
  "explanation": "1-3 sentences comparing the idea to what has historically worked for this creator",
  "reframed_idea": "a one-line reframing of the idea tailored to this creator's strengths"
}}"""
        return self._chat_json(system, user)
