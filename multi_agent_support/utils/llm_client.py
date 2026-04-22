"""
utils/llm_client.py
-------------------
Google Gemma API client using the NEW google-genai SDK.

Setup:
    1. pip install google-genai
    2. Get free API key: https://aistudio.google.com/apikey
    3. Replace YOUR_GEMINI_API_KEY_HERE below with your actual key
"""

import json
import logging
from typing import Optional

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# ── Your API key here ──────────────────────────────────────────────────────────
GEMINI_API_KEY = "AIzaSyADuzhXag8Qu92heQyEPhkS4DXLYZXFN24"   # ← paste your key here
DEFAULT_MODEL  = "gemma-3-27b-it"              # free on Google AI Studio

# Create the client once
client = genai.Client(api_key=GEMINI_API_KEY)


class GemmaAPIClient:
    """
    Gemma API client using the new google-genai SDK.
    Drop-in replacement — same methods: generate(), generate_json(), chat()
    """

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model_name = model
        logger.info(f"Gemma client ready — model: {model}")

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.1,
        max_retries: int = 3,
    ) -> str:
        """Generate a text response from Gemma."""

        # Build contents list
        contents = []
        if system_prompt:
            contents.append(f"System: {system_prompt}\n\n")
        contents.append(prompt)
        full_prompt = "".join(contents)

        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        max_output_tokens=1024,
                    ),
                )
                return response.text.strip()

            except Exception as e:
                logger.warning(f"Gemma API attempt {attempt + 1}/{max_retries} failed: {e}")
                if attempt == max_retries - 1:
                    raise
        return ""

    def generate_json(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        fallback: Optional[dict] = None,
    ) -> dict:
        """Generate a response expected to be valid JSON."""
        json_system = (
            (system_prompt or "")
            + "\nIMPORTANT: Respond ONLY with valid JSON. No markdown, no explanation."
        )

        raw = self.generate(prompt, system_prompt=json_system, temperature=0.0)

        # Strip markdown code fences if model adds them
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines = cleaned.split("\n")
            cleaned = "\n".join(
                lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            )

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse failed: {e}\nRaw: {raw[:200]}")
            return fallback or {}

    def chat(
        self,
        messages: list[dict],
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
    ) -> str:
        """Multi-turn chat using conversation history."""
        parts = []
        if system_prompt:
            parts.append(f"System: {system_prompt}")
        for msg in messages:
            role = "User" if msg["role"] == "user" else "Assistant"
            parts.append(f"{role}: {msg['content']}")

        full_prompt = "\n".join(parts)

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=1024,
                ),
            )
            return response.text.strip()
        except Exception as e:
            logger.error(f"Gemma chat failed: {e}")
            raise


# ── Singleton ─────────────────────────────────────────────────────────────────
_client: Optional[GemmaAPIClient] = None


def get_llm_client() -> GemmaAPIClient:
    """Return or create the shared Gemma client singleton."""
    global _client
    if _client is None:
        _client = GemmaAPIClient()
    return _client