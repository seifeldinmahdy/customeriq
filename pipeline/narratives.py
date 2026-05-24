"""LLM-generated segment narratives via Ollama Cloud API (not local Ollama)."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import duckdb
import pandas as pd
from dotenv import load_dotenv

from pipeline import SEGMENTS_JSON

logger = logging.getLogger(__name__)

PLACEHOLDER_NARRATIVE = {
    "description": (
        "Segment profile generated without LLM. Set OLLAMA_API_KEY in .env "
        "to enable AI-powered business narratives."
    ),
    "recommendations": [
        "Review segment RFM metrics and tailor retention campaigns.",
        "Monitor churn probability and prioritize high-value at-risk customers.",
        "Test personalized offers based on dominant geography and purchase patterns.",
    ],
}

PROMPT_TEMPLATE = """You are a senior e-commerce analytics consultant.

Given this customer segment profile from Brazilian e-commerce data, respond ONLY with valid JSON (no markdown):

{{
  "description": "<2 sentences describing this segment for executives>",
  "recommendations": ["<action 1>", "<action 2>", "<action 3>"]
}}

Segment profile:
- Name: {segment_name}
- Size: {size:,} customers
- Avg recency: {avg_recency_days:.0f} days since last order
- Avg frequency: {avg_frequency:.1f} orders
- Avg monetary: R$ {avg_monetary:.2f}
- Churn rate: {churn_rate:.1%}
- Revenue at risk: R$ {revenue_at_risk:,.2f}
- Top states: {top_states}
- Avg review score: {avg_review_score}
"""


def _parse_llm_json(text: str) -> dict[str, Any]:
    """Extract JSON object from LLM response."""
    text = text.strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        return json.loads(match.group())
    return json.loads(text)


OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
OLLAMA_CLOUD_DEFAULT_MODEL = "gpt-oss:120b"


def generate_narrative(profile: dict[str, Any], client: Any) -> dict[str, Any]:
    """Call Ollama Cloud API for one segment narrative."""
    prompt = PROMPT_TEMPLATE.format(
        segment_name=profile.get("segment_name", "Unknown"),
        size=profile.get("size", 0),
        avg_recency_days=profile.get("avg_recency_days", 0),
        avg_frequency=profile.get("avg_frequency", 0),
        avg_monetary=profile.get("avg_monetary", 0),
        churn_rate=profile.get("churn_rate", 0),
        revenue_at_risk=profile.get("revenue_at_risk", 0),
        top_states=", ".join(profile.get("top_states", [])[:3]),
        avg_review_score=profile.get("avg_review_score", "N/A"),
    )
    model = os.getenv("OLLAMA_MODEL", OLLAMA_CLOUD_DEFAULT_MODEL)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.4,
    )
    content = response.choices[0].message.content or ""
    return _parse_llm_json(content)


def enrich_profiles_with_churn(
    conn: duckdb.DuckDBPyConnection,
    profiles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge churn stats and review scores into segment profiles."""
    churn_stats = conn.execute(
        """
        SELECT
            segment_name,
            cluster_id,
            AVG(is_churned) AS churn_rate,
            SUM(monetary * churn_probability) AS revenue_at_risk
        FROM customer_segments
        GROUP BY segment_name, cluster_id
        """
    ).fetchdf()

    review_stats = conn.execute(
        """
        SELECT
            s.segment_name,
            s.cluster_id,
            AVG(m.avg_review_score) AS avg_review_score
        FROM customer_segments s
        JOIN master_orders m ON s.customer_unique_id = m.customer_unique_id
        GROUP BY s.segment_name, s.cluster_id
        """
    ).fetchdf()

    enriched: list[dict[str, Any]] = []
    for p in profiles:
        row = p.copy()
        match = churn_stats[
            (churn_stats["segment_name"] == p["segment_name"])
            & (churn_stats["cluster_id"] == p["cluster_id"])
        ]
        if len(match):
            row["churn_rate"] = float(match["churn_rate"].iloc[0])
            row["revenue_at_risk"] = float(match["revenue_at_risk"].iloc[0])
        else:
            row["churn_rate"] = 0.0
            row["revenue_at_risk"] = 0.0

        rev = review_stats[
            (review_stats["segment_name"] == p["segment_name"])
            & (review_stats["cluster_id"] == p["cluster_id"])
        ]
        row["avg_review_score"] = (
            float(rev["avg_review_score"].iloc[0]) if len(rev) else None
        )
        enriched.append(row)
    return enriched


def run_narratives(
    conn: duckdb.DuckDBPyConnection,
    profiles: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Enrich segment profiles with LLM narratives and save segments.json.

    Skips API calls if OLLAMA_API_KEY is not set.
    """
    load_dotenv()
    api_key = os.getenv("OLLAMA_API_KEY")

    if profiles is None and SEGMENTS_JSON.exists():
        with SEGMENTS_JSON.open() as f:
            profiles = json.load(f)
    if not profiles:
        logger.warning("No segment profiles to enrich")
        return []

    profiles = enrich_profiles_with_churn(conn, profiles)
    logger.info("Generating narratives for %s segments...", len(profiles))

    client = None
    if api_key and api_key != "your_key_here":
        try:
            from openai import OpenAI

            base_url = os.getenv("OLLAMA_BASE_URL", OLLAMA_CLOUD_BASE_URL)
            model = os.getenv("OLLAMA_MODEL", OLLAMA_CLOUD_DEFAULT_MODEL)
            logger.info(
                "Using Ollama Cloud at %s with model %s",
                base_url,
                model,
            )
            client = OpenAI(base_url=base_url, api_key=api_key)
        except Exception as exc:
            logger.warning("Could not initialize Ollama client: %s", exc)

    for profile in profiles:
        if client:
            try:
                narrative = generate_narrative(profile, client)
                profile["description"] = narrative.get("description", "")
                profile["recommendations"] = narrative.get("recommendations", [])
                logger.info("Narrative generated for %s", profile["segment_name"])
            except Exception as exc:
                logger.warning(
                    "LLM failed for %s: %s — using placeholder",
                    profile["segment_name"],
                    exc,
                )
                profile.update(PLACEHOLDER_NARRATIVE)
        else:
            profile.update(PLACEHOLDER_NARRATIVE)
            logger.info("Skipping LLM for %s (no API key)", profile["segment_name"])

    SEGMENTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with SEGMENTS_JSON.open("w") as f:
        json.dump(profiles, f, indent=2)

    print("\n--- Segment narratives saved ---")
    for p in profiles:
        print(f"  {p['segment_name']}: {p.get('description', '')[:80]}...")

    return profiles
