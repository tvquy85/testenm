from __future__ import annotations

import re
from typing import Any


EVIDENCE_FILTER_VERSION = "evidence_quality_firewall_v1"
EVIDENCE_TIERS = {
    "high_relevance",
    "usable_with_caution",
    "weak_or_ambiguous",
    "invalid_for_direction",
}

_CASHTAG_RE = re.compile(r"\$([A-Za-z][A-Za-z0-9.]{0,20})")
_RT_RE = re.compile(r"^\s*(?:\d{4}-\d{2}-\d{2}\s*-\s*)?RT\s+@", re.IGNORECASE)
_CRYPTO_AMBIGUITY_RE = re.compile(
    r"\$[A-Za-z]{1,8}official\b|\b(airdrop|token|crypto|defi|web3|blockchain|nft)\b",
    re.IGNORECASE,
)
_PROMO_RE = re.compile(
    r"\b(discord|telegram|chat\s*room|chatroom|free\s+trial|premium|subscribe|"
    r"alerts?|signals?|make\s+\$\d+|profit[s]? guaranteed|join us)\b",
    re.IGNORECASE,
)
_OPTIONS_RE = re.compile(
    r"\b(unusual options?|options? alert|call sweep|put sweep|sweep|"
    r"buy flow|sell flow|short sale|dark pool)\b",
    re.IGNORECASE,
)
_WATCHLIST_RE = re.compile(
    r"\b(watchlist|top\s+\d+|most active|trending stocks?|stock[s]? to watch|"
    r"scanner|screen(?:er)?|momentum list)\b",
    re.IGNORECASE,
)
_GENERIC_REPORT_RE = re.compile(r"\b(buy/sell report|trading report|stock report|daily report)\b", re.IGNORECASE)
_BROAD_SECTOR_RE = re.compile(r"\b(sector|market-wide|macro|oil stocks|tech stocks|industrials)\b", re.IGNORECASE)
_RUMOR_RE = re.compile(r"\b(rumou?r|unconfirmed|hearing|chatter)\b", re.IGNORECASE)

_ANALYST_RE = re.compile(
    r"\b(upgrade[sd]?|downgrade[sd]?|initiated|maintains?|reiterates?|"
    r"price target|PT\s*(?:raised|cut|lowered)|raised.*target|cut.*target)\b",
    re.IGNORECASE,
)
_COMPANY_EVENT_RE = re.compile(
    r"\b(earnings|guidance|revenue|sales|margin|profit|loss|EPS|acquire[sd]?|"
    r"acquisition|merger|dividend|buyback|regulatory|FDA|SEC|lawsuit|"
    r"settlement|director|insider|purchase[sd]?|bought|sold|contract|deal)\b",
    re.IGNORECASE,
)

_POSITIVE_RE = re.compile(
    r"\b(upgrade[sd]?|raise[sd]?|raised|beat[s]?|strong|growth|improv(?:e|ed|es|ing)|"
    r"bullish|outperform|buy\b|positive|higher|record|surge[sd]?|jump[sd]?|"
    r"purchase[sd]?|bought|insider buy|director purchase|acquire[sd]?)\b",
    re.IGNORECASE,
)
_NEGATIVE_RE = re.compile(
    r"\b(downgrade[sd]?|cut[s]?|lower(?:ed|s)?|miss(?:ed|es)?|weak|warning|warns?|"
    r"bearish|sell\b|negative|loss|decline[sd]?|drop[s]?|fall[s]?|fell|"
    r"plunge[sd]?|pressure|lawsuit|investigation|short sale|sold)\b",
    re.IGNORECASE,
)
_DIRECTOR_PURCHASE_RE = re.compile(
    r"\b(director|insider|officer)\b.{0,80}\b(purchase[sd]?|buy|bought|acquire[sd]?)\b|"
    r"\b(purchase[sd]?|bought|acquire[sd]?)\b.{0,80}\b(director|insider|officer)\b",
    re.IGNORECASE,
)


def mentioned_tickers(text: Any) -> list[str]:
    seen: list[str] = []
    for tag in _CASHTAG_RE.findall(str(text or "")):
        normalized = tag.upper()
        if normalized not in seen:
            seen.append(normalized)
    return seen


def _target_match(ticker: str, text: str, tags: list[str]) -> bool:
    ticker = str(ticker or "").upper().strip()
    if not ticker:
        return False
    if ticker in tags:
        return True
    if len(ticker) >= 3 and re.search(rf"\b{re.escape(ticker)}\b", text, re.IGNORECASE):
        return True
    return False


def _source_type(text: str) -> str:
    if _PROMO_RE.search(text):
        return "promo_or_chatroom"
    if _OPTIONS_RE.search(text):
        return "options_or_flow_alert"
    if _WATCHLIST_RE.search(text):
        return "watchlist_or_scanner"
    if _ANALYST_RE.search(text):
        return "analyst_action"
    if _DIRECTOR_PURCHASE_RE.search(text):
        return "insider_transaction"
    if _COMPANY_EVENT_RE.search(text):
        return "company_news"
    if _RT_RE.search(text):
        return "retweet"
    return "social_text"


def _polarity(text: str) -> tuple[str, float, list[str]]:
    reasons: list[str] = []
    pos = bool(_POSITIVE_RE.search(text))
    neg = bool(_NEGATIVE_RE.search(text))
    if _DIRECTOR_PURCHASE_RE.search(text):
        reasons.append("insider_or_director_purchase_is_positive_or_cautionary")
        if not neg:
            return "positive", 0.60, reasons
    if pos:
        reasons.append("positive_financial_language")
    if neg:
        reasons.append("negative_financial_language")
    if pos and neg:
        return "mixed", 0.45, reasons
    if pos:
        return "positive", 0.55, reasons
    if neg:
        return "negative", 0.55, reasons
    return "unknown", 0.0, reasons


def score_text_fact(ticker: str, fact: Any, fact_id: str | None = None) -> dict[str, Any]:
    text = str(fact or "").strip()
    tags = mentioned_tickers(text)
    target_match = _target_match(ticker, text, tags)
    noise_tags: list[str] = []
    if tags and not target_match:
        noise_tags.append("target_ticker_absent_with_other_cashtags")
    elif not target_match:
        noise_tags.append("target_ticker_not_explicit")
    if _CRYPTO_AMBIGUITY_RE.search(text):
        noise_tags.append("crypto_or_ticker_ambiguity")
    if _PROMO_RE.search(text):
        noise_tags.append("chatroom_or_promo")
    if _OPTIONS_RE.search(text):
        noise_tags.append("options_or_flow_alert")
    if _RT_RE.search(text):
        noise_tags.append("retweet")
    if len(tags) >= 5 or _WATCHLIST_RE.search(text):
        noise_tags.append("multi_ticker_watchlist")
    if _GENERIC_REPORT_RE.search(text):
        noise_tags.append("generic_buy_sell_report")
    if _BROAD_SECTOR_RE.search(text):
        noise_tags.append("broad_sector_or_macro")
    if _RUMOR_RE.search(text):
        noise_tags.append("unconfirmed_rumor")

    source_type = _source_type(text)
    polarity, polarity_confidence, polarity_reasons = _polarity(text)
    material = bool(_ANALYST_RE.search(text) or _COMPANY_EVENT_RE.search(text))

    invalid_reasons = {
        "crypto_or_ticker_ambiguity",
        "chatroom_or_promo",
    }
    if "target_ticker_absent_with_other_cashtags" in noise_tags:
        invalid_reasons.add("target_ticker_absent_with_other_cashtags")
    if "options_or_flow_alert" in noise_tags and not material:
        invalid_reasons.add("options_or_flow_alert")
    if "retweet" in noise_tags and "unconfirmed_rumor" in noise_tags:
        invalid_reasons.add("retweet_only_rumor")

    if any(reason in noise_tags for reason in invalid_reasons):
        tier = "invalid_for_direction"
    elif any(tag in noise_tags for tag in {"multi_ticker_watchlist", "generic_buy_sell_report", "broad_sector_or_macro", "unconfirmed_rumor"}):
        tier = "weak_or_ambiguous"
    elif target_match and material and polarity_confidence >= 0.50:
        tier = "high_relevance"
    elif target_match and (material or polarity_confidence >= 0.45):
        tier = "usable_with_caution"
    else:
        tier = "weak_or_ambiguous"

    relevance_score = 0.0
    if target_match:
        relevance_score += 0.45
    if material:
        relevance_score += 0.30
    if polarity_confidence > 0:
        relevance_score += min(0.20, polarity_confidence * 0.25)
    if tier == "high_relevance":
        relevance_score += 0.15
    if tier == "invalid_for_direction":
        relevance_score = min(relevance_score, 0.10)
    elif tier == "weak_or_ambiguous":
        relevance_score = min(relevance_score, 0.45)
    relevance_score = round(max(0.0, min(1.0, relevance_score)), 4)

    usable_for_direction = tier in {"high_relevance", "usable_with_caution"} and polarity != "unknown"
    return {
        "fact_id": fact_id or "",
        "raw_text": text,
        "target_ticker_match": target_match,
        "mentioned_tickers": tags,
        "noise_tags": sorted(set(noise_tags)),
        "source_type": source_type,
        "relevance_score": relevance_score,
        "polarity_hint": polarity,
        "polarity_confidence": round(float(polarity_confidence), 4),
        "polarity_reasons": polarity_reasons,
        "evidence_tier": tier,
        "usable_for_direction": usable_for_direction,
        "filter_version": EVIDENCE_FILTER_VERSION,
    }


def score_text_facts(ticker: str, facts: list[Any]) -> list[dict[str, Any]]:
    return [score_text_fact(ticker, fact, f"text_fact_{idx}") for idx, fact in enumerate(facts or [])]


def select_facts_for_prompt(
    ticker: str,
    facts: list[str],
    *,
    include_tiers: set[str] | None = None,
    max_facts: int | None = None,
    include_weak_if_empty: bool = False,
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    all_quality = score_text_facts(ticker, facts)
    include_tiers = include_tiers or {"high_relevance", "usable_with_caution"}
    selected: list[tuple[str, dict[str, Any]]] = [
        (str(facts[idx]), quality)
        for idx, quality in enumerate(all_quality)
        if quality["evidence_tier"] in include_tiers
    ]
    if not selected and include_weak_if_empty:
        selected = [
            (str(facts[idx]), quality)
            for idx, quality in enumerate(all_quality)
            if quality["evidence_tier"] == "weak_or_ambiguous"
        ]
    selected = sorted(selected, key=lambda item: float(item[1].get("relevance_score", 0.0)), reverse=True)
    if max_facts:
        selected = selected[:max_facts]
    selected_facts = [item[0] for item in selected]
    selected_quality: list[dict[str, Any]] = []
    for idx, (_fact, quality) in enumerate(selected):
        selected_quality.append({**quality, "fact_id": f"text_fact_{idx}"})
    return selected_facts, selected_quality, all_quality


def build_evidence_auditor_prompt(
    *,
    target_ticker: str,
    target_company: str | None,
    fact: str,
    technical_card: str = "",
) -> str:
    company = target_company or "unknown company name"
    return (
        "You are a local financial evidence auditor. Use only the provided fact and context. "
        "Do not infer any hidden outcome outside the provided fact.\n\n"
        f"Target ticker: {target_ticker}\n"
        f"Target company: {company}\n"
        f"Candidate fact: {fact}\n"
        f"Technical context summary: {technical_card[:1200]}\n\n"
        "Return only JSON with keys: is_about_target, is_financially_material, polarity, "
        "confidence, reason, usable_for_direction."
    )
