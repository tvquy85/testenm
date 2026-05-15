from __future__ import annotations

import re
from typing import Any

from cfflow.data.technical import (
    adx_state,
    macd_state,
    normalize_technical_raw,
    relation_state,
    rsi_state,
    trend_state,
    volume_state,
)


def _claims_overbought(text: str) -> bool:
    if "overbought" not in text:
        return False
    softened = (
        "approaching overbought",
        "approaching-overbought",
        "near overbought",
        "close to overbought",
        "almost overbought",
        "not yet overbought",
    )
    return not any(phrase in text for phrase in softened)


def _claims_oversold(text: str) -> bool:
    if "oversold" not in text:
        return False
    softened = (
        "approaching oversold",
        "approaching-oversold",
        "near oversold",
        "close to oversold",
        "almost oversold",
        "not yet oversold",
    )
    return not any(phrase in text for phrase in softened)


def _overconfident_reversal_claim(text: str) -> bool:
    return bool(
        re.search(r"\bmust\b.{0,40}\b(reverse|fall|drop|decline|rebound|rise|rally)\b", text)
        or re.search(r"\b(will definitely|guaranteed|certainly|sure to|always)\b.{0,50}\b(reverse|fall|drop|decline|rebound|rise|rally)\b", text)
        or re.search(r"\b(reverse|fall|drop|decline|rebound|rise|rally)\b.{0,30}\b(sharply|guaranteed|certainly)\b", text)
    )


def _has_any_technical(vals: dict[str, float | None]) -> bool:
    return any(value is not None for value in vals.values())


def _direction_for_action(action: str) -> str:
    return "bullish" if str(action).strip().lower() == "positive" else "bearish"


def _opposite_direction(direction: str) -> str:
    return "bearish" if direction == "bullish" else "bullish"


def technical_evidence_stance(technical_raw: dict[str, Any]) -> dict[str, Any]:
    """Summarize technical evidence direction without treating it as a label oracle."""

    vals = normalize_technical_raw(technical_raw)
    components: list[dict[str, Any]] = []

    def add(component: str, stance: str, weight: float, reason: str) -> None:
        components.append({"component": component, "stance": stance, "weight": weight, "reason": reason})

    macd_status = macd_state(vals.get("macd_hist"), macd=vals.get("macd"), signal=vals.get("macd_signal"))
    if macd_status == "bullish":
        add("macd", "bullish", 1.0, "macd_bullish")
    elif macd_status == "bearish":
        add("macd", "bearish", 1.0, "macd_bearish")

    price_vs_sma20 = relation_state(vals.get("close"), vals.get("sma_20"))
    ema5_vs_ema20 = relation_state(vals.get("ema_5"), vals.get("ema_20"))
    trend_status = trend_state(price_vs_sma20, ema5_vs_ema20)
    if trend_status == "constructive":
        add("trend", "bullish", 1.0, "trend_constructive")
    elif trend_status == "weak":
        add("trend", "bearish", 1.0, "trend_weak")

    rsi_status = rsi_state(vals.get("rsi_14"))
    if rsi_status in {"neutral-high", "approaching-overbought"}:
        add("rsi", "bullish", 0.5, f"rsi_{rsi_status}")
    elif rsi_status in {"neutral-low", "approaching-oversold"}:
        add("rsi", "bearish", 0.5, f"rsi_{rsi_status}")
    elif rsi_status in {"overbought", "extreme-overbought"}:
        add("rsi", "bullish", 0.25, f"rsi_{rsi_status}_stretched")
    elif rsi_status in {"oversold", "extreme-oversold"}:
        add("rsi", "bearish", 0.25, f"rsi_{rsi_status}_stretched")

    score = 0.0
    total_weight = 0.0
    for component in components:
        weight = float(component["weight"])
        total_weight += abs(weight)
        score += weight if component["stance"] == "bullish" else -weight

    if not components:
        stance = "unknown"
    elif abs(score) < 1.0:
        stance = "mixed"
    else:
        stance = "bullish" if score > 0 else "bearish"

    confidence = 0.0 if total_weight <= 0 else min(1.0, abs(score) / total_weight)
    return {
        "stance": stance,
        "confidence": confidence,
        "score": score,
        "components": components,
        "rule": "technical_evidence_stance_v1_label_free",
    }


def _claims_bullish_macd(text: str) -> bool:
    return bool(
        re.search(r"\bmacd\b.{0,60}\b(bullish|positive|above|cross(?:es|ed|ing)? above|upward)\b", text)
        or re.search(r"\b(bullish|positive)\b.{0,30}\bmacd\b", text)
        or "positive momentum" in text
    )


def _claims_bearish_macd(text: str) -> bool:
    return bool(
        re.search(r"\bmacd\b.{0,60}\b(bearish|negative|below|cross(?:es|ed|ing)? below|downward)\b", text)
        or re.search(r"\b(bearish|negative)\b.{0,30}\bmacd\b", text)
        or "negative momentum" in text
    )


def _claims_price_above_trend(text: str) -> bool:
    return bool(
        re.search(r"\b(price|stock|close)\b.{0,30}\babove\b.{0,20}\b(sma|moving average|trend)\b", text)
        or re.search(r"\babove\b.{0,20}\b(sma20|sma 20|20-day sma|moving average)\b", text)
    )


def _claims_price_below_trend(text: str) -> bool:
    return bool(
        re.search(r"\b(price|stock|close)\b.{0,30}\bbelow\b.{0,20}\b(sma|moving average|trend)\b", text)
        or re.search(r"\bbelow\b.{0,20}\b(sma20|sma 20|20-day sma|moving average)\b", text)
    )


def _claims_ema_above(text: str) -> bool:
    return bool(re.search(r"\bema\s*5\b.{0,25}\babove\b.{0,25}\bema\s*20\b", text) or "ema5 above ema20" in text)


def _claims_ema_below(text: str) -> bool:
    return bool(re.search(r"\bema\s*5\b.{0,25}\bbelow\b.{0,25}\bema\s*20\b", text) or "ema5 below ema20" in text)


def _claims_high_volume(text: str) -> bool:
    if re.search(r"\b(high|elevated|above-normal|unusually high|strong)\b.{0,30}\b(short sale|short|option|options|call|put)\b.{0,20}\bvolume\b", text):
        return False
    return bool(
        re.search(r"\b(high|elevated|above-normal|unusually high|strong)\b.{0,25}\b(volume|trading volume|market volume|volume z-score|volume_zscore|participation|trading activity|volume conditions)\b", text)
        or re.search(r"\bvolume\b.{0,25}\b(high|elevated|above-normal|unusually high|strong)\b", text)
    )


def _claims_low_volume(text: str) -> bool:
    if re.search(r"\b(low|weak|below-normal|thin)\b.{0,30}\b(short sale|short|option|options|call|put)\b.{0,20}\bvolume\b", text):
        return False
    return bool(
        re.search(r"\b(low|weak|below-normal|thin)\b.{0,25}\b(volume|trading volume|market volume|volume z-score|volume_zscore|participation|trading activity|volume conditions)\b", text)
        or re.search(r"\bvolume\b.{0,25}\b(low|weak|below-normal|thin)\b", text)
    )


_TECHNICAL_TERMS_RE = re.compile(
    r"\b(rsi|macd|adx|sma|ema|moving average|technical|indicator|trend|momentum|volume|obv|overbought|oversold)\b"
)
_SUPPORT_TERMS_RE = re.compile(
    r"\b(support(?:s|ed|ing)?|confirm(?:s|ed|ing)?|reinforc(?:e|es|ed|ing)|point(?:s|ed|ing)? to|suggest(?:s|ed|ing)?|indicat(?:e|es|ed|ing)?|evidence for|driver|because)\b"
)
_WEAKENING_TERMS_RE = re.compile(
    r"\b(weaken(?:s|ed|ing)?|weigh(?:s|ed|ing)? against|does not support|do not support|undercut(?:s)?|contradict(?:s|ed|ing)?|mixed|caution|caveat|limits?|limited|offset(?:s|ting)?|despite|although|however)\b|not independent proof|not override|secondary context"
)
_POSITIVE_TERMS_RE = re.compile(r"\b(positive|upside|bullish|rally|rebound|rise|rising|uptrend|higher|growth|gain)\b")
_NEGATIVE_TERMS_RE = re.compile(r"\b(negative|downside|bearish|drop|fall|falling|decline|downtrend|lower|weakness|loss)\b")


def explanation_uses_technical_evidence(explanation: str) -> bool:
    return bool(_TECHNICAL_TERMS_RE.search((explanation or "").lower()))


def _acknowledges_technical_weakening(text: str) -> bool:
    return bool(_TECHNICAL_TERMS_RE.search(text) and _WEAKENING_TERMS_RE.search(text))


def _direction_terms_for_action(action: str) -> re.Pattern[str]:
    return _POSITIVE_TERMS_RE if str(action).strip().lower() == "positive" else _NEGATIVE_TERMS_RE


def _uses_technical_as_action_support(text: str, action: str, evidence_focus: str | None) -> bool:
    if not _TECHNICAL_TERMS_RE.search(text):
        return False
    if _acknowledges_technical_weakening(text):
        return False
    action_terms = _direction_terms_for_action(action)
    if evidence_focus == "technical":
        return True
    return bool(
        _SUPPORT_TERMS_RE.search(text)
        and action_terms.search(text)
        and (
            re.search(r"\btechnical\b.{0,80}\b(evidence|context|indicator|signal)", text)
            or re.search(r"\b(rsi|macd|adx|trend|momentum|volume|sma|ema)\b.{0,100}\b(support|suggest|indicate|confirm|reinforce|evidence|because)", text)
            or re.search(r"\b(support|suggest|indicate|confirm|reinforce|evidence|because)\b.{0,100}\b(rsi|macd|adx|trend|momentum|volume|sma|ema)", text)
        )
    )


def support_action_mismatch_reasons(
    explanation: str,
    technical_raw: dict[str, Any],
    candidate_action: str,
    evidence_focus: str | None = None,
) -> list[str]:
    text = (explanation or "").lower()
    stance = technical_evidence_stance(technical_raw)
    technical_stance = str(stance["stance"])
    if technical_stance in {"mixed", "unknown"}:
        return []
    if not _uses_technical_as_action_support(text, candidate_action, evidence_focus):
        return []

    action_direction = _direction_for_action(candidate_action)
    if technical_stance == action_direction:
        return []

    reasons = [f"technical_{technical_stance}_used_to_support_{candidate_action.lower()}_action"]
    for component in stance["components"]:
        if component["stance"] == technical_stance:
            reasons.append(f"{component['reason']}_used_to_support_{candidate_action.lower()}_action")
    return reasons


def support_action_mismatch_count(
    explanation: str,
    technical_raw: dict[str, Any],
    candidate_action: str,
    evidence_focus: str | None = None,
) -> int:
    return len(support_action_mismatch_reasons(explanation, technical_raw, candidate_action, evidence_focus))


def technical_stance_agrees_with_action(technical_raw: dict[str, Any], candidate_action: str) -> float:
    stance = str(technical_evidence_stance(technical_raw)["stance"])
    if stance in {"mixed", "unknown"}:
        return 0.5
    return 1.0 if stance == _direction_for_action(candidate_action) else 0.0


def contradiction_reasons(explanation: str, technical_raw: dict[str, Any]) -> list[str]:
    text = (explanation or "").lower()
    vals = normalize_technical_raw(technical_raw)
    reasons: list[str] = []
    rsi = vals.get("rsi_14")
    hist = vals.get("macd_hist")
    macd = vals.get("macd")
    signal = vals.get("macd_signal")
    adx = vals.get("adx_14")
    close = vals.get("close")
    sma20 = vals.get("sma_20")
    ema5 = vals.get("ema_5")
    ema20 = vals.get("ema_20")
    volume_z = vals.get("volume_zscore")
    obv = vals.get("obv")

    if _claims_oversold(text) and rsi is not None and rsi >= 30:
        reasons.append("rsi_oversold_claim_above_30")
    if _claims_overbought(text) and rsi is not None and rsi < 70:
        reasons.append("rsi_overbought_claim_below_70")
    if _overconfident_reversal_claim(text) and _has_any_technical(vals):
        reasons.append("overconfident_directional_claim_from_technical_evidence")

    macd_status = macd_state(hist, macd=macd, signal=signal)
    if _claims_bullish_macd(text) and macd_status in {"bearish", "mixed", "neutral"}:
        reasons.append("macd_bullish_claim_without_bullish_signal")
    if _claims_bearish_macd(text) and macd_status in {"bullish", "mixed", "neutral"}:
        reasons.append("macd_bearish_claim_without_bearish_signal")

    adx_status = adx_state(adx)
    if "strong trend" in text and adx_status in {"no/weak trend", "developing/unclear trend"}:
        reasons.append("adx_strong_trend_claim_without_strength")
    if re.search(r"\b(no|weak|unclear)\b.{0,20}\btrend\b", text) and adx_status == "strong trend":
        reasons.append("adx_weak_trend_claim_when_strong")
    if re.search(r"\badx\b.{0,50}\b(uptrend|downtrend|bullish|bearish)\b", text) and adx is not None:
        reasons.append("adx_direction_claim_without_dmi")

    price_vs_sma20 = relation_state(close, sma20)
    ema5_vs_ema20 = relation_state(ema5, ema20)
    trend_status = trend_state(price_vs_sma20, ema5_vs_ema20)
    if _claims_price_above_trend(text) and price_vs_sma20 == "below":
        reasons.append("price_above_sma_claim_when_below")
    if _claims_price_below_trend(text) and price_vs_sma20 == "above":
        reasons.append("price_below_sma_claim_when_above")
    if _claims_ema_above(text) and ema5_vs_ema20 == "below":
        reasons.append("ema5_above_ema20_claim_when_below")
    if _claims_ema_below(text) and ema5_vs_ema20 == "above":
        reasons.append("ema5_below_ema20_claim_when_above")
    if (
        (
            re.search(r"\btrend(?: evidence| state| signal| context)?\b.{0,35}\b(constructive|bullish|positive)\b", text)
            or re.search(r"\bconstructive\b.{0,20}\btrend\b", text)
        )
        and trend_status == "weak"
    ):
        reasons.append("constructive_trend_claim_when_weak")
    if (
        (
            re.search(r"\btrend(?: evidence| state| signal| context)?\b.{0,35}\b(weak|negative|bearish)\b", text)
            or re.search(r"\bweak\b.{0,20}\btrend\b", text)
        )
        and trend_status == "constructive"
    ):
        reasons.append("weak_trend_claim_when_constructive")

    volume_status = volume_state(volume_z)
    if _claims_high_volume(text) and volume_status not in {"above-normal", "unusually-high", "unknown"}:
        reasons.append("high_volume_claim_without_high_volume")
    if _claims_low_volume(text) and volume_status not in {"below-normal", "unknown"}:
        reasons.append("low_volume_claim_without_low_volume")
    if re.search(r"\bvolume\b.{0,40}\b(guarantees|proves|confirms)\b.{0,30}\b(upside|downside|rally|drop|fall|rise)\b", text):
        reasons.append("volume_direction_overclaim")

    if obv is not None and re.search(r"\bobv\b.{0,50}\b(bullish|bearish|uptrend|downtrend|rally|drop)\b", text):
        reasons.append("obv_level_direction_claim_without_slope")
    return reasons


def contradiction_count(explanation: str, technical_raw: dict[str, Any]) -> int:
    return len(contradiction_reasons(explanation, technical_raw))


def contradiction_penalty(explanation: str, technical_raw: dict[str, Any]) -> float:
    return float(contradiction_count(explanation, technical_raw))
