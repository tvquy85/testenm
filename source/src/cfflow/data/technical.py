from __future__ import annotations

import math
from typing import Any


TECHNICAL_RULE_VERSION = "technical_rules_v3_source_backed"

TECHNICAL_RULE_SOURCES = {
    "rsi": "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/RSI",
    "macd": "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/macd",
    "sma": "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/sma",
    "ema": "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/ema",
    "volume": "https://www.fidelity.com/viewpoints/active-investor/stock-volume",
    "obv": "https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/obv",
    "data_snooping": "Sullivan, Timmermann, and White (1999), Data-Snooping, Technical Trading Rule Performance, and the Bootstrap",
}

_EPS = 1e-9


def to_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        if math.isnan(float(value)):
            return default
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return default
    try:
        value_f = float(text)
    except ValueError:
        return default
    return default if math.isnan(value_f) else value_f


def rsi_state(rsi: float | None) -> str:
    if rsi is None:
        return "unknown"
    if rsi <= 20:
        return "extreme-oversold"
    if rsi < 30:
        return "oversold"
    if rsi < 35:
        return "approaching-oversold"
    if rsi < 45:
        return "neutral-low"
    if rsi <= 55:
        return "neutral"
    if rsi < 65:
        return "neutral-high"
    if rsi < 70:
        return "approaching-overbought"
    if rsi < 80:
        return "overbought"
    return "extreme-overbought"


def _sign(value: float | None) -> int:
    if value is None or abs(value) <= _EPS:
        return 0
    return 1 if value > 0 else -1


def macd_state(hist: float | None, macd: float | None = None, signal: float | None = None) -> str:
    delta = None
    if macd is not None and signal is not None:
        delta = macd - signal
    if hist is not None and delta is not None and _sign(hist) and _sign(delta) and _sign(hist) != _sign(delta):
        return "mixed"

    basis = hist
    if basis is None:
        basis = delta
    if basis is None:
        basis = macd
    if basis is None:
        return "unknown"
    if basis > _EPS:
        return "bullish"
    if basis < -_EPS:
        return "bearish"
    return "neutral"


def adx_state(adx: float | None) -> str:
    if adx is None:
        return "unknown"
    if adx < 20:
        return "no/weak trend"
    if adx < 25:
        return "developing/unclear trend"
    return "strong trend"


def relation_state(left: float | None, right: float | None) -> str:
    if left is None or right is None:
        return "unknown"
    if left > right:
        return "above"
    if left < right:
        return "below"
    return "equal"


def trend_state(price_vs_sma20: str, ema5_vs_ema20: str) -> str:
    signals = [value for value in (price_vs_sma20, ema5_vs_ema20) if value in {"above", "below"}]
    if not signals:
        return "unknown"
    if all(value == "above" for value in signals):
        return "constructive"
    if all(value == "below" for value in signals):
        return "weak"
    return "mixed"


def volume_state(volume_zscore: float | None) -> str:
    if volume_zscore is None:
        return "unknown"
    if volume_zscore >= 2.0:
        return "unusually-high"
    if volume_zscore >= 1.0:
        return "above-normal"
    if volume_zscore <= -1.0:
        return "below-normal"
    return "normal"


def obv_state(obv: float | None) -> str:
    if obv is None:
        return "unknown"
    return "level-only-not-directional"


def normalize_technical_raw(raw: dict[str, Any]) -> dict[str, float | None]:
    aliases = {
        "rsi_14": ["rsi_14", "RSI", "RSI_14"],
        "macd": ["macd", "MACD"],
        "macd_signal": ["macd_signal", "MACD_SIGNAL"],
        "macd_hist": ["macd_hist", "MACD_HIST"],
        "sma_5": ["sma_5", "SMA_5"],
        "sma_20": ["sma_20", "SMA_20"],
        "ema_5": ["ema_5", "EMA_5"],
        "ema_10": ["ema_10", "EMA_10"],
        "ema_20": ["ema_20", "EMA_20"],
        "obv": ["obv", "OBV"],
        "adx_14": ["adx_14", "ADX"],
        "volume_zscore": ["volume_zscore", "VOLUME_ZSCORE"],
        "close": ["close", "Close"],
    }
    out: dict[str, float | None] = {}
    for canonical, keys in aliases.items():
        out[canonical] = None
        for key in keys:
            if key in raw:
                out[canonical] = to_float(raw.get(key))
                break
    return out


def build_technical_card(raw: dict[str, Any]) -> str:
    vals = normalize_technical_raw(raw)
    rsi = vals["rsi_14"]
    macd = vals["macd"]
    signal = vals["macd_signal"]
    hist = vals["macd_hist"]
    adx = vals["adx_14"]
    close = vals["close"]
    sma20 = vals["sma_20"]
    ema5 = vals["ema_5"]
    ema20 = vals["ema_20"]
    volume_z = vals["volume_zscore"]

    price_vs_sma20 = relation_state(close, sma20)
    ema5_vs_ema20 = relation_state(ema5, ema20)
    macd = vals["macd"]
    signal = vals["macd_signal"]
    macd_status = macd_state(hist, macd=macd, signal=signal)
    trend_status = trend_state(price_vs_sma20, ema5_vs_ema20)
    volume_status = volume_state(volume_z)
    obv_status = obv_state(vals["obv"])

    rsi_interp = {
        "extreme-oversold": "recent selling pressure is extremely stretched and requires confirmation",
        "oversold": "downward pressure may be stretched",
        "approaching-oversold": "downward momentum is elevated but not yet oversold",
        "neutral-low": "momentum is mildly weak",
        "neutral": "momentum is balanced",
        "neutral-high": "upward momentum is mildly elevated",
        "approaching-overbought": "upward momentum is elevated but not yet overbought",
        "overbought": "recent buying pressure is stretched; reversal is not guaranteed",
        "extreme-overbought": "recent buying pressure is extremely stretched and requires confirmation",
        "unknown": "RSI is unavailable",
    }[rsi_state(rsi)]
    macd_interp = {
        "bullish": "short-term momentum is positive",
        "bearish": "short-term momentum is negative",
        "neutral": "momentum is close to flat",
        "mixed": "MACD inputs disagree and should be treated cautiously",
        "unknown": "MACD is unavailable",
    }[macd_status]
    trend_interp = {
        "constructive": "price and moving-average evidence are constructive",
        "weak": "price and moving-average evidence are weak",
        "mixed": "price and moving-average evidence are mixed",
        "unknown": "trend relationship is unavailable",
    }[trend_status]
    adx_interp = {
        "strong trend": "ADX indicates trend strength, not direction by itself",
        "developing/unclear trend": "ADX indicates a developing or unclear trend",
        "no/weak trend": "ADX indicates little trend strength",
        "unknown": "ADX is unavailable",
    }[adx_state(adx)]
    volume_interp = {
        "unusually-high": "unusually high participation; direction still needs price confirmation",
        "above-normal": "above-normal participation; direction still needs price confirmation",
        "normal": "normal trading activity",
        "below-normal": "below-normal participation",
        "unknown": "volume z-score is unavailable",
    }[volume_status]
    obv_interp = {
        "level-only-not-directional": "OBV level alone is not directionally interpretable without slope/change",
        "unknown": "OBV is unavailable",
    }[obv_status]

    def fmt(value: float | None) -> str:
        return "NA" if value is None else f"{value:.4f}"

    return "\n".join(
        [
            "[TECHNICAL_EVIDENCE]",
            f"rule_version: {TECHNICAL_RULE_VERSION}",
            "RSI_14:",
            f"- value: {fmt(rsi)}",
            f"- state: {rsi_state(rsi)}",
            f"- interpretation: {rsi_interp}",
            "",
            "MACD:",
            f"- macd: {fmt(macd)}",
            f"- signal: {fmt(signal)}",
            f"- histogram: {fmt(hist)}",
            f"- state: {macd_status}",
            f"- interpretation: {macd_interp}",
            "",
            "Trend:",
            f"- price_vs_sma20: {price_vs_sma20}",
            f"- ema5_vs_ema20: {ema5_vs_ema20}",
            f"- adx_state: {adx_state(adx)}",
            f"- trend_state: {trend_status}",
            f"- adx_interpretation: {adx_interp}",
            f"- interpretation: {trend_interp}",
            "",
            "Volume:",
            f"- volume_zscore: {fmt(volume_z)}",
            f"- state: {volume_status}",
            f"- interpretation: {volume_interp}",
            "",
            "OBV:",
            f"- value: {fmt(vals['obv'])}",
            f"- state: {obv_status}",
            f"- interpretation: {obv_interp}",
            "[/TECHNICAL_EVIDENCE]",
        ]
    )


def perturb_technical_raw(raw: dict[str, Any]) -> dict[str, float | None]:
    vals = normalize_technical_raw(raw)
    hist = vals.get("macd_hist")
    if hist is not None:
        vals["macd_hist"] = -hist if hist != 0 else -0.1
    rsi = vals.get("rsi_14")
    if rsi is not None:
        vals["rsi_14"] = 32.0 if rsi >= 55 else 75.0
    close = vals.get("close")
    sma20 = vals.get("sma_20")
    if close is not None and sma20 is not None:
        vals["close"] = sma20 - abs(close - sma20) - 0.01 if close > sma20 else sma20 + abs(close - sma20) + 0.01
    vals["volume_zscore"] = 0.0
    return vals
