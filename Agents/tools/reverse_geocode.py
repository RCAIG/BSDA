#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, Tuple
from urllib.parse import urlsplit

import requests

REVERSE_URL_ENV = "BSDA_NOMINATIM_REVERSE_URL"
_CACHE: Dict[Tuple[str, float, float, str], Dict[str, Any]] = {}
_LOCK = threading.Lock()
_LAST_CALL_TS = 0.0


def configured_reverse_url() -> str:
    url = os.getenv(REVERSE_URL_ENV, "").strip()
    endpoint = urlsplit(url)
    if endpoint.scheme not in ("http", "https") or not endpoint.hostname:
        raise ValueError(f"Set {REVERSE_URL_ENV} to the full HTTP(S) URL of your Nominatim reverse endpoint.")
    return url


def _cached_key(lat: float, lon: float, language: str) -> Tuple[float, float, str]:
    return (round(float(lat), 6), round(float(lon), 6), language.strip() or "en")


def _nominatim_http_reverse(url: str, lat: float, lon: float, language: str) -> Dict[str, Any]:
    global _LAST_CALL_TS

    with _LOCK:
        now = time.time()
        elapsed = now - _LAST_CALL_TS
        # Space out requests to the configured service.
        if elapsed < 1.0:
            time.sleep(1.0 - elapsed)
        _LAST_CALL_TS = time.time()

    headers = {"User-Agent": "BSDA-PerceptionAgent/1.0 (https://github.com/RCAIG/BSDA)"}
    params = {
        "format": "jsonv2",
        "lat": float(lat),
        "lon": float(lon),
        "zoom": 18,
        "addressdetails": 1,
        "accept-language": language or "en",
    }
    resp = requests.get(url, params=params, headers=headers, timeout=12)
    resp.raise_for_status()
    obj = resp.json() if resp.content else {}
    addr = obj.get("address", {}) if isinstance(obj, dict) else {}

    return {
        "success": True,
        "source": "nominatim_http",
        "display_name": obj.get("display_name", "") if isinstance(obj, dict) else "",
        "address": addr,
        "country": addr.get("country", ""),
        "state": addr.get("state", ""),
        "city": addr.get("city", "") or addr.get("town", "") or addr.get("village", ""),
        "county": addr.get("county", ""),
        "suburb": addr.get("suburb", "") or addr.get("neighbourhood", ""),
        "road": addr.get("road", ""),
        "postcode": addr.get("postcode", ""),
        "raw": obj if isinstance(obj, dict) else {},
    }


def reverse_geocode_location(lat: float, lon: float, language: str = "en") -> Dict[str, Any]:
    """
    Reverse geocode via the configured Nominatim service with an in-process cache.
    Returns a normalized dict and never raises.
    """
    try:
        coordinates = _cached_key(lat, lon, language)
    except Exception:
        return {
            "success": False,
            "source": "none",
            "error": "invalid_lat_lon",
            "display_name": "",
            "address": {},
        }

    try:
        url = configured_reverse_url()
        key = (url, *coordinates)
        if key in _CACHE:
            return _CACHE[key] | {"cache_hit": True}

        out = _nominatim_http_reverse(url, float(lat), float(lon), language)
        out["cache_hit"] = False
        _CACHE[key] = dict(out)
        return out
    except Exception as e:
        return {
            "success": False,
            "source": "nominatim_http",
            "error": str(e),
            "display_name": "",
            "address": {},
            "cache_hit": False,
        }

