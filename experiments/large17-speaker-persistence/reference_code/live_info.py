"""Small, source-attributed live lookups chosen by the local conversation model."""
import asyncio
import json
import re
import time
from datetime import datetime
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo

import httpx

TAGESSCHAU = "https://www.tagesschau.de"
OPEN_METEO = "https://open-meteo.com/"
WIKI_DE = "https://de.wikipedia.org"
LIVE_QUERY = re.compile(
    r"nachrichten|tagesschau|schlagzeilen|tagesgeschehen|\bnews\b|headlines|"
    r"aktuell|was .* los|wetter|temperatur|forecast|weather|regnet|regen|schnee|"
    r"wie spät|wie viel uhr|uhrzeit|what time|welches datum|datum heute|morgen|heute|"
    r"\b(?:wer\s+(?:ist|war)|was\s+(?:ist|war|sind|bedeutet)|wann\s+(?:wurde|war|starb|lebte)|"
    r"wo\s+liegt|wie\s+(?:viele\s+einwohner|hoch\s+ist|lang\s+ist|weit\s+ist|funktioniert)|"
    r"hauptstadt\s+von|wikipedia|fakten\s+über|erklär(?:e)?\s+mir)\b",
    re.I,
)
ROUTE_GRAMMAR = r'''
root ::= "{\"news\":" boolean ",\"weather\":" boolean ",\"time\":" boolean ",\"place\":" string ",\"wiki\":" string "}"
boolean ::= "true" | "false"
string ::= "\"" [^"\\\n]* "\""
'''
MUNSTER = {"name": "Münster", "country": "Deutschland", "latitude": 51.9624,
           "longitude": 7.6257, "timezone": "Europe/Berlin"}
WIKI_CACHE_TTL = 600.0


class LiveInfo:
    def __init__(self):
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(4, connect=1),
            headers={"User-Agent": "RobbyVoiceAssistant/1.0 (https://github.com/roboteur-research/robby-voice-assistant)"},
        )
        self.news_cache = None
        self.news_after = 0.0
        self.news_lock = asyncio.Lock()
        self.wiki_cache: dict[str, tuple[float, dict]] = {}

    async def close(self):
        await self.client.aclose()

    async def select(self, text, history, model_client, model):
        if not LIVE_QUERY.search(text):
            return {}
        messages = [
            {"role": "system", "content": (
                "Choose live tools only when the current request needs live or verified encyclopedic facts. "
                "news: current news, headlines or current affairs. weather: current or forecast weather. "
                "time: actual current time or today's date, not historical time or clock explanations. "
                "Use the previous turn only to resolve a follow-up like 'und morgen?'. "
                "place: the requested city, with a country if specified, otherwise empty. "
                "Never put a person's name, address or any sentence in place. "
                "wiki: exact German Wikipedia article title (1-4 words) ONLY if the user asks a concrete factual/encyclopedic "
                "question about a specific real person, place, historical event, scientific term, or entity where verified facts help "
                "(e.g. 'James-Webb-Weltraumteleskop', 'Marie Curie', 'Münster'); otherwise empty string \"\". "
                "Never set wiki for personal chat, opinions, riddles, math, jokes, roleplay, or questions about the user/Robby. "
                "Write German names with original umlauts, such as Münster. For general chat, all tools false/empty."
            )},
            {"role": "user", "content": json.dumps({"previous_turn": history[-2:], "request": text}, ensure_ascii=False)},
        ]
        payload = {
            "model": model, "messages": messages, "max_tokens": 90, "temperature": 0,
            "grammar": ROUTE_GRAMMAR, "reasoning_effort": "none",
            "stop": ["<|eot|>", "<|eom|>", "<|start|>"],
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
        }
        try:
            response = await model_client.post("/v1/chat/completions", json=payload, timeout=1.6)
            response.raise_for_status()
            return json.loads(response.json()["choices"][0]["message"]["content"])
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            return {}

    async def wiki(self, query: str) -> dict:
        clean = " ".join((query or "").split()).strip()[:80]
        if not clean:
            raise ValueError("Empty wiki query")
        key = clean.casefold()
        now = time.monotonic()
        cached = self.wiki_cache.get(key)
        if cached and cached[0] > now:
            return cached[1]

        async def fetch_summary(title: str) -> dict | None:
            slug = quote(title.replace(" ", "_"), safe="")
            resp = await self.client.get(f"{WIKI_DE}/api/rest_v1/page/summary/{slug}", timeout=1.6, follow_redirects=True)
            if resp.status_code != 200:
                return None
            data = resp.json()
            if data.get("type") == "disambiguation" or not data.get("extract"):
                return None
            url = (data.get("content_urls") or {}).get("desktop", {}).get("page") or f"{WIKI_DE}/wiki/{slug}"
            return {
                "title": data.get("title") or title,
                "summary": " ".join(str(data["extract"]).split())[:520],
                "url": url,
            }

        entry = await fetch_summary(clean)
        if entry is None:
            search = await self.client.get(
                f"{WIKI_DE}/w/api.php",
                params={"action": "opensearch", "search": clean, "limit": 2, "namespace": 0, "format": "json"},
                timeout=1.5,
            )
            search.raise_for_status()
            titles = search.json()[1] if isinstance(search.json(), list) and len(search.json()) > 1 else []
            for cand in titles:
                entry = await fetch_summary(cand)
                if entry is not None:
                    break
        if entry is None:
            raise ValueError(f"No Wikipedia summary for {clean}")
        if len(self.wiki_cache) > 64:
            self.wiki_cache.clear()
        self.wiki_cache[key] = (now + WIKI_CACHE_TTL, entry)
        return entry

    async def place(self, name):
        if not name or name.casefold() == "münster":
            return MUNSTER
        if not re.fullmatch(r"[\w .,'’()-]{2,64}", name):
            raise ValueError("Invalid place")
        result = await self.client.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": name, "count": 1, "language": "de"},
        )
        result.raise_for_status()
        return result.json()["results"][0]

    async def news(self):
        async with self.news_lock:
            if time.monotonic() < self.news_after:
                if self.news_cache is None:
                    raise ValueError("News temporarily unavailable")
                return self.news_cache
            # At most one fetch per minute, including upstream errors.
            self.news_after = time.monotonic() + 120
            self.news_cache = None
            result = await self.client.get(TAGESSCHAU + "/api2u/homepage")
            result.raise_for_status()
            entries = []
            for item in result.json().get("news", []):
                if item.get("type") == "video" or not item.get("title"):
                    continue
                link = item.get("shareURL", "")
                if not isinstance(link, str):
                    continue
                parsed = urlparse(link)
                if parsed.scheme != "https" or parsed.hostname not in ("www.tagesschau.de", "tagesschau.de"):
                    continue
                entries.append({"topic": item.get("topline", ""), "headline": item["title"],
                                "published": item.get("date"), "url": link})
                if len(entries) == 4:
                    break
            if not entries:
                raise ValueError("No current headlines")
            self.news_cache = entries
            return entries

    async def weather(self, place):
        result = await self.client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
                "current": "temperature_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": 7,
            },
        )
        result.raise_for_status()
        data = result.json()
        return {"place": place["name"], "country": place.get("country"), **{
            key: data[key] for key in ("timezone", "current", "current_units", "daily", "daily_units")
        }}

    async def fetch(self, choice):
        facts, sources = {}, []
        wiki_q = (choice.get("wiki") or "").strip() if isinstance(choice.get("wiki"), str) else ""
        if not any(choice.get(kind) is True for kind in ("news", "weather", "time")) and not wiki_q:
            return facts, sources
        name = choice.get("place", "")
        name = name.strip() if isinstance(name, str) else ""

        async def with_location():
            try:
                place = await self.place(name)
            except (httpx.HTTPError, ValueError, KeyError, IndexError):
                return {"location_error": name or "Münster"}, []
            data, links = {}, []
            if choice.get("time") is True:
                try:
                    current = datetime.now(ZoneInfo(place["timezone"]))
                    data["time"] = {"local": current.isoformat(timespec="seconds"), "place": place["name"],
                                    "zone": place["timezone"]}
                except (KeyError, ValueError):
                    data["time_error"] = True
            if choice.get("weather") is True:
                try:
                    data["weather"] = await self.weather(place)
                    links.append({"label": f"Open-Meteo · {place['name']}", "url": OPEN_METEO})
                except (httpx.HTTPError, ValueError, KeyError):
                    data["weather_error"] = True
            return data, links

        jobs = []
        if choice.get("news") is True:
            jobs.append(("news", self.news()))
        location = choice.get("time") is True or choice.get("weather") is True
        if location:
            jobs.append(("location", with_location()))
        if wiki_q:
            jobs.append(("wiki", self.wiki(wiki_q)))
        results = await asyncio.gather(*(coro for _, coro in jobs), return_exceptions=True)
        for (kind, _), result in zip(jobs, results):
            if kind == "news":
                if isinstance(result, Exception):
                    facts["news_error"] = True
                else:
                    facts["news"] = result
                    sources.extend({"label": f"tagesschau · Meldung {index}", "url": item["url"]}
                                   for index, item in enumerate(result, 1))
            elif kind == "location":
                if isinstance(result, Exception):
                    facts["location_error"] = name or "Münster"
                else:
                    data, links = result
                    facts.update(data)
                    sources.extend(links)
            elif kind == "wiki":
                if not isinstance(result, Exception):
                    facts["wikipedia"] = {"title": result["title"], "summary": result["summary"]}
                    sources.append({"label": f"Wikipedia · {result['title']}", "url": result["url"]})
        return facts, sources
