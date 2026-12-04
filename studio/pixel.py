"""Pixel-art renderer for the second Video Studio format.

The visuals are drawn on a small 270x480 canvas (pixel units) and upscaled
with nearest-neighbour sampling. The character is a reusable 26-frame sprite
sheet generated once from the project's character settings: idle, blink,
talk, walk, point, wave, happy, sad, think, scared, show, victory and error
poses with alternating gesture frames. Scene clips are silent; the existing
audio mixer provides the voice + music track.
"""
from __future__ import annotations

import base64
import copy
import io
import math
import os
import shutil
import subprocess
import time
import wave
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import skia

from . import config, gfx, render

FRAME_W = 40
FRAME_H = 60
SHEET_FRAMES = 26
SW, SH = 270, 480
SCALE = 4

DEFAULT_CHARACTER = {
    "type": "human",
    "gender": "male",
    "skin": "#f2c9a0",
    "hair": "#2b1b12",
    "shirt": "#3a84ff",
    "pants": "#1b2430",
    "shoes": "#0e1116",
    "eye_color": "#161a1d",
    "hair_style": "short",
    "accessory": "none",
    "expression": "neutral",
    "height": "normal",
    "proportions": "normal",
    "pixel_style": "16bit",
    "custom_image": "",
}

ICONS = {
    "coin": ("0011100", "0111110", "1110111", "1101011", "1110111", "0111110", "0011100"),
    "arrow_up": ("0001000", "0011100", "0111110", "1111111", "0001000", "0001000", "0001000"),
    "arrow_down": ("0001000", "0001000", "0001000", "1111111", "0111110", "0011100", "0001000"),
    "check": ("0000001", "0000011", "0000110", "1001100", "1111000", "0110000", "0000000"),
    "cross": ("1000001", "1100011", "0110110", "0011100", "0110110", "1100011", "1000001"),
    "star": ("0001000", "0011100", "1111111", "0111110", "0011100", "0110110", "0100010"),
    "heart": ("0110110", "1111111", "1111111", "1111111", "0111110", "0011100", "0001000"),
    "question": ("0011100", "0110110", "0000110", "0001100", "0011000", "0000000", "0011000"),
    "wave": ("0010000", "0111000", "0010100", "0010100", "0011000", "0110000", "0000000"),
}

# Tiny 3x5 pixel font for object / app labels. Latin only, so it stays crisp
# at the low-resolution pixel canvas.
PIXEL_FONT = {
    "A": ("010", "101", "111", "101", "101"),
    "B": ("110", "101", "110", "101", "110"),
    "C": ("011", "100", "100", "100", "011"),
    "D": ("110", "101", "101", "101", "110"),
    "E": ("111", "100", "110", "100", "111"),
    "F": ("111", "100", "110", "100", "100"),
    "G": ("011", "100", "101", "101", "011"),
    "H": ("101", "101", "111", "101", "101"),
    "I": ("111", "010", "010", "010", "111"),
    "J": ("001", "001", "001", "101", "010"),
    "K": ("101", "101", "110", "101", "101"),
    "L": ("100", "100", "100", "100", "111"),
    "M": ("101", "111", "111", "101", "101"),
    "N": ("101", "111", "111", "111", "101"),
    "O": ("010", "101", "101", "101", "010"),
    "P": ("110", "101", "110", "100", "100"),
    "Q": ("010", "101", "101", "111", "011"),
    "R": ("110", "101", "110", "101", "101"),
    "S": ("011", "100", "010", "001", "110"),
    "T": ("111", "010", "010", "010", "010"),
    "U": ("101", "101", "101", "101", "011"),
    "V": ("101", "101", "101", "101", "010"),
    "W": ("101", "101", "111", "111", "101"),
    "X": ("101", "101", "010", "101", "101"),
    "Y": ("101", "101", "010", "010", "010"),
    "Z": ("111", "001", "010", "100", "111"),
    "0": ("111", "101", "101", "101", "111"),
    "1": ("010", "110", "010", "010", "111"),
    "2": ("110", "001", "010", "100", "111"),
    "3": ("110", "001", "010", "001", "110"),
    "4": ("101", "101", "111", "001", "001"),
    "5": ("111", "100", "110", "001", "110"),
    "6": ("011", "100", "110", "101", "010"),
    "7": ("111", "001", "010", "010", "010"),
    "8": ("010", "101", "010", "101", "010"),
    "9": ("010", "101", "011", "001", "110"),
    "-": ("000", "000", "111", "000", "000"),
    ".": ("000", "000", "000", "000", "010"),
    "?": ("010", "101", "001", "000", "010"),
    " ": ("000", "000", "000", "000", "000"),
}

KNOWN_TOOLS = (
    ("chatgpt", "CHATGPT", (16, 163, 127)),
    ("gpt-4", "GPT-4", (16, 163, 127)),
    ("gpt", "GPT", (16, 163, 127)),
    ("claude", "CLAUDE", (217, 119, 87)),
    ("gemini", "GEMINI", (66, 133, 244)),
    ("midjourney", "MIDJOURNEY", (124, 92, 255)),
    ("perplexity", "PERPLEXITY", (32, 184, 205)),
    ("copilot", "COPILOT", (139, 92, 246)),
    ("notion", "NOTION", (207, 207, 207)),
    ("dall-e", "DALL-E", (255, 184, 77)),
    ("dalle", "DALLE", (255, 184, 77)),
    ("stable diffusion", "STABLE", (168, 85, 247)),
    ("suno", "SUNO", (249, 115, 22)),
    ("runway", "RUNWAY", (34, 211, 238)),
    ("elevenlabs", "ELEVENLABS", (244, 244, 244)),
    ("telegram", "TELEGRAM", (41, 171, 226)),
    ("телеграм", "TELEGRAM", (41, 171, 226)),
)

# Generic AI words are checked after explicit props: "открой сайт и пользуйся
# нейросетями" must show the website, not a generic AI card.
AI_KEYWORDS = (
    ("нейросет", "AI", (198, 255, 61)),
    ("искусственн", "AI", (198, 255, 61)),
)

PROP_KEYWORDS = (
    (("сайт", "сервис", "платформ", "приложен", "браузер", "ссылка"), "site", "SITE"),
    (("телефон", "смартфон", "мобиль"), "phone", "PHONE"),
    (("ноутбук", "компьютер", "макбук", "клавиатур"), "laptop", "LAPTOP"),
    (("книг", "учебник", "статья", "чтени"), "book", "BOOK"),
    (("кофе", "кружк", "напит"), "mug", "COFFEE"),
    (("деньг", "доллар", "рубл", "купюр", "монет", "доход", "прибыл"), "coin", "MONEY"),
    (("квартир", "недвиж", "жиль"), "house", "HOME"),
    (("машин", "тачк", "автомоб"), "car", "CAR"),
    (("врем", "таймер", "дедлайн", "минут", "секунд", "срок"), "clock", "TIME"),
    (("ключ", "доступ", "парол"), "key", "KEY"),
    (("запуск", "ракет", "стартап"), "rocket", "START"),
    (("идея", "идеи", "идей", "идею", "мозг", "вдохнов", "креатив"), "bulb", "IDEA"),
    (("цель", "мишен", "результат"), "target", "TARGET"),
    (("план", "список", "шаг", "чек-лист", "чеклист"), "checklist", "PLAN"),
    (("обучен", "курс", "урок", "инструмент"), "checklist", "TOOLS"),
    (("журнал", "дневник", "запис", "сделк"), "journal", "JOURNAL"),
)


def detect_story_prop(text: str, title: str = "") -> dict | None:
    low = f"{text} {title}".lower()
    # 1. Named apps and tools are the most specific signal.
    for key, label, color in KNOWN_TOOLS:
        if key in low:
            return {"kind": "app", "label": label, "color": color, "tool": key}
    # 2. Explicit objects and sites beat generic words like "нейросети".
    for keys, kind, label in PROP_KEYWORDS:
        if any(k in low for k in keys):
            return {"kind": kind, "label": label, "color": None, "tool": ""}
    # 3. Generic AI mention is the last resort.
    for key, label, color in AI_KEYWORDS:
        if key in low:
            return {"kind": "app", "label": label, "color": color, "tool": key}
    return None


def _draw_pixel_text(c, text: str, x: float, y: float, color, alpha: int = 255,
                     scale: int = 1):
    cursor = x
    for ch in str(text).upper():
        glyph = PIXEL_FONT.get(ch)
        if not glyph:
            cursor += 4 * scale
            continue
        for row, line in enumerate(glyph):
            for col, bit in enumerate(line):
                if bit == "1":
                    _rect(c, cursor + col * scale, y + row * scale,
                          scale, scale, color, alpha)
        cursor += 4 * scale
    return cursor


VISUALS = ("room", "chart", "phone", "board", "terminal", "none")
ANIMATIONS = (
    "auto", "idle", "talk", "explain", "point", "surprise", "happy", "sad",
    "think", "scared", "show", "victory", "error", "shrug", "present",
    "thumbs_up",
)

# Eight distinct stage sets for tech / AI videos. Each scene gets its own
# palette, architecture and animated atmosphere instead of one repeated room.
SCENE_THEMES = (
    {"key": "skyline", "tint": (104, 132, 255)},
    {"key": "library", "tint": (224, 146, 92)},
    {"key": "gallery", "tint": (206, 104, 255)},
    {"key": "sound", "tint": (48, 220, 206)},
    {"key": "radar", "tint": (66, 160, 255)},
    {"key": "neural", "tint": (158, 112, 255)},
    {"key": "chat", "tint": (64, 186, 238)},
    {"key": "portal", "tint": (180, 240, 84)},
)

# Light presets for non-tech topics: dawn, day, dusk, night.
SCENE_MOOD_TINTS = (
    (255, 168, 92),
    (82, 168, 255),
    (214, 104, 255),
    (52, 220, 190),
)

TOPIC_KEYWORDS = {
    "trading": (
        "сделк", "сделок", "сделка", "сделки", "торгов", "журнал", "трейд",
        "прибыл", "убыт", "депозит", "форекс", "крипт", "битко", "btc",
        "pnl", "просадк", "стоп-лосс", "тейк-профит", "лонг", "шорт",
        "свеч", "бирж", "трейдер", "минус", "профит", "позици",
    ),
    "fitness": (
        "трениров", "фитнес", "зал", "мышц", "жир", "похуд", "калор",
        "белок", "упражн", "спорт", "бег", "штанг", "пресс", "отжим",
        "присед", "гантел", "кардио", "растяж",
    ),
    "cooking": (
        "рецепт", "готов", "кухн", "блюд", "ингредиент", "духовк", "суп",
        "мясо", "тесто", "завтрак", "обед", "ужин", "салат", "соус",
        "выпеч", "специ", "порци",
    ),
    "realestate": (
        "недвиж", "квартир", "ипотек", "аренд", "новострой", "риелтор",
        "участок", "жилье", "недвижим", "дом", "коттедж", "планировк",
    ),
    "education": (
        "урок", "школ", "учеб", "курс", "экзамен", "студент", "лекц",
        "знани", "обучен", "книг", "конспект", "задач", "репетитор",
    ),
    "tech": (
        "код", "программ", "разработ", "сервер", "api", "нейросет",
        "алгоритм", "сайт", "приложен", "баг", "данн", "ит-",
    ),
    "health": (
        "здоров", "врач", "симптом", "лечен", "болезн", "клиник",
        "давлен", "сердц", "таблет", "иммунитет", "пульс", "сон",
    ),
    "travel": (
        "путешеств", "билет", "отел", "тур", "страна", "самолет",
        "чемодан", "виза", "экскурс", "поездк", "рейс", "курорт",
    ),
    "business": (
        "бизнес", "маркет", "продаж", "клиент", "воронк", "бренд",
        "стартап", "стратег", "продукт", "конверси", "выручк", "лид",
    ),
}

COLOR_KEYS = {
    "accent": ("ACCENT",),
    "accent2": ("ACCENT2",),
    "green": ("GREEN",),
    "bad": ("BAD",),
    "highlight": ("HIGHLIGHT",),
}

TOPIC_PROFILES = {
    "trading": {
        "tint": (64, 140, 255), "chart": "candles", "prop": "trading", "set": "trading",
        "visual_by_kind": {
            "hook": "chart", "problem": "board", "insight": "room",
            "solution": "terminal", "cta": "room", "chart": "chart",
            "stat": "chart", "bars": "chart", "dashboard": "terminal",
            "terminal": "terminal", "checklist": "board",
            "timeline": "board", "compare": "board", "quote": "room",
            "notification": "phone", "diagram": "phone",
        },
        "cards": [("СДЕЛКИ", "12", "accent"), ("ВИНРЕЙТ", "58%", "green")],
        "cards_by_kind": {
            "hook": [("МИНУС", "-$420", "bad"), ("ПРИЧИНА", "?", "accent")],
            "problem": [("ОШИБКИ", "3", "bad"), ("РИСК", "3 : 1", "accent")],
            "insight": [("СДЕЛКИ", "12", "accent"), ("ВИНРЕЙТ", "58%", "green")],
            "solution": [("PNL", "+$1 240", "green"), ("РИСК", "1 : 3", "accent")],
            "cta": [("ЖУРНАЛ", "7 ДНЕЙ", "accent"), ("СТАРТ", "СЕГОДНЯ", "green")],
        },
        "ticker": ("BTC +2.4%    ETH -1.1%    S&P +0.6%    EUR/USD 1.08    "
                   "GOLD +0.3%    NASDAQ -0.4%"),
    },
    "fitness": {
        "tint": (255, 150, 70), "chart": "progress", "prop": "fitness", "set": "gym",
        "visual_by_kind": {
            "hook": "room", "problem": "chart", "insight": "chart",
            "solution": "chart", "cta": "room", "chart": "chart",
            "stat": "chart", "bars": "chart", "checklist": "board",
        },
        "cards": [("ТРЕНИРОВКИ", "4", "accent"), ("ПРОГРЕСС", "+18%", "green")],
        "cards_by_kind": {
            "hook": [("ЦЕЛЬ", "-5 КГ", "accent"), ("СРОК", "8 НЕДЕЛЬ", "accent2")],
            "problem": [("СРЫВЫ", "3", "bad"), ("МОТИВАЦИЯ", "12%", "accent")],
            "insight": [("ТРЕНИРОВКИ", "4", "accent"), ("ПУЛЬС", "128", "green")],
            "solution": [("ПРОГРЕСС", "+18%", "green"), ("СИЛА", "+24%", "accent")],
            "cta": [("СТАРТ", "СЕГОДНЯ", "accent"), ("ПЛАН", "8 НЕДЕЛЬ", "green")],
        },
        "ticker": "ШАГИ 8 240    ПУЛЬС 128    КАЛОРИИ 420    СОН 7.5 Ч",
    },
    "cooking": {
        "tint": (255, 182, 92), "chart": "timer", "prop": "cooking", "set": "kitchen",
        "visual_by_kind": {
            "hook": "room", "problem": "chart", "insight": "chart",
            "solution": "chart", "cta": "room",
        },
        "cards": [("РЕЦЕПТ", "3", "accent"), ("ВРЕМЯ", "25 МИН", "accent2")],
        "cards_by_kind": {
            "hook": [("БЛЮДО", "3", "accent"), ("ВРЕМЯ", "25 МИН", "accent2")],
            "problem": [("ОШИБКИ", "2", "bad"), ("ВКУС", "?", "accent")],
            "insight": [("ПОРЦИИ", "4", "accent"), ("ККАЛ", "420", "green")],
            "cta": [("ГОТОВИТЬ", "СЕЙЧАС", "accent"), ("ПОРЦИИ", "4", "green")],
        },
        "ticker": "БЕЛКИ 30    ЖИРЫ 12    УГЛЕВОДЫ 45    ККАЛ 420",
    },
    "realestate": {
        "tint": (60, 200, 160), "chart": "line", "prop": "realestate", "set": "apartment",
        "visual_by_kind": {
            "hook": "room", "problem": "chart", "insight": "chart",
            "solution": "chart", "cta": "room",
        },
        "cards": [("ОБЪЕКТЫ", "7", "accent"), ("ДОХОД", "8%", "green")],
        "cards_by_kind": {
            "hook": [("ЦЕНА", "$240K", "accent"), ("СТАВКА", "6.2%", "accent2")],
            "problem": [("РИСКИ", "3", "bad"), ("ЛИКВИДНОСТЬ", "?", "accent")],
            "insight": [("АРЕНДА", "$1 200", "accent"), ("ДОХОД", "8%", "green")],
            "cta": [("СМОТРЕТЬ", "СЕЙЧАС", "accent"), ("ОБЪЕКТЫ", "7", "green")],
        },
        "ticker": "СТАВКА 6.2%    ЦЕНА $240K    АРЕНДА $1 200    ДОХОД 8%",
    },
    "education": {
        "tint": (255, 206, 92), "chart": "progress", "prop": "education", "set": "classroom",
        "visual_by_kind": {
            "hook": "board", "problem": "board", "insight": "chart",
            "solution": "board", "cta": "room",
        },
        "cards": [("УРОК", "3", "accent"), ("ПРОГРЕСС", "68%", "green")],
        "cards_by_kind": {
            "hook": [("ТЕМА", "3", "accent"), ("УРОВЕНЬ", "A1", "accent2")],
            "problem": [("ОШИБКИ", "4", "bad"), ("ПРОГРЕСС", "32%", "accent")],
            "insight": [("ЗАДАЧИ", "12", "accent"), ("ПРОГРЕСС", "68%", "green")],
            "cta": [("УЧИТЬСЯ", "СЕГОДНЯ", "accent"), ("КУРС", "8 НЕДЕЛЬ", "green")],
        },
        "ticker": "УРОК 3    ЗАДАЧИ 12    ЭКЗАМЕН 85%    СЕРИЯ 7 ДНЕЙ",
    },
    "tech": {
        "tint": (150, 110, 255), "chart": "line", "prop": "tech", "set": "server",
        "visual_by_kind": {
            "hook": "terminal", "problem": "chart", "insight": "terminal",
            "solution": "chart", "cta": "room",
        },
        "cards": [("СЕРВЕР", "99.9%", "green"), ("ЗАПРОСЫ", "1.2K", "accent")],
        "cards_by_kind": {
            "hook": [("API", "120 MS", "accent"), ("CPU", "42%", "accent2")],
            "problem": [("ОШИБКИ", "5", "bad"), ("ЛАТЕНСИЯ", "480 MS", "accent")],
            "insight": [("ЗАПРОСЫ", "1.2K", "accent"), ("АПТАЙМ", "99.9%", "green")],
            "solution": [("ЛАТЕНСИЯ", "120 MS", "green"), ("CPU", "42%", "accent")],
            "cta": [("ЗАПУСК", "СЕЙЧАС", "accent"), ("СЕРВЕР", "99.9%", "green")],
        },
        "ticker": "API 120MS    CPU 42%    RAM 68%    UPTIME 99.9%",
    },
    "health": {
        "tint": (40, 214, 176), "chart": "ecg", "prop": "health", "set": "clinic",
        "visual_by_kind": {
            "hook": "room", "problem": "chart", "insight": "chart",
            "solution": "chart", "cta": "room",
        },
        "cards": [("ПУЛЬС", "72", "green"), ("СОН", "7.5 Ч", "accent")],
        "cards_by_kind": {
            "hook": [("ПУЛЬС", "72", "green"), ("ДАВЛЕНИЕ", "120/80", "accent")],
            "problem": [("РИСК", "3", "bad"), ("СОН", "5.2 Ч", "accent")],
            "insight": [("ШАГИ", "8 240", "accent"), ("ПУЛЬС", "72", "green")],
            "cta": [("ПРОВЕРИТЬ", "СЕЙЧАС", "accent"), ("НОРМА", "72", "green")],
        },
        "ticker": "ПУЛЬС 72    ДАВЛЕНИЕ 120/80    ШАГИ 8 240    СОН 7.5 Ч",
    },
    "travel": {
        "tint": (255, 170, 90), "chart": "line", "prop": "travel", "set": "airport",
        "visual_by_kind": {
            "hook": "room", "problem": "chart", "insight": "chart",
            "solution": "chart", "cta": "room",
        },
        "cards": [("ДНЕЙ", "7", "accent"), ("БЮДЖЕТ", "$1 200", "green")],
        "cards_by_kind": {
            "hook": [("РЕЙС", "SU 204", "accent"), ("ОТЕЛЬ", "4*", "accent2")],
            "problem": [("РИСКИ", "2", "bad"), ("ВИЗА", "?", "accent")],
            "insight": [("ДНЕЙ", "7", "accent"), ("БЮДЖЕТ", "$1 200", "green")],
            "cta": [("ЛЕТЕТЬ", "СКОРО", "accent"), ("МЕСТА", "2", "green")],
        },
        "ticker": "РЕЙС SU 204    ОТЕЛЬ 4*    ВИЗА OK    БЮДЖЕТ $1 200",
    },
    "business": {
        "tint": (80, 140, 255), "chart": "funnel", "prop": "business", "set": "office",
        "visual_by_kind": {
            "hook": "board", "problem": "chart", "insight": "board",
            "solution": "chart", "cta": "room",
        },
        "cards": [("ПРОДАЖИ", "24", "accent"), ("КОНВЕРСИЯ", "18%", "green")],
        "cards_by_kind": {
            "hook": [("ЛИДЫ", "120", "accent"), ("СДЕЛКИ", "24", "accent2")],
            "problem": [("ОТКАЗЫ", "18", "bad"), ("КОНВЕРСИЯ", "6%", "accent")],
            "insight": [("ЛИДЫ", "120", "accent"), ("КОНВЕРСИЯ", "18%", "green")],
            "solution": [("ВЫРУЧКА", "$8K", "green"), ("СДЕЛКИ", "24", "accent")],
            "cta": [("ЗАПУСК", "СЕЙЧАС", "accent"), ("ПЛАН", "30 ДНЕЙ", "green")],
        },
        "ticker": "ЛИДЫ 120    СДЕЛКИ 24    КОНВЕРСИЯ 18%    ВЫРУЧКА $8K",
    },
    "story": {
        "tint": (120, 150, 220), "chart": "bars", "prop": "story", "set": "studio",
        "visual_by_kind": {
            "hook": "room", "problem": "board", "insight": "chart",
            "solution": "room", "cta": "room",
        },
        "cards": [("ГЛАВНОЕ", "3", "accent"), ("ИТОГ", "1", "green")],
        "cards_by_kind": {
            "hook": [("ИДЕЯ", "1", "accent"), ("ВОПРОС", "?", "accent2")],
            "problem": [("ПРИЧИНЫ", "3", "bad"), ("ИТОГ", "?", "accent")],
            "insight": [("ФАКТЫ", "3", "accent"), ("ВЫВОД", "1", "green")],
            "solution": [("ШАГИ", "4", "accent"), ("ИТОГ", "1", "green")],
            "cta": [("НАЧАТЬ", "СЕЙЧАС", "accent"), ("ШАГ", "1", "green")],
        },
        "ticker": "ИДЕЯ    ФАКТ    ПРИЧИНА    ВЫВОД    ДЕЙСТВИЕ",
    },
}


def detect_topic(plan: dict) -> str:
    text = " ".join(
        f"{s.get('title', '')} {s.get('accent', '')} {s.get('text', '')}"
        for s in plan.get("scenes", [])
    ).lower()
    text += " " + str(plan.get("title", "")).lower()
    best, score = "story", 0
    for topic, words in TOPIC_KEYWORDS.items():
        current = sum(text.count(word) for word in words)
        if current > score:
            best, score = topic, current
    return best if score >= 2 else "story"



def _kf(phase: float, keys: list, loop: float):
    """Smoothly interpolate a looping keyframe track."""
    phase = phase % max(0.001, loop)
    for i in range(len(keys) - 1):
        t0, v0 = keys[i]
        t1, v1 = keys[i + 1]
        if t0 <= phase <= t1:
            u = (phase - t0) / max(1e-6, t1 - t0)
            u = u * u * (3.0 - 2.0 * u)
            if isinstance(v0, (tuple, list)):
                return tuple(a + (b - a) * u for a, b in zip(v0, v1))
            return v0 + (v1 - v0) * u
    return keys[-1][1]


ARM_KEYS = {
    "idle": (8.0, [
        (0.0, (96, 10)), (2.0, (92, 8)), (3.5, (98, 14)),
        (4.6, (78, 18)), (5.2, (-98, -6)), (5.9, (92, 10)), (8.0, (96, 10)),
    ], [
        (0.0, (84, 10)), (2.0, (88, 8)), (3.5, (82, 14)),
        (4.6, (86, 10)), (5.9, (84, 10)), (8.0, (84, 10)),
    ]),
    "talk": (4.0, [
        (0.0, (96, 10)), (1.0, (104, 18)), (2.0, (92, 12)),
        (3.0, (100, 18)), (4.0, (96, 10)),
    ], [
        (0.0, (80, 12)), (0.4, (50, 45)), (0.9, (30, 25)), (1.3, (45, 40)),
        (1.8, (20, 18)), (2.3, (55, 50)), (2.8, (70, 25)), (3.4, (85, 10)),
        (4.0, (80, 12)),
    ]),
    "explain": (4.0, [
        (0.0, (96, 10)), (0.6, (122, 25)), (1.2, (82, 35)),
        (1.8, (112, 20)), (2.4, (96, 10)), (3.2, (122, 25)), (4.0, (96, 10)),
    ], [
        (0.0, (80, 12)), (0.4, (50, 45)), (0.9, (30, 25)), (1.3, (45, 40)),
        (1.8, (20, 18)), (2.3, (55, 50)), (2.8, (70, 25)), (3.4, (85, 10)),
        (4.0, (80, 12)),
    ]),
    "point": (3.0, [
        (0.0, (100, 8)), (1.0, (96, 12)), (2.0, (102, 8)), (3.0, (100, 8)),
    ], [
        (0.0, (85, 10)), (0.4, (10, -2)), (1.0, (18, 4)), (1.3, (4, -3)),
        (1.8, (14, 0)), (2.3, (88, 8)), (3.0, (85, 10)),
    ]),
    "wave": (2.0, [
        (0.0, (96, 10)), (2.0, (96, 10)),
    ], [
        (0.0, (-70, -20)), (0.3, (-64, -48)), (0.6, (-70, -20)),
        (0.9, (-64, -48)), (1.2, (-70, -20)), (1.5, (-64, -48)),
        (2.0, (-70, -20)),
    ]),
    "think": (4.0, [
        (0.0, (96, 10)), (1.5, (105, 18)), (2.5, (96, 10)), (4.0, (96, 10)),
    ], [
        (0.0, (90, 10)), (0.5, (-125, -55)), (1.2, (-118, -65)),
        (1.6, (-122, -58)), (2.2, (-70, -10)), (2.7, (-80, -20)),
        (3.2, (80, 10)), (4.0, (90, 10)),
    ]),
    "victory": (2.0, [
        (0.0, (-105, -20)), (0.5, (-95, -40)), (1.0, (-110, -18)),
        (1.5, (-95, -40)), (2.0, (-105, -20)),
    ], [
        (0.0, (-75, 20)), (0.5, (-85, 40)), (1.0, (-70, 18)),
        (1.5, (-85, 40)), (2.0, (-75, 20)),
    ]),
    "happy": (2.0, [
        (0.0, (-90, -20)), (0.5, (-120, -40)), (1.0, (-90, -20)),
        (1.5, (-120, -40)), (2.0, (-90, -20)),
    ], [
        (0.0, (-90, 20)), (0.5, (-60, 40)), (1.0, (-90, 20)),
        (1.5, (-60, 40)), (2.0, (-90, 20)),
    ]),
    "sad": (4.0, [
        (0.0, (110, 15)), (2.0, (106, 18)), (4.0, (110, 15)),
    ], [
        (0.0, (70, -15)), (2.0, (74, -18)), (4.0, (70, -15)),
    ]),
    "scared": (1.6, [
        (0.0, (120, 20)), (0.4, (125, 35)), (0.8, (118, 20)),
        (1.2, (125, 35)), (1.6, (120, 20)),
    ], [
        (0.0, (-120, -20)), (0.4, (-125, -35)), (0.8, (-118, -20)),
        (1.2, (-125, -35)), (1.6, (-120, -20)),
    ]),
    "error": (3.0, [
        (0.0, (90, 10)), (0.3, (150, 20)), (0.8, (100, 8)),
        (1.4, (150, 20)), (2.0, (90, 10)), (2.5, (150, 20)), (3.0, (90, 10)),
    ], [
        (0.0, (90, 10)), (0.3, (30, -20)), (0.8, (-130, -60)),
        (1.4, (30, -20)), (2.0, (90, 10)), (2.5, (30, -20)), (3.0, (90, 10)),
    ]),
    "show": (3.0, [
        (0.0, (90, 10)), (0.5, (155, -15)), (1.5, (160, -20)),
        (2.2, (155, -15)), (3.0, (90, 10)),
    ], [
        (0.0, (90, 10)), (0.5, (25, 15)), (1.5, (20, 20)),
        (2.2, (25, 15)), (3.0, (90, 10)),
    ]),
    "shrug": (2.4, [
        (0.0, (84, 10)), (0.35, (125, -30)), (1.2, (132, -36)),
        (1.9, (125, -30)), (2.4, (84, 10)),
    ], [
        (0.0, (96, 10)), (0.35, (55, 30)), (1.2, (48, 38)),
        (1.9, (55, 30)), (2.4, (96, 10)),
    ]),
    "present": (3.2, [
        (0.0, (84, 10)), (0.55, (138, -8)), (2.3, (142, -12)),
        (2.8, (138, -8)), (3.2, (84, 10)),
    ], [
        (0.0, (96, 10)), (0.55, (42, 8)), (2.3, (38, 12)),
        (2.8, (42, 8)), (3.2, (96, 10)),
    ]),
    "thumbs_up": (2.2, [
        (0.0, (84, 10)), (0.6, (78, 16)), (2.2, (84, 10)),
    ], [
        (0.0, (96, 10)), (0.35, (-48, -38)), (1.6, (-44, -42)),
        (2.2, (96, 10)),
    ]),
    "facepalm": (3.0, [
        (0.0, (84, 10)), (1.0, (74, 18)), (2.4, (78, 14)), (3.0, (84, 10)),
    ], [
        (0.0, (96, 10)), (0.3, (-102, -78)), (1.8, (-108, -84)),
        (2.4, (-102, -78)), (3.0, (96, 10)),
    ]),
    "count": (3.2, [
        (0.0, (84, 10)), (0.8, (76, 14)), (2.6, (80, 10)), (3.2, (84, 10)),
    ], [
        (0.0, (96, 10)), (0.35, (48, 82)), (0.9, (44, 96)),
        (1.4, (48, 82)), (1.9, (44, 96)), (2.4, (48, 82)),
        (3.2, (96, 10)),
    ]),
}

LEG_KEYS = {
    "idle": (8.0, [
        (0.0, (88, 5, 92, 5)), (1.5, (87, 8, 93, 5)), (3.0, (88, 5, 91, 9)),
        (4.5, (87, 7, 93, 6)), (6.0, (88, 5, 92, 5)), (8.0, (88, 5, 92, 5)),
    ]),
    "talk": (4.0, [
        (0.0, (88, 6, 92, 6)), (1.2, (87, 8, 93, 5)),
        (2.4, (89, 5, 91, 8)), (4.0, (88, 6, 92, 6)),
    ]),
    "point": (3.0, [
        (0.0, (90, 5, 90, 5)), (0.8, (82, 10, 98, 5)),
        (2.2, (82, 10, 98, 5)), (3.0, (90, 5, 90, 5)),
    ]),
    "think": (4.0, [
        (0.0, (88, 5, 92, 5)), (1.5, (87, 8, 93, 5)),
        (2.5, (89, 5, 91, 8)), (4.0, (88, 5, 92, 5)),
    ]),
    "victory": (2.0, [
        (0.0, (80, 20, 85, 15)), (0.5, (95, 5, 95, 5)),
        (1.0, (75, 30, 80, 25)), (1.5, (95, 5, 95, 5)),
        (2.0, (80, 20, 85, 15)),
    ]),
    "happy": (2.0, [
        (0.0, (84, 12, 88, 10)), (0.5, (92, 4, 94, 4)),
        (1.0, (82, 16, 86, 14)), (1.5, (92, 4, 94, 4)),
        (2.0, (84, 12, 88, 10)),
    ]),
    "sad": (4.0, [
        (0.0, (88, 2, 92, 2)), (2.0, (89, 6, 91, 6)), (4.0, (88, 2, 92, 2)),
    ]),
    "scared": (1.6, [
        (0.0, (86, 6, 94, 6)), (0.4, (88, 2, 92, 2)),
        (0.8, (86, 6, 94, 6)), (1.2, (88, 2, 92, 2)),
        (1.6, (86, 6, 94, 6)),
    ]),
    "error": (3.0, [
        (0.0, (90, 5, 90, 5)), (0.5, (82, 10, 98, 8)),
        (1.5, (82, 10, 98, 8)), (2.5, (90, 5, 90, 5)),
    ]),
}


def _rgb(value, fallback):
    try:
        value = str(value).strip()
        if value.startswith("#") and len(value) == 7:
            return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))
    except Exception:
        pass
    return fallback


def character_settings(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    ch = {**DEFAULT_CHARACTER, **raw}
    ch["skin"] = _rgb(ch.get("skin"), (242, 201, 160))
    ch["hair"] = _rgb(ch.get("hair"), (43, 27, 18))
    ch["shirt"] = _rgb(ch.get("shirt"), (58, 132, 255))
    ch["pants"] = _rgb(ch.get("pants"), (27, 36, 48))
    ch["shoes"] = _rgb(ch.get("shoes"), (14, 17, 22))
    ch["eye_color"] = _rgb(ch.get("eye_color"), (22, 26, 29))
    if ch.get("type") not in ("human", "robot", "animal", "fantasy", "custom"):
        ch["type"] = "human"
    if ch.get("type") == "custom" and not str(ch.get("custom_image") or "").startswith("data:image/"):
        ch["type"] = "human"
    if ch.get("gender") not in ("male", "female"):
        ch["gender"] = "male"
    if ch.get("hair_style") not in ("short", "long", "cap", "bob"):
        ch["hair_style"] = "short"
    if ch.get("accessory") not in ("none", "glasses", "headphones"):
        ch["accessory"] = "none"
    if ch.get("expression") not in ("neutral", "smile", "sad", "angry", "surprised"):
        ch["expression"] = "neutral"
    if ch.get("height") not in ("short", "normal", "tall"):
        ch["height"] = "normal"
    if ch.get("proportions") not in ("slim", "normal", "wide"):
        ch["proportions"] = "normal"
    if ch.get("pixel_style") not in ("8bit", "16bit", "detailed", "minimal"):
        ch["pixel_style"] = "16bit"
    return ch


def _rect(c, x, y, w, h, rgb, a=255):
    p = skia.Paint(AntiAlias=False)
    p.setColor(gfx.col(rgb, a))
    c.drawRect(skia.Rect.MakeXYWH(float(x), float(y), float(w), float(h)), p)


def _pixel(c, x, y, rgb, a=255):
    _rect(c, x, y, 1, 1, rgb, a)


def _draw_icon(c, name, x, y, color, scale=1, alpha=210):
    pattern = ICONS.get(name)
    if not pattern:
        return
    for row, line in enumerate(pattern):
        for col, ch in enumerate(line):
            if ch == "1":
                _rect(c, x + col * scale, y + row * scale, scale, scale, color, alpha)


def _draw_character(c, ox, oy, frame: int, ch: dict, limbs: bool = True):
    skin = ch["skin"]
    hair = ch["hair"]
    shirt = ch["shirt"]
    pants = ch["pants"]
    shoes = ch["shoes"]
    accent = tuple(gfx.ACCENT)
    dark = (18, 22, 28)
    outline = (8, 10, 14)
    skin_shadow = gfx.blend(skin, (0, 0, 0), 0.16)
    shirt_shadow = gfx.blend(shirt, (0, 0, 0), 0.20)
    shirt_light = gfx.blend(shirt, (255, 255, 255), 0.18)
    pants_light = gfx.blend(pants, (255, 255, 255), 0.12)
    ctype = ch.get("type", "human")
    style = ch.get("pixel_style", "16bit")
    gender = ch.get("gender", "male")
    eye = ch.get("eye_color", dark)
    expression = ch.get("expression", "neutral")

    if style == "8bit":
        q = lambda color: tuple((int(v) // 64) * 64 for v in color)
        skin, hair, shirt, pants = q(skin), q(hair), q(shirt), q(pants)
    if style == "minimal":
        hair = gfx.blend(hair, skin, 0.25)

    walk = frame in (4, 5, 6, 7)
    talk = frame in (2, 3)
    point = frame in (8, 17)
    point_alt = frame == 17
    wave = frame in (9, 18)
    wave_alt = frame == 18
    sad = frame in (10, 24)
    sad_alt = frame == 24
    happy = frame in (11, 19)
    happy_alt = frame == 19
    think = frame in (12, 20)
    think_alt = frame == 20
    scared = frame in (13, 25)
    scared_alt = frame == 25
    show = frame in (14, 22)
    show_alt = frame == 22
    victory = frame in (15, 21)
    victory_alt = frame == 21
    error = frame in (16, 23)
    error_alt = frame == 23
    blink = frame == 1

    slim = ch.get("proportions") == "slim"
    wide = ch.get("proportions") == "wide"
    body_x = 14 if slim else 11 if wide else 12
    body_w = 12 if slim else 18 if wide else 16
    if gender == "female":
        body_x += 1
        body_w = max(10, body_w - 2)
    leg_l = 14 if slim else 12 if wide else 13
    leg_r = 22 if slim else 24 if wide else 21

    if ctype == "animal":
        # tail
        _rect(c, ox + 27, oy + 35, 11, 5, outline)
        _rect(c, ox + 34, oy + 31, 5, 8, outline)
        _rect(c, ox + 28, oy + 36, 9, 3, skin)
        _rect(c, ox + 35, oy + 32, 3, 6, skin)
        _rect(c, ox + 36, oy + 33, 1, 3, gfx.blend(skin, (255, 255, 255), 0.22))

    if limbs:
        if walk:
            left = (frame - 4) in (0, 1)
            leg_l += 2 if left else 0
            leg_r -= 2 if left else 0
        leg_w = 5 if slim else 6
        _rect(c, ox + leg_l - 1, oy + 41, leg_w + 2, 14, outline)
        _rect(c, ox + leg_r - 1, oy + 41, leg_w + 2, 14, outline)
        _rect(c, ox + leg_l - 2, oy + 53, 9, 6, outline)
        _rect(c, ox + leg_r - 2, oy + 53, 9, 6, outline)
        _rect(c, ox + leg_l, oy + 42, leg_w, 12, pants)
        _rect(c, ox + leg_r, oy + 42, leg_w, 12, pants)
        _rect(c, ox + leg_l, oy + 44, 1, 8, pants_light)
        _rect(c, ox + leg_r, oy + 44, 1, 8, pants_light)
        _rect(c, ox + leg_l - 1, oy + 54, 7, 4, shoes)
        _rect(c, ox + leg_r - 1, oy + 54, 7, 4, shoes)
        _rect(c, ox + leg_l, oy + 55, 3, 1, gfx.blend(shoes, (255, 255, 255), 0.18))
        _rect(c, ox + leg_r, oy + 55, 3, 1, gfx.blend(shoes, (255, 255, 255), 0.18))
        _rect(c, ox + leg_l, oy + 57, 5, 1, gfx.blend(shoes, (255, 255, 255), 0.10))
        _rect(c, ox + leg_r, oy + 57, 5, 1, gfx.blend(shoes, (255, 255, 255), 0.10))

    # body
    _rect(c, ox + body_x - 1, oy + 21, body_w + 2, 22, outline)
    _rect(c, ox + body_x, oy + 21, body_w, 1, gfx.blend(shirt, (255, 255, 255), 0.10))
    _rect(c, ox + body_x, oy + 22, body_w, 20, shirt)
    _rect(c, ox + body_x, oy + 22, body_w, 3, shirt_light)
    _rect(c, ox + body_x + body_w - 2, oy + 25, 2, 15, shirt_shadow)
    # collar, buttons, pockets and belt
    _rect(c, ox + body_x + 3, oy + 22, max(3, body_w - 6), 1,
          gfx.blend(shirt, (255, 255, 255), 0.35))
    _rect(c, ox + body_x + body_w // 2 - 1, oy + 25, 1, 1, shirt_shadow)
    _rect(c, ox + body_x + body_w // 2 - 1, oy + 30, 1, 1, shirt_shadow)
    _rect(c, ox + body_x + 2, oy + 33, 3, 1, shirt_shadow)
    _rect(c, ox + body_x + body_w - 5, oy + 33, 3, 1, shirt_shadow)
    _rect(c, ox + body_x, oy + 38, body_w, 2, outline)
    _rect(c, ox + body_x + body_w // 2 - 1, oy + 38, 2, 2, accent)
    # jacket / vest detail — reads as tailoring even at 40x60
    jacket = gfx.blend(shirt, (10, 12, 16), 0.55)
    jacket_light = gfx.blend(jacket, (255, 255, 255), 0.10)
    _rect(c, ox + body_x, oy + 22, 3, 18, jacket)
    _rect(c, ox + body_x + body_w - 3, oy + 22, 3, 18, jacket)
    _rect(c, ox + body_x + 3, oy + 22, 1, 6, jacket_light)
    _rect(c, ox + body_x + body_w - 4, oy + 22, 1, 6, jacket_light)
    _rect(c, ox + body_x + 4, oy + 29, 1, 9, jacket)
    _rect(c, ox + body_x + body_w - 5, oy + 29, 1, 9, jacket)
    _rect(c, ox + body_x + 4, oy + 30, 2, 2, accent)
    _pixel(c, ox + body_x + 4, oy + 30, (255, 255, 255), 170)
    _rect(c, ox + body_x + 4, oy + 21, max(2, body_w - 8), 2, skin_shadow)
    if style == "detailed":
        _rect(c, ox + body_x + 2, oy + 27, 1, 9, gfx.blend(shirt, (0, 0, 0), 0.22))

    # arms
    if limbs:
        if point or show:
            dy = 3 if point_alt else 0
            _rect(c, ox + body_x + body_w - 2, oy + 21 + dy, 12, 4, shirt)
            _rect(c, ox + body_x + body_w + 8, oy + 20 + dy, 4, 4, skin)
            if show:
                lift = -3 if show_alt else 0
                _rect(c, ox + body_x + body_w + 10, oy + 18 + lift, 5, 5, (255, 198, 86))
                _rect(c, ox + body_x + body_w + 11, oy + 19 + lift, 3, 3, (255, 255, 220))
            _rect(c, ox + body_x - 5, oy + 22, 6, 15, shirt)
            _rect(c, ox + body_x - 5, oy + 35, 6, 5, skin)
            _rect(c, ox + body_x - 5, oy + 22, 1, 3, shirt_light)
            _rect(c, ox + body_x - 1, oy + 22, 3, 3, shirt)
            _rect(c, ox + body_x - 6, oy + 32, 5, 2, (18, 22, 28))
            _rect(c, ox + body_x - 5, oy + 32, 1, 1, accent, 220)
        elif wave or happy or victory or scared:
            lift = 4 if wave_alt else 0
            _rect(c, ox + body_x + body_w - 2, oy + 12 + lift, 4, 13, shirt)
            _rect(c, ox + body_x + body_w - 1, oy + 6 + lift, 5, 7, skin)
            _rect(c, ox + body_x - 6, oy + 25, 5, 12, shirt)
            _rect(c, ox + body_x - 6, oy + 36, 5, 4, skin)
            _rect(c, ox + body_x - 6, oy + 32, 5, 2, (18, 22, 28))
            _rect(c, ox + body_x - 5, oy + 32, 1, 1, accent, 220)
            left_up = (victory and not victory_alt) or happy_alt or scared_alt
            if left_up:
                _rect(c, ox + body_x - 5, oy + 12, 5, 15, shirt)
                _rect(c, ox + body_x - 6, oy + 6, 6, 7, skin)
                _rect(c, ox + body_x - 6, oy + 8, 1, 1, skin_shadow)
                _rect(c, ox + body_x - 6, oy + 10, 1, 1, skin_shadow)
                _rect(c, ox + body_x - 1, oy + 20, 3, 4, shirt)
            elif victory_alt:
                _rect(c, ox + body_x - 5, oy + 19, 5, 15, shirt)
                _rect(c, ox + body_x - 6, oy + 14, 6, 7, skin)
                _rect(c, ox + body_x - 1, oy + 21, 3, 3, shirt)
        elif think:
            hand_y = 6 if think_alt else 10
            _rect(c, ox + body_x + body_w - 2, oy + 16, 7, 4, shirt)
            _rect(c, ox + body_x + body_w + 3, oy + hand_y, 4, 8, skin)
            _rect(c, ox + body_x - 5, oy + 22, 6, 15, shirt)
            _rect(c, ox + body_x - 5, oy + 35, 6, 5, skin)
            _rect(c, ox + body_x - 5, oy + 22, 1, 3, shirt_light)
            _rect(c, ox + body_x - 1, oy + 22, 3, 3, shirt)
            _rect(c, ox + body_x - 6, oy + 32, 5, 2, (18, 22, 28))
            _rect(c, ox + body_x - 5, oy + 32, 1, 1, accent, 220)
        elif sad:
            drop = 2 if sad_alt else 0
            _rect(c, ox + body_x - 6, oy + 28 + drop, 5, 12, shirt)
            _rect(c, ox + body_x - 6, oy + 38 + drop, 5, 4, skin)
            _rect(c, ox + body_x + body_w + 1, oy + 28 + drop, 5, 12, shirt)
            _rect(c, ox + body_x + body_w + 1, oy + 38 + drop, 5, 4, skin)
        elif walk:
            swing = 2 if (frame - 4) in (0, 1) else -2
            _rect(c, ox + body_x - 6, oy + 24 + swing, 5, 12, shirt)
            _rect(c, ox + body_x + body_w + 1, oy + 24 - swing, 5, 12, shirt)
        else:
            _rect(c, ox + body_x - 5, oy + 22, 6, 14, shirt)
            _rect(c, ox + body_x + body_w - 1, oy + 22, 6, 14, shirt)
            _rect(c, ox + body_x - 5, oy + 33, 6, 5, skin)
            _rect(c, ox + body_x + body_w - 1, oy + 33, 6, 5, skin)
            _rect(c, ox + body_x - 5, oy + 22, 1, 3, shirt_light)
            _rect(c, ox + body_x + body_w + 4, oy + 22, 1, 3, shirt_light)
            _rect(c, ox + body_x - 1, oy + 22, 3, 3, shirt)
            _rect(c, ox + body_x + body_w - 2, oy + 22, 3, 3, shirt)
            _rect(c, ox + body_x - 5, oy + 31, 6, 2, (18, 22, 28))
            _rect(c, ox + body_x - 4, oy + 31, 1, 1, accent, 220)

    # head — rounded skull, soft jaw, friendly face
    head_x = 12 if not wide else 11
    head_y = 4
    head_w = 16 if not wide else 18
    head_h = 17
    _rect(c, ox + head_x + 2, oy + head_y - 1, head_w - 4, 1, outline)
    _rect(c, ox + head_x + 1, oy + head_y, head_w - 2, 1, outline)
    _rect(c, ox + head_x, oy + head_y + 1, head_w, head_h - 2, outline)
    _rect(c, ox + head_x + 1, oy + head_y + head_h - 1, head_w - 2, 1, outline)
    _rect(c, ox + head_x + 2, oy + head_y, head_w - 4, 1, skin)
    _rect(c, ox + head_x + 1, oy + head_y + 1, head_w - 2, 1, skin)
    _rect(c, ox + head_x, oy + head_y + 2, head_w, head_h - 4, skin)
    _rect(c, ox + head_x + 1, oy + head_y + head_h - 2, head_w - 2, 1, skin)
    _rect(c, ox + head_x + 1, oy + head_y + head_h - 3, head_w - 2, 1, skin_shadow, 100)
    _rect(c, ox + head_x + head_w - 3, oy + head_y + 1, 2, head_h - 4, skin_shadow, 45)
    # ears and nose
    _rect(c, ox + head_x - 1, oy + head_y + 7, 2, 3, skin_shadow)
    _rect(c, ox + head_x + head_w - 1, oy + head_y + 7, 2, 3, skin_shadow)
    if ctype in ("human", "fantasy"):
        _rect(c, ox + head_x + 7, oy + head_y + 10, 1, 2, skin_shadow)
        _rect(c, ox + head_x + 5, oy + head_y + 9, 5, 1, gfx.blend(skin, (0, 0, 0), 0.06))

    if ctype == "robot":
        _rect(c, ox + 12, oy + 5, 16, 16, skin)
        _rect(c, ox + 13, oy + 9, 14, 5, dark)
        _rect(c, ox + 15, oy + 11, 3, 2, eye)
        _rect(c, ox + 23, oy + 11, 3, 2, eye)
        _rect(c, ox + 18, oy + 17, 4, 2, dark)
        _rect(c, ox + 19, oy + 0, 2, 5, accent)
        _rect(c, ox + 18, oy - 1, 4, 2, accent)
        _rect(c, ox + 14, oy + 24, 12, 4, gfx.blend(shirt, (255, 255, 255), 0.2))
        _rect(c, ox + 18, oy + 27, 4, 2, accent)
        # side panels
        _rect(c, ox + 8, oy + 10, 4, 8, gfx.blend(skin, (0, 0, 0), 0.2))
        _rect(c, ox + 28, oy + 10, 4, 8, gfx.blend(skin, (0, 0, 0), 0.2))
        _rect(c, ox + 13, oy + 10, 1, 1, (245, 255, 255))
        _rect(c, ox + 18, oy + 27, 4, 2, accent)
        _rect(c, ox + 19, oy + 27, 2, 1, (245, 255, 255))
    elif ctype == "animal":
        # ears
        _rect(c, ox + 10, oy + 1, 5, 6, skin)
        _rect(c, ox + 25, oy + 1, 5, 6, skin)
        _rect(c, ox + 11, oy + 2, 3, 4, gfx.blend(skin, (255, 255, 255), 0.2))
        _rect(c, ox + 26, oy + 2, 3, 4, gfx.blend(skin, (255, 255, 255), 0.2))
        # muzzle
        _rect(c, ox + 16, oy + 15, 8, 6, gfx.blend(skin, (255, 255, 255), 0.35))
        _rect(c, ox + 19, oy + 16, 3, 2, dark)
        _rect(c, ox + 18, oy + 19, 5, 1, dark)
        # fur tuft
        _rect(c, ox + 12, oy + 3, 16, 3, hair)
        _rect(c, ox + 13, oy + 1, 5, 3, hair)
        _rect(c, ox + 14, oy + 3, 10, 1, gfx.blend(hair, (255, 255, 255), 0.24))
        _rect(c, ox + 17, oy + 16, 6, 1, gfx.blend(skin, (0, 0, 0), 0.10))
        # eyes
        _rect(c, ox + 14, oy + 11, 3, 3, eye)
        _rect(c, ox + 23, oy + 11, 3, 3, eye)
        _rect(c, ox + 15, oy + 12, 1, 1, (245, 245, 255))
        _rect(c, ox + 24, oy + 12, 1, 1, (245, 245, 255))
    elif ctype == "fantasy":
        # pointed ears / antenna
        _rect(c, ox + 7, oy + 8, 5, 3, skin)
        _rect(c, ox + 28, oy + 8, 5, 3, skin)
        _rect(c, ox + 18, oy - 2, 4, 4, accent)
        _rect(c, ox + 19, oy - 4, 2, 3, accent)
        _rect(c, ox + 15, oy + 11, 2, 2, eye)
        _rect(c, ox + 23, oy + 11, 2, 2, eye)
        _rect(c, ox + 15, oy + 11, 1, 1, (245, 255, 255))
        _rect(c, ox + 23, oy + 11, 1, 1, (245, 255, 255))
        _rect(c, ox + 18, oy - 5, 2, 1, tuple(gfx.HIGHLIGHT))
        _rect(c, ox + 18, oy + 16, 4, 1, dark)
    else:
        # human hair
        hair_style = ch.get("hair_style")
        if hair_style == "cap":
            _rect(c, ox + 11, oy + 2, 18, 6, accent)
            _rect(c, ox + 9, oy + 7, 22, 3, accent)
            _rect(c, ox + 12, oy + 3, 8, 1, gfx.blend(accent, (255, 255, 255), 0.2))
        else:
            _rect(c, ox + 12, oy + 2, 16, 4, hair)
            _rect(c, ox + 11, oy + 5, 3, 9 if hair_style != "bob" else 13, hair)
            _rect(c, ox + 26, oy + 5, 3, 9 if hair_style != "bob" else 13, hair)
            if hair_style == "long":
                _rect(c, ox + 10, oy + 12, 3, 10, hair)
                _rect(c, ox + 27, oy + 12, 3, 10, hair)
            # soft fringe, kept above the eyes
            _rect(c, ox + 13, oy + 4, 6, 2, hair)
            _rect(c, ox + 19, oy + 3, 7, 3, hair)
            _rect(c, ox + 13, oy + 3, 5, 1, gfx.blend(hair, (255, 255, 255), 0.22))
            _rect(c, ox + 24, oy + 4, 1, 5, gfx.blend(hair, (255, 255, 255), 0.10))
        # friendly eyebrows, not an angry monobrow
        brow = gfx.blend(hair, (18, 22, 28), 0.35)
        _rect(c, ox + 14, oy + 9, 3, 1, brow, 210)
        _rect(c, ox + 22, oy + 9, 3, 1, brow, 210)
        # eyes
        if blink:
            _rect(c, ox + 15, oy + 12, 2, 1, skin_shadow)
            _rect(c, ox + 23, oy + 12, 2, 1, skin_shadow)
        elif scared or expression == "surprised":
            _rect(c, ox + 14, oy + 10, 4, 4, (250, 250, 255))
            _rect(c, ox + 15, oy + 11, 2, 2, eye)
            _rect(c, ox + 22, oy + 10, 4, 4, (250, 250, 255))
            _rect(c, ox + 23, oy + 11, 2, 2, eye)
        elif sad or expression == "sad":
            _rect(c, ox + 15, oy + 11, 2, 2, eye)
            _rect(c, ox + 23, oy + 11, 2, 2, eye)
        elif think or expression == "angry":
            _rect(c, ox + 15, oy + 11, 2, 2, eye)
            _rect(c, ox + 23, oy + 11, 2, 2, eye)
        else:
            _rect(c, ox + 15, oy + 11, 2, 2, eye)
            _rect(c, ox + 23, oy + 11, 2, 2, eye)
        if not blink and not (scared or expression == "surprised"):
            _pixel(c, ox + 15, oy + 11, (255, 255, 255), 240)
            _pixel(c, ox + 23, oy + 11, (255, 255, 255), 240)
        if gender == "female" and not blink:
            _rect(c, ox + 14, oy + 9, 4, 1, dark)
            _rect(c, ox + 22, oy + 9, 4, 1, dark)

    # mouth / expression (human and fantasy; robot/animal handled above)
    if ctype in ("human", "fantasy"):
        if talk or scared:
            _rect(c, ox + 17, oy + 17, 3, 2, dark)
            _pixel(c, ox + 18, oy + 18, (176, 88, 94), 220)
        elif happy or victory or expression == "smile":
            _rect(c, ox + 17, oy + 17, 4, 1, dark)
            _pixel(c, ox + 16, oy + 16, dark, 220)
            _pixel(c, ox + 21, oy + 16, dark, 220)
            _pixel(c, ox + 18, oy + 17, (250, 248, 232), 220)
            _rect(c, ox + 18, oy + 18, 2, 1, gfx.blend(skin, (92, 34, 44), 0.28), 180)
        elif sad or expression == "sad":
            _rect(c, ox + 17, oy + 18, 4, 1, dark)
            _pixel(c, ox + 16, oy + 17, dark, 220)
            _pixel(c, ox + 21, oy + 17, dark, 220)
        elif expression == "surprised":
            _rect(c, ox + 18, oy + 17, 2, 2, dark)
            _pixel(c, ox + 18, oy + 18, (220, 90, 100), 220)
        elif expression == "angry":
            _rect(c, ox + 17, oy + 17, 4, 1, dark)
            _rect(c, ox + 15, oy + 8, 4, 1, dark)
            _rect(c, ox + 23, oy + 8, 4, 1, dark)
        else:
            _rect(c, ox + 17, oy + 17, 4, 1, dark)
            _rect(c, ox + 18, oy + 18, 2, 1, gfx.blend(skin, (0, 0, 0), 0.12), 90)

    # accessory
    if ctype in ("human", "fantasy"):
        if ch.get("accessory") == "glasses":
            # thin wireframe glasses that leave the eyes readable
            _rect(c, ox + 14, oy + 10, 4, 4, dark)
            _rect(c, ox + 15, oy + 11, 2, 2, (220, 235, 245))
            _rect(c, ox + 22, oy + 10, 4, 4, dark)
            _rect(c, ox + 23, oy + 11, 2, 2, (220, 235, 245))
            _rect(c, ox + 18, oy + 11, 4, 1, dark)
        elif ch.get("accessory") == "headphones":
            _rect(c, ox + 9, oy + 5, 22, 3, dark)
            _rect(c, ox + 7, oy + 8, 4, 9, dark)
            _rect(c, ox + 29, oy + 8, 4, 9, dark)
            _rect(c, ox + 8, oy + 11, 2, 4, accent)
            _rect(c, ox + 30, oy + 11, 2, 4, accent)

    if error:
        dy = -2 if error_alt else 0
        _rect(c, ox + 18, oy - 4 + dy, 2, 7, (255, 92, 92))
        _rect(c, ox + 15, oy - 1 + dy, 8, 2, (255, 92, 92))
        if error_alt:
            _rect(c, ox + 24, oy - 3, 2, 2, (255, 198, 86))
    if victory:
        _rect(c, ox + 18, oy - 3, 2, 2, (255, 198, 86))
        _rect(c, ox + 15, oy - 5, 3, 3, (255, 198, 86))
        if victory_alt:
            _rect(c, ox + 22, oy - 5, 2, 2, (255, 198, 86))


def build_sprite_sheet(character: dict, path: Path, limbs: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = SHEET_FRAMES if limbs else 1
    surf = skia.Surface(FRAME_W * frames, FRAME_H)
    c = surf.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    for frame in range(frames):
        _draw_character(c, frame * FRAME_W, 0, frame, character, limbs=limbs)
    surf.makeImageSnapshot().save(str(path), skia.kPNG)
    return path


def _default_visual(kind: str, profile: dict | None = None) -> str:
    if profile:
        mapped = profile.get("visual_by_kind", {}).get(kind)
        if mapped:
            return mapped
        return profile.get("visual", "room")
    return {
        "hook": "room", "cta": "room", "statement": "room",
        "checklist": "board", "compare": "board", "timeline": "board",
        "chart": "chart", "stat": "chart", "bars": "chart",
        "dashboard": "terminal", "terminal": "terminal",
        "diagram": "phone", "notification": "phone", "quote": "phone",
    }.get(kind, "room")


# Smart Money Concept explainers get a real teaching chart instead of generic
# candles: liquidity sweep, order block, imbalance, market structure.
SMC_GATE = (
    "smart money", "smc", "ликвидн", "ордер-блок", "ордер блок", "ордерблок",
    "имбаланс", "слом структуры", "higher high", "higher low", "order block",
)
SMC_VARIANTS = (
    ("imbalance", ("имбаланс", "пустот", "разрыв", "fvg", " gap", "gap ")),
    ("ob", ("ордер-блок", "ордер блок", "ордерблок", "order block", " ob", "ob ")),
    ("sweep", ("ликвидн", "стоп", "снима", "сносит", "sweep", "liq")),
    ("structure", ("структур", "слом", "higher", "bos", "тренд")),
)


def smc_variant_for_text(text: str) -> str | None:
    low = " " + str(text or "").lower().replace("ё", "е") + " "
    if not any(key in low for key in SMC_GATE):
        return None
    for name, keys in SMC_VARIANTS:
        if any(key in low for key in keys):
            return name
    return None


def _default_animation(kind: str, has_text: bool) -> str:
    if kind in ("hook", "cta"):
        return "wave"
    if kind in ("chart", "stat", "bars"):
        return "point"
    if kind == "timeline":
        return "walk"
    return "talk" if has_text else "idle"


def auto_animation(text: str, kind: str) -> str:
    low = str(text or "").lower()
    if any(w in low for w in ("ошиб", "убыт", "минус", "слил", "потер", "провал", "наруш", "упал")):
        return "error" if any(w in low for w in ("ошиб", "провал", "наруш")) else "sad"
    if any(w in low for w in ("прибыл", "заработ", "успех", "вырос", "плюс", "хорош", "побед")):
        return "victory" if kind == "cta" else "happy"
    if any(w in low for w in ("почему", "разбер", "сложн", "дума", "вопрос", "причин")):
        return "think"
    if any(w in low for w in ("опас", "страх", "паник", "риск", "боишься")):
        return "scared"
    if any(w in low for w in ("смотри", "график", "схем", "показ", "указ", "сравн")):
        return "point"
    if any(w in low for w in ("предмет", "интерфейс", "кнопк", "экран", "телефон")):
        return "show"
    if any(w in low for w in ("объясн", "как это работает", "шаг", "механизм")):
        return "explain"
    if any(w in low for w in ("не знаю", "загад", "непонят", "сложно понять")):
        return "shrug"
    if any(w in low for w in ("представь", "перед тобой", "вот что", "вот как")):
        return "present"
    if any(w in low for w in ("рекоменд", "лучше", "топ", "совет", "стоит попроб")):
        return "thumbs_up"
    return "talk" if low.strip() else "idle"


class PixelRenderer:
    def __init__(self, plan: dict, settings: dict, workdir: Path):
        self.plan = plan
        self.settings = settings
        self.topic = detect_topic(plan)
        forced_topic = str(settings.get("pixel_topic") or "auto")
        if forced_topic in TOPIC_PROFILES:
            self.topic = forced_topic
        self.profile = TOPIC_PROFILES.get(self.topic, TOPIC_PROFILES["story"])
        self.workdir = workdir
        gfx.set_theme(settings.get("style", "tech_blue"))
        self.character = character_settings(settings.get("character"))
        self.custom_image = None
        custom = str(self.character.get("custom_image") or "")
        if self.character.get("type") == "custom" and custom.startswith("data:image/") and ";base64," in custom:
            try:
                raw = base64.b64decode(custom.split(",", 1)[1])
                self.custom_image = skia.Image.open(io.BytesIO(raw))
            except Exception:
                self.custom_image = None
        if self.custom_image is not None:
            self.sheet_path = None
            self.sheet = None
        else:
            self.sheet_path = build_sprite_sheet(
                self.character, workdir / "character_body.png", limbs=False
            )
            self.sheet = skia.Image.open(str(self.sheet_path))
        self.quality = str(settings.get("quality") or "quality")
        if self.quality not in ("fast", "quality", "ultra"):
            self.quality = "quality"
        self.text_scale = 4 / 3 if self.quality == "ultra" else 1.0
        self.out_w = int(round(config.W * self.text_scale))
        self.out_h = int(round(config.H * self.text_scale))
        self.low = skia.Surface(SW, SH)
        self.full = skia.Surface(self.out_w, self.out_h)
        self.nearest = skia.SamplingOptions(skia.FilterMode.kNearest)
        self.linear = skia.SamplingOptions(skia.FilterMode.kLinear)
        self.starts = [float(s.get("start", 0)) for s in plan.get("scenes", [])]
        self.duration = float(plan.get("duration", 0) or 0)
        self._caption = render.Renderer(
            {"title": plan.get("title", ""), "scenes": [], "phrases": [], "duration": 1},
            settings, fast=False,
        )
        self._caption._scrim = self._caption._make_scrim()
        self.audio_env: list[float] = []
        self.vignette = None
        self.grain: list = []
        try:
            self.vignette = gfx.make_vignette()
        except Exception:
            self.vignette = None
        try:
            self.grain = gfx.make_grain(1, (540, 960), seed=round(time.time()) % 997)
        except Exception:
            self.grain = []
        self.grain_paint = skia.Paint()
        self.grain_paint.setAlphaf(0.55)

    def set_audio(self, path: Path) -> None:
        """Voice envelope per video frame — drives mouth, head and equalizer."""
        try:
            with wave.open(str(path), "rb") as w:
                sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
                raw = w.readframes(n)
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch).mean(axis=1)
            step = max(1, int(sr / config.FPS))
            frames = max(1, len(x) // step)
            env = np.array([
                float(np.sqrt(np.mean(x[i * step:(i + 1) * step] ** 2)))
                for i in range(frames)
            ], dtype=np.float32)
            if env.size:
                env = np.convolve(env, np.ones(3, dtype=np.float32) / 3, mode="same")
                peak = float(np.percentile(env, 95)) or 1.0
                env = np.clip(env / (peak * 1.08), 0.0, 1.0)
            out: list[float] = []
            level = 0.0
            for value in env:
                if value > level:
                    level = level * 0.45 + value * 0.55
                else:
                    level = level * 0.82 + value * 0.18
                out.append(level)
            self.audio_env = out
        except Exception:
            self.audio_env = []

    def _env_at(self, global_t: float) -> float:
        if not self.audio_env:
            return 0.0
        idx = int(max(0.0, global_t) * config.FPS)
        if idx >= len(self.audio_env):
            return 0.0
        return self.audio_env[idx]

    # ---------------------------------------------------------------- world
    def _palette(self):
        theme = gfx.THEME
        bg = tuple(theme.get("bg", [(8, 8, 11)])[0])
        card = tuple(theme.get("card", (16, 22, 46)))
        accent = tuple(gfx.ACCENT)
        accent2 = tuple(gfx.ACCENT2)
        highlight = tuple(gfx.HIGHLIGHT)
        good = tuple(gfx.GREEN)
        bad = tuple(gfx.BAD)
        text = tuple(gfx.TEXT)
        muted = tuple(gfx.MUTED)
        return bg, card, accent, accent2, highlight, good, bad, text, muted

    def _draw_backdrop(self, c, t, scene_index):
        """Four backdrop variants so consecutive scenes do not look identical."""
        bg, card, accent, accent2, highlight, good, bad, text, muted = self._palette()
        variant = int(scene_index) % 4
        if variant == 0:
            # night city behind the scene
            for i in range(11):
                x = (i * 37 + 13) % SW
                y = 36 + (i * 19) % 90
                a = 80 + int(80 * (0.5 + 0.5 * math.sin(t * 2.0 + i)))
                _pixel(c, x, y, highlight if i % 3 else text, a)
            _rect(c, 202, 54, 20, 18, gfx.blend(card, highlight, 0.35), 150)
            _rect(c, 206, 58, 12, 10, gfx.blend(bg, highlight, 0.55), 120)
            for b in range(9):
                bx = b * 31 - 4
                bh = 20 + (b * 17) % 48
                by = 192 - bh
                _rect(c, bx, by, 27, bh, gfx.blend(bg, accent, 0.10), 150)
                _rect(c, bx, by, 27, 2, gfx.blend(accent, (0, 0, 0), 0.3), 90)
                for wy in range(by + 7, 188, 12):
                    for wx in range(bx + 5, bx + 24, 9):
                        if (wx + wy + int(t * 2)) % 7 < 3:
                            _rect(c, wx, wy, 2, 3, highlight, 70)
        elif variant == 1:
            # neon grid / synthwave wall
            for y in range(58, 200, 18):
                _rect(c, 0, y, SW, 1, accent, 22)
            for x in range(0, SW, 24):
                _rect(c, x, 44, 1, 168, accent2, 18)
            for r in range(4):
                rr = 22 + r * 18
                _rect(c, SW // 2 - rr, 150 - rr // 3, rr * 2, 2, accent2, 24)
            for i in range(7):
                x = (i * 41 + int(t * 4)) % SW
                y = 55 + (i * 23) % 130
                _rect(c, x, y, 4, 4, highlight if i % 2 else accent2, 45)
        elif variant == 2:
            # editorial poster wall
            for i, (x, y, w, h) in enumerate(((24, 60, 62, 50), (98, 46, 44, 72), (180, 70, 64, 44))):
                _rect(c, x, y, w, h, gfx.blend(card, accent if i % 2 == 0 else accent2, 0.14), 130)
                _rect(c, x + 5, y + 5, w - 10, 4, accent if i % 2 == 0 else accent2, 55)
                for bar in range(3):
                    _rect(c, x + 5, y + 16 + bar * 9, max(8, w - 18 - bar * 7), 3, muted, 38)
            _rect(c, 18, 140, 96, 4, gfx.blend(card, (0, 0, 0), 0.2), 150)
            _rect(c, 24, 132, 6, 8, good, 80)
            _rect(c, 36, 130, 5, 10, accent2, 80)
            _rect(c, 48, 134, 7, 6, highlight, 70)
        else:
            # abstract diagonal studio panels
            for i in range(5):
                x = -30 + i * 66
                _rect(c, x, 42, 24, 168, gfx.blend(bg, accent2, 0.06 + i * 0.012), 95)
                _rect(c, x + 8, 42, 2, 168, accent, 20)
            for i in range(6):
                x = (i * 53 + int(t * 7)) % SW
                y = 52 + (i * 31) % 120
                _rect(c, x, y, 3, 3, highlight, 55)

    def _draw_sky(self, c, t, scene_index, tint, accent, accent2, highlight, text, bg):
        for i in range(16):
            u = i / 15.0
            shade = gfx.blend(gfx.blend(bg, tint, 0.05 + 0.14 * u), (0, 0, 0), 0.22 * (1.0 - u))
            _rect(c, 0, i * 16, SW, 18, shade)
        gfx.orb(c, SW * 0.52, 226, 156, tint, 24, 5)
        mx, my, mr = 218, 58, 8
        for dy in range(-mr, mr + 1):
            half = int(math.sqrt(max(0, mr * mr - dy * dy)))
            _rect(c, mx - half, my + dy, half * 2, 1, (226, 232, 214), 150)
        _rect(c, mx - 3, my - 2, 2, 2, (196, 204, 188), 120)
        _rect(c, mx + 2, my + 2, 3, 1, (196, 204, 188), 110)
        _rect(c, mx - 1, my + 5, 2, 1, (196, 204, 188), 90)
        for layer, (count, speed, alpha) in enumerate(((46, 2, 80), (24, 4, 110), (12, 7, 150))):
            for i in range(count):
                sx = (i * 73 + layer * 31 + int(t * speed)) % SW
                sy = (i * 29 + layer * 17) % 214
                tw = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 2.4 + i * 1.7 + layer))
                _pixel(c, sx, sy, highlight if i % 4 else text, int(alpha * tw))
        for i in range(3):
            cx = (i * 118 + int(t * 3.5)) % (SW + 90) - 45
            cy = 92 + i * 26
            for j in range(4):
                _rect(c, cx + j * 8, cy + (j % 2), 12, 4, gfx.blend(bg, tint, 0.26), 38)
            _rect(c, cx + 5, cy - 3, 18, 3, gfx.blend(bg, tint, 0.30), 30)

    def _draw_city(self, c, t, scene_index, tint, accent, accent2, highlight, bg):
        dx = int(math.sin(t * 0.16 + scene_index * 0.9) * 4)
        for i in range(12):
            w = 18 + (i * 7) % 14
            h = 26 + (i * 13) % 46
            x = (i * 26 + dx) % (SW + 30) - 20
            y = 208 - h
            _rect(c, x, y, w, h, gfx.blend(bg, tint, 0.10), 175)
            _rect(c, x, y, w, 2, gfx.blend(accent, (0, 0, 0), 0.3), 70)
            for wy in range(y + 6, 204, 9):
                for wx in range(x + 3, x + w - 2, 7):
                    if (wx + wy + i) % 5 < 2:
                        _rect(c, wx, wy, 2, 3, highlight, 38)
        for i in range(8):
            w = 22 + (i * 11) % 16
            h = 40 + (i * 17) % 58
            x = (i * 39 + dx * 2) % (SW + 40) - 25
            y = 210 - h
            _rect(c, x, y, w, h, gfx.blend(gfx.blend(bg, tint, 0.17), (0, 0, 0), 0.18), 215)
            _rect(c, x, y, w, 2, gfx.blend(accent, (0, 0, 0), 0.25), 90)
            for wy in range(y + 6, 204, 11):
                for wx in range(x + 4, x + w - 3, 9):
                    if (wx * 3 + wy + i) % 7 < 3:
                        _rect(c, wx, wy, 3, 3, highlight if i % 3 else accent2, 50)
            _rect(c, x + w // 2, max(0, y - 9), 1, 9, gfx.blend(tint, (0, 0, 0), 0.2), 130)
            _pixel(c, x + w // 2, max(0, y - 10), (255, 96, 96),
                   90 + int(60 * (0.5 + 0.5 * math.sin(t * 5 + i))))
            if i in (1, 4, 6):
                col = accent2 if i % 2 else accent
                _rect(c, x + 2, y + 10, 2, max(2, h - 18), col, 40)
                _rect(c, x + 2, y + 10, 2, 2, (255, 255, 255), 70)
        drone_x = int(t * 11 + scene_index * 47) % (SW + 20) - 10
        drone_y = 68 + int(math.sin(t * 1.7) * 6)
        _rect(c, drone_x, drone_y, 3, 1, (10, 12, 16), 200)
        _pixel(c, drone_x - 1, drone_y, (255, 80, 80), 160)
        _pixel(c, drone_x + 3, drone_y, (80, 220, 255), 160)

    def _draw_beams(self, c, t, accent2, highlight):
        for i in range(3):
            alpha = 4 + i * 2
            for y in range(54, 340, 6):
                x = 148 + i * 26 + int((y - 54) * 0.42)
                _rect(c, x, y, 12 + i * 5, 6, accent2 if i % 2 else highlight, alpha)

    def _draw_floor(self, c, t, scene_index, tint, accent, accent2, highlight):
        for i in range(-2, 9):
            for step in range(10):
                u = step / 9.0
                x = SW / 2 + (i * 42 - SW / 2) * (0.15 + 0.85 * u)
                y = 340 + 140 * u
                _rect(c, x, y, 1, 4, accent, 9)
        for y in range(350, 480, 14):
            _rect(c, 0, y, SW, 1, accent, 9)
        for i in range(4):
            y = 392 + i * 20
            _rect(c, 26 + i * 16, y, 74 - i * 8, 2, tint, 16)
            _rect(c, 150 - i * 10, y + 6, 56 + i * 10, 1, accent2, 13)
        for i in range(3):
            _rect(c, 0, 318 + i * 7, SW, 7, gfx.blend(tint, (0, 0, 0), 0.4), 12)

    def _draw_foreground(self, c, t, scene_index, anim, env, accent, accent2, highlight):
        for i in range(18):
            x = (i * 47 + int(t * (3 + i % 4))) % SW
            y = (i * 31 + int(t * (2 + i % 3))) % 342
            a = 34 + (i * 17) % 86
            if env > 0.4 and abs(x - SW / 2) < 70:
                a += 30
            _pixel(c, x, y, highlight if i % 3 else accent2, a)
        if anim in ("sad", "error"):
            for i in range(16):
                x = (i * 41 + int(t * 70)) % SW
                y = (i * 53 + int(t * 120)) % 480
                _rect(c, x, y, 1, 4, highlight, 30)
        if anim in ("victory", "happy"):
            for i in range(14):
                x = (i * 37 + int(t * 20)) % SW
                y = (i * 43 + int(t * 35)) % 300
                _rect(c, x, y, 2, 2, (accent, accent2, highlight)[i % 3], 80)

    def _draw_face_overlay(self, c, x, y, scale, ch, t, anim, env, scene_index, yaw=0.0):
        if ch.get("type") not in ("human", "fantasy"):
            return
        s = scale
        head_x = 12.0
        eye_y = 11.0
        shift = int(round(yaw * 1.5))
        # Repaint only the mouth area, not the whole lower face. The old wide
        # patch made the character look like a flat mask.
        _rect(c, x + (head_x + 4) * s, y + 16.2 * s, 8 * s, 2.8 * s,
              ch["skin"], 255)
        eye1, eye2 = head_x + 3 + shift, head_x + 11 + shift
        phase = (t + scene_index * 0.7) % 4.4
        blink = phase < 0.13
        if blink:
            # close the sprite's own eyes for one or two frames
            _rect(c, x + (head_x + 2) * s, y + 11 * s, 4 * s, 2 * s,
                  ch["skin"], 255)
            _rect(c, x + (head_x + 10) * s, y + 11 * s, 4 * s, 2 * s,
                  ch["skin"], 255)
            _rect(c, x + (head_x + 3) * s, y + 12 * s, 2 * s, 1 * s,
                  gfx.blend(ch["skin"], (0, 0, 0), 0.18), 200)
            _rect(c, x + (head_x + 11) * s, y + 12 * s, 2 * s, 1 * s,
                  gfx.blend(ch["skin"], (0, 0, 0), 0.18), 200)
        brow_y = 8.0 if anim not in ("scared", "surprise") else 7.0
        brow = (18, 22, 28)
        if anim in ("error", "scared", "surprise"):
            _rect(c, x + (eye1 - 1) * s, y + brow_y * s, 4 * s, 1 * s, brow, 220)
            _rect(c, x + (eye2 - 1) * s, y + brow_y * s, 4 * s, 1 * s, brow, 220)
        elif anim in ("think", "sad"):
            _rect(c, x + eye1 * s, y + (brow_y + 1) * s, 3 * s, 1 * s, brow, 200)
            _rect(c, x + (eye2 - 1) * s, y + brow_y * s, 3 * s, 1 * s, brow, 200)
        mouth_x = head_x + 5 + shift
        mouth_y = 17.0
        dark = (18, 22, 28)
        lip = gfx.blend(ch["skin"], (92, 34, 44), 0.30)
        if anim in ("victory", "happy", "thumbs_up") or ch.get("expression") == "smile":
            # a compact five-pixel smile with lifted corners and a lower lip
            _pixel(c, x + (mouth_x - 1) * s, y + (mouth_y - 0.2) * s, dark, 230)
            _rect(c, x + mouth_x * s, y + (mouth_y + 0.35) * s, 4 * s, 1 * s,
                  dark, 245)
            _pixel(c, x + (mouth_x + 4) * s, y + (mouth_y - 0.2) * s, dark, 230)
            _rect(c, x + (mouth_x + 1) * s, y + (mouth_y + 1.25) * s, 2 * s, 1 * s,
                  lip, 185)
            _pixel(c, x + (mouth_x + 1) * s, y + (mouth_y + 0.35) * s,
                   (250, 248, 232), 220)
        elif anim in ("sad", "facepalm") or ch.get("expression") == "sad":
            _pixel(c, x + (mouth_x - 1) * s, y + (mouth_y + 1) * s, dark, 220)
            _rect(c, x + mouth_x * s, y + mouth_y * s, 3 * s, 1 * s, dark, 230)
            _pixel(c, x + (mouth_x + 3) * s, y + (mouth_y + 1) * s, dark, 220)
            _rect(c, x + (mouth_x + 1) * s, y + (mouth_y - 1) * s, 1 * s, 1 * s,
                  lip, 140)
        elif anim in ("scared", "surprise") or ch.get("expression") == "surprised":
            _rect(c, x + (mouth_x + 1) * s, y + (mouth_y - 0.5) * s, 1 * s, 2 * s,
                  dark, 240)
            _pixel(c, x + (mouth_x + 1) * s, y + (mouth_y + 1) * s,
                   (150, 66, 72), 220)
        elif env > 0.08:
            mh = 1 + int(env * 1.8)
            _rect(c, x + mouth_x * s, y + (mouth_y - 0.6) * s, 3 * s, 1 * s,
                  lip, 205)
            _rect(c, x + mouth_x * s, y + mouth_y * s, 3 * s, mh * s,
                  (42, 18, 26), 245)
            if mh > 1:
                _rect(c, x + (mouth_x + 1) * s, y + (mouth_y + mh - 1) * s,
                      1 * s, 1 * s, (176, 88, 94), 225)
                _pixel(c, x + (mouth_x + 1) * s, y + mouth_y * s,
                       (238, 232, 220), 150)
        else:
            _rect(c, x + mouth_x * s, y + mouth_y * s, 3 * s, 1 * s, dark, 235)
            _rect(c, x + (mouth_x + 1) * s, y + (mouth_y + 1) * s, 1 * s, 1 * s,
                  lip, 150)
        # nose/chin live in the sprite; only add expression brows, mouth and blush here
        if anim in ("scared", "error"):
            _rect(c, x + (head_x + 14) * s, y + 9 * s, 1 * s, 2 * s, (120, 220, 255), 170)
        if ch.get("accessory") == "glasses":
            gx = head_x + 3 + shift + int((math.sin(t * 2.4) + 1) * 1.5)
            _pixel(c, x + gx * s, y + 11 * s, (255, 255, 255), 150)
        hair = ch.get("hair")
        if hair:
            sway = int(round(math.sin(t * 2.2 + scene_index) * 1.2 + yaw * 1.5))
            _rect(c, x + (head_x - 2) * s + sway, y + 7 * s, 1 * s, 4 * s, hair, 190)
            _rect(c, x + (head_x + 15) * s + sway, y + 8 * s, 1 * s, 3 * s, hair, 170)

    def _draw_voice_bars(self, c, x, y, char_w, scale, t, env):
        base_y = 302
        for i in range(7):
            h = 2 + int(12 * env * (0.55 + 0.45 * math.sin(t * 7 + i * 1.25)))
            bx = x + char_w + 5 + i * 3
            if bx > SW - 3:
                break
            _rect(c, bx, base_y - h, 2, h,
                  (tuple(gfx.ACCENT) if i % 2 else tuple(gfx.HIGHLIGHT)), 135)

    def _draw_set(self, c, t, scene_index, set_id, tint, accent, accent2, highlight, good, bad, bg, card, muted):
        for i in range(15):
            u = i / 14.0
            shade = gfx.blend(gfx.blend(bg, tint, 0.05 + 0.10 * u), (0, 0, 0), 0.18 * (1 - u))
            _rect(c, 0, i * 16, SW, 18, shade)
        _rect(c, 0, 340, SW, 140, gfx.blend(gfx.blend(bg, tint, 0.08), (0, 0, 0), 0.28))
        _rect(c, 0, 338, SW, 3, accent)
        for i in range(9):
            _rect(c, 0, 348 + i * 15, SW, 1, gfx.blend(tint, (0, 0, 0), 0.4), 22)
        for x in (18, 112, 206):
            _rect(c, x, 9, 46, 3, highlight, 45)
            gfx.orb(c, x + 23, 12, 34, tint, 16, 2)

        if set_id == "gym":
            for x in (6, 212):
                _rect(c, x, 82, 50, 176, (10, 16, 22), 240)
                _rect(c, x + 2, 84, 46, 172, gfx.blend(bg, tint, 0.18), 220)
                _rect(c, x + 4, 86, 2, 168, highlight, 25)
                _rect(c, x + 2, 84, 46, 2, accent, 60)
                _rect(c, x + 18, 160, 10, 40, gfx.blend(accent, bg, 0.4), 35)
                _rect(c, x + 14, 200, 18, 3, highlight, 20)
            _rect(c, 12, 120, 4, 200, (30, 38, 46), 240)
            _rect(c, 42, 120, 4, 200, (30, 38, 46), 240)
            _rect(c, 10, 118, 38, 4, (50, 60, 70), 240)
            _rect(c, 8, 160, 42, 3, (170, 180, 190), 220)
            _rect(c, 4, 150, 6, 22, bad, 200)
            _rect(c, 48, 150, 6, 22, bad, 200)
            _rect(c, 10, 300, 40, 6, (20, 26, 32), 230)
            _rect(c, 16, 306, 4, 16, (40, 46, 56), 230)
            _rect(c, 40, 306, 4, 16, (40, 46, 56), 230)
            _rect(c, 206, 268, 58, 8, (20, 26, 32), 230)
            _rect(c, 210, 300, 50, 4, (50, 60, 70), 230)
            _rect(c, 214, 220, 34, 40, (20, 26, 32), 230)
            _rect(c, 218, 226, 26, 18, gfx.blend(bg, accent, 0.3), 230)
            _rect(c, 220, 230, 18, 2, highlight, 160)
            for i in range(3):
                _rect(c, 10 + i * 14, 318 - i * 4, 10, 4, (60, 60, 70), 230)
                _rect(c, 8 + i * 14, 314 - i * 4, 4, 10, accent, 160)
                _rect(c, 18 + i * 14, 314 - i * 4, 4, 10, accent, 160)
            # city window and neon sign
            _rect(c, 148, 54, 106, 96, (8, 12, 20), 240)
            _rect(c, 152, 58, 98, 88, gfx.blend(bg, tint, 0.30), 235)
            for i in range(9):
                bx = 154 + i * 11
                bh = 12 + (i * 7) % 26
                _rect(c, bx, 142 - bh, 8, bh, gfx.blend(bg, tint, 0.16), 230)
                for k in range(2):
                    _pixel(c, bx + 2 + (k % 2) * 3, 148 - bh + k * 7,
                           highlight, 80)
            _pixel(c, 230, 70, (230, 230, 210), 200)
            _rect(c, 201, 58, 1, 88, (10, 14, 22), 220)
            _rect(c, 152, 100, 98, 1, (10, 14, 22), 220)
            _draw_pixel_text(c, "GYM", 170, 38, accent, 220, 2)
            # floor mat and kettlebell
            _rect(c, 64, 306, 90, 8, (30, 26, 30), 220)
            _rect(c, 68, 306, 82, 2, accent2, 90)
            _rect(c, 218, 300, 14, 10, (20, 24, 30), 230)
            _rect(c, 221, 296, 8, 5, (40, 46, 56), 230)
            _rect(c, 224, 294, 3, 3, (60, 66, 76), 230)
        elif set_id == "kitchen":
            for x in range(0, SW, 14):
                _rect(c, x, 40, 1, 300, (220, 210, 190), 12)
            for y in range(44, 340, 14):
                _rect(c, 0, y, SW, 1, (220, 210, 190), 10)
            for x in (6, 192):
                _rect(c, x, 62, 72, 62, (54, 40, 30), 240)
                _rect(c, x + 3, 65, 66, 56, (76, 56, 40), 240)
                _rect(c, x + 8, 108, 18, 3, (200, 180, 120), 200)
                _rect(c, x + 50, 108, 18, 3, (200, 180, 120), 200)
            _rect(c, 94, 76, 82, 92, (30, 26, 24), 240)
            _rect(c, 98, 80, 74, 84, gfx.blend(bg, tint, 0.25), 230)
            _rect(c, 134, 80, 2, 84, (30, 26, 24), 220)
            _rect(c, 98, 120, 74, 2, (30, 26, 24), 220)
            for i in range(7):
                _pixel(c, 104 + (i * 13) % 66, 88 + (i * 17) % 64, highlight, 80)
            _rect(c, 104, 54, 62, 6, (60, 60, 66), 240)
            _rect(c, 110, 60, 50, 12, (40, 44, 50), 220)
            _rect(c, 0, 300, SW, 10, (120, 86, 58), 240)
            _rect(c, 0, 310, SW, 30, (54, 40, 30), 240)
            for i in range(6):
                _rect(c, 8 + i * 44, 316, 32, 18, (72, 54, 40), 220)
                _rect(c, 20 + i * 44, 322, 8, 2, (200, 180, 120), 160)
            _rect(c, 66, 284, 54, 16, (40, 44, 50), 240)
            _rect(c, 72, 268, 26, 16, (60, 66, 76), 240)
            _rect(c, 70, 264, 30, 4, (90, 96, 106), 240)
            for i in range(3):
                sy = 256 - int((t * 14 + i * 7) % 14)
                _rect(c, 76 + i * 7, sy, 3, 4, (235, 235, 245), 55)
            _rect(c, 170, 288, 50, 10, (140, 100, 66), 230)
            _rect(c, 176, 282, 9, 7, (210, 70, 60), 230)
            _rect(c, 188, 281, 7, 8, (90, 180, 70), 230)
            _rect(c, 198, 283, 8, 6, (240, 180, 60), 230)
            for x in (80, 190):
                _rect(c, x, 30, 2, 18, (40, 40, 46), 220)
                _rect(c, x - 7, 48, 16, 4, (240, 200, 120), 220)
                gfx.orb(c, x, 52, 22, (255, 200, 120), 18, 2)
        elif set_id == "apartment":
            _rect(c, 62, 54, 146, 164, (16, 22, 30), 240)
            _rect(c, 66, 58, 138, 156, gfx.blend(bg, tint, 0.28), 230)
            _rect(c, 134, 58, 2, 156, (16, 22, 30), 220)
            _rect(c, 66, 130, 138, 2, (16, 22, 30), 220)
            for i in range(7):
                x = 70 + i * 19
                h = 18 + (i * 13) % 34
                y = 210 - h
                _rect(c, x, y, 16, h, gfx.blend(bg, accent, 0.25), 210)
                for wy in range(y + 6, 206, 10):
                    _rect(c, x + 3, wy, 3, 2, highlight, 60)
            _pixel(c, 186, 74, (230, 230, 220), 160)
            _rect(c, 50, 50, 14, 180, (40, 30, 34), 220)
            _rect(c, 206, 50, 14, 180, (40, 30, 34), 220)
            _rect(c, 4, 258, 62, 34, (40, 50, 60), 230)
            _rect(c, 8, 250, 54, 14, (50, 64, 76), 230)
            _rect(c, 12, 266, 20, 10, (70, 90, 100), 180)
            _rect(c, 36, 266, 20, 10, (70, 90, 100), 180)
            _rect(c, 224, 292, 14, 22, (60, 44, 34), 230)
            _rect(c, 226, 276, 10, 18, good, 200)
            _rect(c, 222, 270, 4, 8, gfx.blend(good, (255, 255, 255), 0.2), 180)
            _rect(c, 20, 80, 28, 20, (30, 40, 48), 230)
            _rect(c, 24, 84, 20, 12, accent2, 80)
        elif set_id == "classroom":
            _rect(c, 46, 64, 178, 150, (34, 40, 34), 240)
            _rect(c, 50, 68, 170, 142, (28, 54, 42), 240)
            for i in range(5):
                _rect(c, 60, 84 + i * 22, 60 + (i * 17) % 60, 2, (160, 210, 170), 80)
            _rect(c, 180, 150, 26, 2, (200, 220, 200), 60)
            _rect(c, 74, 180, 20, 2, (200, 220, 200), 60)
            _rect(c, 6, 286, 64, 10, (90, 66, 44), 240)
            _rect(c, 10, 296, 6, 30, (60, 44, 30), 240)
            _rect(c, 58, 296, 6, 30, (60, 44, 30), 240)
            _rect(c, 16, 270, 30, 16, (200, 200, 190), 210)
            _rect(c, 210, 160, 54, 170, (60, 44, 30), 240)
            for i in range(5):
                _rect(c, 214, 170 + i * 30, 46, 3, (90, 66, 44), 220)
                for j in range(5):
                    _rect(c, 216 + j * 9, 158 + i * 30, 6, 12,
                          (180, 60, 60) if (i + j) % 3 == 0 else
                          (60, 120, 180) if (i + j) % 3 == 1 else (220, 190, 80), 200)
            _rect(c, 226, 300, 16, 12, (60, 100, 160), 220)
            _rect(c, 230, 312, 8, 6, (180, 160, 120), 220)
        elif set_id == "server":
            for x in (6, 218):
                _rect(c, x, 80, 46, 260, (12, 16, 22), 240)
                for i in range(7):
                    y = 86 + i * 34
                    _rect(c, x + 3, y, 40, 28, (22, 28, 38), 240)
                    _rect(c, x + 7, y + 5, 4, 4,
                          good if (i + int(t * 4)) % 2 else accent, 220)
                    _rect(c, x + 14, y + 5, 4, 4, accent2, 180)
                    for j in range(4):
                        _rect(c, x + 7 + j * 8, y + 16, 6, 2, (80, 100, 120), 120)
            for i in range(3):
                _rect(c, 58 + i * 4, 60 + i * 6, 150 - i * 8, 2, accent2, 50)
            _rect(c, 196, 90, 60, 40, (10, 14, 20), 230)
            _rect(c, 200, 94, 52, 32, (16, 40, 60), 230)
            for i in range(5):
                _rect(c, 204, 100 + i * 5, 30 - i * 3, 2, good, 100)
        elif set_id == "clinic":
            _rect(c, 92, 66, 86, 86, (20, 30, 34), 240)
            _rect(c, 96, 70, 78, 78, gfx.blend(bg, tint, 0.25), 230)
            for i in range(7):
                _rect(c, 96, 72 + i * 11, 78, 2, (200, 220, 220), 40)
            _rect(c, 8, 96, 58, 46, (10, 16, 20), 240)
            _rect(c, 12, 100, 50, 38, (12, 40, 40), 230)
            for i in range(9):
                _rect(c, 16 + i * 5, 120 - (10 if i % 4 == 1 else 0), 4, 2, good, 180)
            _rect(c, 212, 160, 52, 170, (200, 210, 210), 230)
            for i in range(4):
                _rect(c, 216, 170 + i * 38, 44, 2, (140, 160, 160), 200)
                _rect(c, 230, 174 + i * 38, 16, 3, (120, 140, 140), 160)
            _rect(c, 222, 230, 12, 5, (240, 240, 250), 220)
            _rect(c, 222, 235, 12, 5, bad, 220)
        elif set_id == "airport":
            _rect(c, 56, 48, 158, 154, (20, 24, 34), 240)
            for i in range(10):
                u = i / 9.0
                _rect(c, 60, 52 + i * 14, 150, 16,
                      gfx.blend((255, 140, 80), (40, 40, 80), u), 200)
            _pixel(c, 190, 70, (255, 230, 180), 180)
            _rect(c, 100, 120, 50, 5, (20, 20, 26), 220)
            _rect(c, 118, 112, 18, 4, (20, 20, 26), 220)
            _rect(c, 122, 126, 12, 4, (20, 20, 26), 220)
            _rect(c, 6, 70, 44, 90, (10, 14, 20), 240)
            for i in range(6):
                _rect(c, 10, 80 + i * 13, 36, 2, accent if i % 2 else muted, 120)
            for i in range(3):
                _rect(c, 6 + i * 20, 280, 16, 10, (40, 50, 60), 230)
                _rect(c, 8 + i * 20, 270, 12, 12, (50, 64, 76), 230)
            _rect(c, 220, 286, 28, 22, (180, 90, 60), 230)
            _rect(c, 228, 280, 12, 6, (120, 60, 40), 220)
        elif set_id == "office":
            _rect(c, 68, 54, 142, 176, (14, 22, 30), 240)
            _rect(c, 72, 58, 134, 168, gfx.blend(bg, tint, 0.20), 220)
            for x in (104, 140, 176):
                _rect(c, x, 58, 1, 168, (200, 220, 240), 20)
            for i in range(6):
                x = 76 + i * 22
                h = 20 + (i * 17) % 40
                y = 220 - h
                _rect(c, x, y, 18, h, gfx.blend(bg, accent, 0.2), 200)
            _rect(c, 6, 80, 54, 74, (200, 210, 210), 230)
            for i in range(4):
                _rect(c, 12, 94 + i * 13, 40 - i * 5, 2, (60, 80, 90), 140)
            _rect(c, 6, 280, 84, 10, (50, 40, 34), 240)
            _rect(c, 10, 290, 6, 34, (30, 24, 20), 240)
            _rect(c, 72, 290, 6, 34, (30, 24, 20), 240)
            _rect(c, 16, 250, 40, 28, (12, 16, 22), 230)
            _rect(c, 20, 254, 32, 20, (18, 36, 54), 230)
            _rect(c, 80, 268, 8, 12, (200, 180, 150), 220)
            _rect(c, 228, 292, 14, 24, (60, 44, 34), 230)
            _rect(c, 230, 274, 10, 20, good, 200)
        elif set_id == "bedroom":
            # Night bedroom: one monitor is the only real light source.
            for i in range(18):
                u = i / 17.0
                _rect(c, 0, i * 19, SW, 20,
                      gfx.blend((8, 10, 24), (20, 16, 40), u), 255)
            # window with a sleeping city
            _rect(c, 14, 62, 78, 118, (8, 10, 18), 250)
            _rect(c, 18, 66, 70, 110, (10, 18, 38), 245)
            for i in range(9):
                bx = 20 + i * 8
                bh = 14 + (i * 11) % 30
                _rect(c, bx, 174 - bh, 7, bh, (7, 10, 22), 240)
                for k in range(2):
                    _pixel(c, bx + 1 + (k % 2) * 3, 176 - bh + k * 7,
                           (255, 214, 140), 85)
            gfx.orb(c, 74, 84, 13, (230, 230, 210), 22, 3)
            _rect(c, 68, 78, 12, 12, (238, 236, 216), 235)
            _rect(c, 71, 81, 4, 3, (200, 198, 180), 160)
            _rect(c, 51, 62, 2, 118, (7, 9, 16), 230)
            _rect(c, 14, 118, 78, 2, (7, 9, 16), 230)
            for i in range(7):
                _rect(c, 18, 78 + i * 14, 70, 1, (94, 74, 120), 24)
            # LED strip and poster
            _rect(c, 196, 88, 60, 2, accent2, 140)
            gfx.orb(c, 226, 89, 34, accent2, 12, 3)
            _rect(c, 204, 108, 44, 54, (16, 18, 30), 245)
            _rect(c, 208, 112, 36, 46, gfx.blend(bg, accent, 0.26), 235)
            _rect(c, 212, 118, 20, 3, highlight, 150)
            _rect(c, 212, 126, 26, 2, muted, 100)
            _rect(c, 212, 132, 16, 2, accent2, 110)
            # desk
            _rect(c, 0, 292, SW, 10, (36, 32, 48), 248)
            _rect(c, 0, 302, SW, 38, (20, 20, 30), 248)
            _rect(c, 8, 300, 6, 34, (12, 14, 20), 245)
            _rect(c, 244, 300, 6, 34, (12, 14, 20), 245)
            # monitor with live candles
            _rect(c, 168, 170, 90, 74, (8, 10, 18), 250)
            _rect(c, 172, 174, 82, 62, gfx.blend(bg, accent, 0.18), 246)
            _rect(c, 172, 174, 82, 10, gfx.blend(card, accent, 0.20), 240)
            _draw_pixel_text(c, "BTC / 15M", 176, 177, highlight, 190)
            for j in range(7):
                cxx = 180 + j * 10
                base = 218
                bh = 6 + (j * 9) % 20
                col = good if (j * 7) % 3 else bad
                _pixel_line(c, cxx + 2, base - bh - 3, cxx + 2, base + 4, 1, col, 160)
                _rect(c, cxx, base - bh, 4, bh, col, 220)
            _pixel_line(c, 176, 212, 250, 198, 1, highlight, 110)
            gfx.orb(c, 212, 206, 54, accent, 16, 3)
            _rect(c, 194, 244, 38, 3, (60, 62, 82), 240)
            _rect(c, 208, 247, 10, 6, (40, 42, 56), 240)
            # PC, keyboard, mug, headphones
            _rect(c, 232, 250, 22, 44, (14, 16, 24), 248)
            _pixel(c, 238, 258, good, 180)
            _pixel(c, 244, 258, accent, 160)
            _rect(c, 104, 286, 54, 5, (26, 28, 40), 245)
            for i in range(10):
                _rect(c, 108 + i * 5, 287, 3, 2, (80, 84, 110), 150)
            _rect(c, 84, 280, 10, 10, (58, 56, 72), 240)
            _rect(c, 85, 281, 8, 2, (120, 116, 140), 180)
            _rect(c, 126, 280, 8, 3, (44, 46, 64), 230)
            _rect(c, 142, 268, 22, 22, (40, 42, 58), 240)
            _rect(c, 146, 272, 14, 14, (16, 18, 28), 240)
            _rect(c, 150, 275, 6, 2, accent, 150)
            _rect(c, 24, 270, 3, 22, (72, 70, 92), 235)
            _rect(c, 18, 268, 15, 4, (90, 88, 112), 235)
            _rect(c, 20, 272, 8, 6, (36, 38, 54), 235)
        elif set_id == "chartwall":
            # Too many charts, too many indicators: the first reality check.
            _rect(c, 0, 58, SW, 230, (8, 10, 20), 160)
            def _chaos_monitor(mx, my, mw, mh, hot=False):
                _rect(c, mx - 2, my - 2, mw + 4, mh + 4, (4, 6, 12), 245)
                _rect(c, mx, my, mw, mh, gfx.blend(bg, accent, 0.14), 246)
                _rect(c, mx, my, mw, 9, gfx.blend(card, accent, 0.20), 240)
                for j in range(max(4, mw // 12)):
                    bx = mx + 5 + j * 11
                    bh = 4 + (j * 13) % max(8, mh - 22)
                    col = bad if hot or (j * 5) % 4 == 0 else good
                    _rect(c, bx, my + mh - 8 - bh, 5, bh, col, 195)
                    _pixel_line(c, bx + 2, my + mh - 10 - bh, bx + 2,
                                my + mh - 6 - bh, 1, col, 120)
                for j in range(3):
                    _pixel_line(c, mx + 3, my + 18 + j * 8, mx + mw - 4,
                                my + 20 + (j * 11) % max(8, mh - 30),
                                1, accent2 if j % 2 else highlight, 60)
                if hot:
                    gfx.rrect(c, mx + 4, my + mh // 2 - 10, mw - 8, 20, 3,
                              fill=(10, 5, 8), alpha=225, stroke=bad, sw=1.2)
                    _draw_pixel_text(c, "STOP LOSS", mx + 9,
                                     my + mh // 2 - 5, bad, 245)
            _chaos_monitor(8, 94, 78, 74, hot=True)
            _chaos_monitor(96, 76, 84, 82)
            _chaos_monitor(190, 100, 70, 68, hot=True)
            _chaos_monitor(58, 168, 118, 86)
            # red arrows and warning triangles
            for i in range(5):
                ax = 24 + i * 48
                ay = 150 + (i * 23) % 70
                _pixel_line(c, ax, ay, ax, ay + 14, 2, bad, 120)
                _pixel_line(c, ax - 4, ay + 10, ax, ay + 15, 2, bad, 150)
                _pixel_line(c, ax + 4, ay + 10, ax, ay + 15, 2, bad, 150)
            _rect(c, 0, 286, SW, 8, (26, 28, 40), 245)
            _rect(c, 0, 294, SW, 46, (16, 18, 28), 248)
            _rect(c, 54, 278, 60, 5, (28, 30, 44), 245)
            _rect(c, 174, 274, 20, 16, (42, 44, 60), 240)
            _rect(c, 178, 278, 12, 8, (14, 16, 24), 240)
            _rect(c, 182, 280, 4, 2, bad, 210)
        elif set_id == "study":
            # A wall of printed charts and the concepts they hide.
            for i in range(16):
                u = i / 15.0
                _rect(c, 0, i * 20, SW, 21,
                      gfx.blend((10, 12, 26), (24, 20, 42), u), 255)
            posters = ((10, 66, 76, 118), (94, 58, 82, 126), (184, 70, 76, 112))
            for pi, (px, py, pw, ph) in enumerate(posters):
                _rect(c, px - 2, py - 2, pw + 4, ph + 4, (6, 8, 14), 248)
                _rect(c, px, py, pw, ph, (16, 20, 32), 246)
                _rect(c, px, py, pw, 1, accent, 160)
                for j in range(6):
                    bx = px + 6 + j * (pw - 12) // 6
                    bh = 8 + (j * 13 + pi * 7) % 42
                    col = good if (j + pi) % 3 else bad
                    _rect(c, bx, py + ph - 12 - bh, 4, bh, col, 170)
                _pixel_line(c, px + 3, py + 22, px + pw - 4, py + 12, 1,
                            highlight, 90)
                _pixel_line(c, px + 3, py + 34, px + pw - 4, py + 40, 1,
                            accent2, 70)
            # concept tags appear one by one
            tags = (
                ("BOS", 16, 194, accent2, 0.25),
                ("CHoCH", 88, 202, bad, 0.75),
                ("LIQ", 16, 176, bad, 1.25),
                ("OB", 148, 216, good, 1.75),
                ("FVG", 22, 220, accent2, 2.25),
                ("POI", 104, 236, highlight, 2.75),
                ("SMART MONEY", 16, 244, accent, 4.30),
                ("STRUCTURE", 80, 252, good, 5.15),
            )
            for label, tx, ty, col, at in tags:
                k = gfx.ease_out(gfx.clamp((t - at) / 0.40))
                if k <= 0.01:
                    continue
                tw = len(label) * 4 + 8
                _rect(c, tx, ty, tw, 11, (6, 8, 14), int(220 * k))
                _rect(c, tx, ty, tw, 1, col, int(220 * k))
                _draw_pixel_text(c, label, tx + 3, ty + 3, col, int(245 * k))
            # desk with notebook and lamp
            _rect(c, 0, 292, SW, 10, (42, 34, 46), 248)
            _rect(c, 0, 302, SW, 40, (22, 18, 30), 248)
            _rect(c, 28, 272, 76, 22, (168, 154, 128), 240)
            _rect(c, 31, 275, 70, 16, (206, 194, 168), 240)
            for i in range(3):
                _rect(c, 35, 279 + i * 4, 46 - i * 7, 1, (80, 74, 64), 150)
            _rect(c, 108, 278, 4, 4, (236, 230, 210), 230)
            _rect(c, 210, 250, 4, 44, (72, 68, 90), 235)
            _rect(c, 200, 246, 24, 5, (92, 88, 112), 235)
            gfx.orb(c, 212, 250, 28, (255, 206, 140), 14, 3)
        elif set_id == "journal":
            # The room gets darker; the journal becomes the light.
            for i in range(18):
                u = i / 17.0
                _rect(c, 0, i * 19, SW, 20,
                      gfx.blend((6, 8, 16), (16, 12, 26), u), 255)
            # losing-trade screen, now below the title plate
            _rect(c, 6, 176, 92, 66, (6, 8, 14), 248)
            _rect(c, 10, 180, 84, 58, gfx.blend(bg, bad, 0.12), 246)
            _draw_pixel_text(c, "LOSING TRADES", 14, 183, bad, 210)
            for j in range(8):
                bx = 16 + j * 10
                bh = 6 + (j * 11) % 30
                col = bad if (j * 3) % 4 else (255, 120, 110)
                _rect(c, bx, 230 - bh, 5, bh, col, 195)
            # red tickets on the desk gradually turn cyan
            k = gfx.clamp(t / 9.0)
            for i in range(4):
                tx = 108 + (i % 2) * 28
                ty = 210 + i * 9
                col = gfx.blend(bad, accent, min(1.0, k + i * 0.12))
                _rect(c, tx, ty, 24, 8, (10, 8, 14), 235)
                _rect(c, tx + 1, ty + 1, 22, 6, col, 190)
                _rect(c, tx + 3, ty + 3, 12, 1, (8, 10, 12), 160)
            # desk and open journal
            _rect(c, 0, 282, SW, 10, (34, 30, 44), 248)
            _rect(c, 0, 292, SW, 50, (18, 16, 26), 248)
            gfx.orb(c, 90, 260, 72, (255, 210, 150), 12, 3)
            _rect(c, 12, 236, 158, 54, (110, 98, 84), 248)
            _rect(c, 15, 239, 75, 48, (226, 216, 194), 248)
            _rect(c, 92, 239, 75, 48, (206, 196, 176), 248)
            _rect(c, 89, 238, 3, 50, (86, 78, 68), 245)
            cycle = int((t * 0.55) % 3)
            for i in range(8):
                col = bad if (i + cycle) % 3 == 0 else (accent2 if i % 2 else good)
                _rect(c, 20, 245 + i * 5, 60 - (i % 3) * 7, 1, col, 190)
                _rect(c, 97, 245 + i * 5, 60 - (i % 4) * 6, 1,
                      accent if i > 3 else bad, 175)
            # equity curve red -> cyan
            ec = gfx.blend(bad, accent, k)
            pts = ((20, 274), (34, 270), (48, 276), (62, 266), (76, 268),
                   (90, 258), (104, 262), (118, 252), (132, 256), (146, 246))
            for i in range(len(pts) - 1):
                _pixel_line(c, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                            1, ec, 210)
            _rect(c, 206, 250, 4, 42, (70, 66, 88), 235)
            _rect(c, 196, 246, 24, 5, (90, 86, 108), 235)
            gfx.orb(c, 208, 250, 28, (255, 200, 130), 14, 3)
            _rect(c, 218, 268, 22, 14, (42, 42, 58), 240)
            _draw_pixel_text(c, "STATS", 220, 272, accent2, 210)
        elif set_id == "orochi":
            # The system room: a cyan sigil assembled from every mistake.
            for i in range(18):
                u = i / 17.0
                _rect(c, 0, i * 19, SW, 20,
                      gfx.blend((5, 8, 18), (10, 22, 34), u), 255)
            cx, cy = 135, 188
            for rr, aa in ((96, 10), (74, 16), (56, 24), (40, 36)):
                _pixel_ring(c, cx, cy, rr, accent2, aa, 3)
            for i in range(12):
                a = i * math.tau / 12 + t * 0.22
                x0 = cx + math.cos(a) * 34
                y0 = cy + math.sin(a) * 34
                x1 = cx + math.cos(a) * 92
                y1 = cy + math.sin(a) * 92
                _pixel_line(c, x0, y0, x1, y1, 1, accent2, 34)
                _rect(c, x1 - 1, y1 - 2, 3, 4, highlight, 110)
            # serpentine spine
            for i in range(46):
                u = i / 45.0
                sx = 40 + u * 190
                sy = cy + math.sin(u * math.tau * 1.6 + t * 0.9) * 34
                _rect(c, sx, sy, 2, 2, accent if i % 4 else highlight,
                      90 + (i % 3) * 30)
            # central terminal
            _rect(c, 76, 160, 118, 58, (4, 8, 12), 240)
            _rect(c, 80, 164, 110, 50, gfx.blend(bg, accent, 0.18), 245)
            _draw_pixel_text(c, "OROCHI v1.0", 86, 168, highlight, 225)
            for i in range(5):
                _rect(c, 86, 178 + i * 6, 38 + (i * 19) % 60, 1,
                      accent if i % 2 else good, 130)
            _rect(c, 0, 286, SW, 8, (24, 34, 44), 245)
            _rect(c, 0, 294, SW, 48, (12, 20, 28), 248)
            for x in range(0, SW, 16):
                _rect(c, x, 294, 1, 46, accent2, 34)
            _rect(c, 22, 266, 44, 20, (16, 26, 34), 245)
            _rect(c, 26, 270, 36, 12, gfx.blend(bg, accent, 0.25), 245)
            _draw_pixel_text(c, "LOG", 28, 273, accent2, 190)
            _rect(c, 206, 270, 40, 16, (18, 26, 34), 245)
            _draw_pixel_text(c, "LIVE", 210, 274, good, 200)
        elif set_id == "trading":
            for x, w in ((24, 92), (124, 118)):
                _rect(c, x, 60, w, 92, (10, 14, 22), 240)
                _rect(c, x + 3, 63, w - 6, 86, gfx.blend(bg, accent, 0.16), 230)
                for j in range(8):
                    _rect(c, x + 8 + j * 10, 120 - (j * 7) % 44, 5,
                          3 + (j * 5) % 18, good if j % 2 else bad, 140)
            _rect(c, 0, 300, SW, 12, (28, 30, 40), 240)
            _rect(c, 0, 312, SW, 26, (18, 20, 28), 240)
            _rect(c, 6, 220, 18, 80, (20, 24, 32), 230)
            for i in range(4):
                _rect(c, 9, 228 + i * 17, 12, 10, (30, 38, 50), 230)
                _pixel(c, 12, 232 + i * 17, good, 200)
            _rect(c, 214, 292, 24, 8, (220, 220, 210), 200)
            _rect(c, 220, 286, 16, 8, (200, 200, 190), 180)
        elif set_id == "rooftop":
            # Pre-dawn sky: deep blue at the top, warm orange at the horizon.
            for i in range(32):
                u = i / 31.0
                top = gfx.blend((7, 10, 26), (48, 28, 72), u)
                warm = gfx.blend(top, (238, 122, 72), max(0.0, (u - 0.55) / 0.45))
                _rect(c, 0, int(i * 10.4), SW, 12, warm)
            # Stars fade as the sun rises.
            for i in range(28):
                sx = (i * 37) % SW
                sy = 16 + (i * 19) % 170
                tw = 70 + int(70 * (0.5 + 0.5 * math.sin(t * 1.8 + i)))
                _pixel(c, sx, sy, highlight, tw)
            # Sun + stepped pixel glow on the right, clear of the title plate.
            sx, sy = 205, 252
            for r, a in ((56, 9), (48, 14), (40, 20), (32, 30), (25, 45)):
                for dy in range(-r, r + 1):
                    half = int(math.sqrt(max(0, r * r - dy * dy)))
                    _rect(c, sx - half, sy + dy, half * 2 + 1, 1,
                          (255, 150, 80), a)
            for dy in range(-21, 22):
                half = int(math.sqrt(max(0, 441 - dy * dy)))
                _rect(c, sx - half, sy + dy, half * 2 + 1, 1,
                      (255, 206, 120), 228)
            for dy in range(-15, 16):
                half = int(math.sqrt(max(0, 225 - dy * dy)))
                _rect(c, sx - half, sy + dy, half * 2 + 1, 1,
                      (255, 236, 180), 240)
            # warm reflection on the horizon
            _rect(c, 170, 310, 70, 2, (255, 190, 120), 55)
            # City silhouettes.
            skyline = (
                (0, 286, 30, 42), (26, 300, 22, 28), (44, 272, 26, 56),
                (66, 292, 18, 36), (82, 282, 30, 46), (110, 300, 20, 28),
                (130, 276, 26, 52), (158, 296, 18, 32), (176, 284, 24, 44),
                (198, 302, 18, 26), (216, 288, 26, 40), (244, 298, 26, 30),
            )
            for bx, by, bw, bh in skyline:
                _rect(c, bx, by, bw, bh, (10, 12, 22), 245)
                for wx in range(bx + 4, bx + bw - 2, 6):
                    for wy in range(by + 5, by + bh - 2, 8):
                        if (wx + wy + int(t * 2)) % 5 == 0:
                            _rect(c, wx, wy, 1, 2, (255, 214, 140), 120)
            # Rooftop floor and railing.
            _rect(c, 0, 328, SW, 44, (9, 11, 19), 255)
            _rect(c, 0, 328, SW, 2, (104, 76, 112), 235)
            _rect(c, 0, 332, SW, 1, (44, 32, 54), 220)
            for x in range(8, 262, 18):
                _rect(c, x, 330, 2, 16, (52, 40, 64), 235)
            _rect(c, 8, 330, 254, 2, (74, 56, 88), 230)
            # Antenna and AC unit on the roof.
            _rect(c, 240, 292, 2, 38, (56, 58, 74), 230)
            _rect(c, 236, 292, 10, 2, (90, 92, 110), 220)
            _rect(c, 16, 306, 34, 22, (24, 28, 38), 240)
            _rect(c, 20, 310, 26, 3, (60, 66, 82), 220)
            _rect(c, 20, 316, 20, 2, (48, 54, 68), 200)
            _rect(c, 22, 320, 4, 4, (120, 220, 255), 180)

    def _draw_topic_props(self, c, t, kind):
        prop = self.profile.get("prop")
        accent = tuple(gfx.ACCENT)
        accent2 = tuple(gfx.ACCENT2)
        highlight = tuple(gfx.HIGHLIGHT)
        good = tuple(gfx.GREEN)
        bad = tuple(gfx.BAD)
        muted = tuple(gfx.MUTED)
        if prop == "fitness":
            _rect(c, 10, 224, 34, 4, (12, 16, 20), 220)
            _rect(c, 6, 216, 8, 20, (30, 38, 46), 230)
            _rect(c, 40, 216, 8, 20, (30, 38, 46), 230)
            _rect(c, 7, 218, 3, 16, accent, 160)
            _rect(c, 41, 218, 3, 16, accent, 160)
            _rect(c, 232, 218, 10, 28, (40, 120, 180), 200)
            _rect(c, 234, 212, 6, 7, (20, 30, 40), 220)
            _rect(c, 234, 224, 6, 8, (120, 220, 255), 100)
            _rect(c, 196, 80, 58, 40, (6, 10, 16), 200)
            _rect(c, 198, 82, 54, 2, bad, 180)
            for i in range(9):
                _rect(c, 202 + i * 5, 100 - (10 if i % 4 == 1 else 0), 3, 2, bad, 160)
            _rect(c, 70, 326, 70, 4, (20, 60, 70), 150)
        elif prop == "cooking":
            _rect(c, 8, 236, 95, 16, (54, 38, 30), 230)
            _rect(c, 8, 236, 95, 3, (90, 66, 50), 220)
            _rect(c, 24, 218, 28, 18, (40, 44, 50), 240)
            _rect(c, 22, 215, 32, 4, (70, 76, 86), 240)
            _rect(c, 34, 212, 8, 3, (20, 22, 26), 200)
            for i in range(3):
                sy = 204 - int((t * 14 + i * 7) % 16)
                _rect(c, 29 + i * 7, sy, 3, 4, (230, 230, 240), 60)
            _rect(c, 150, 234, 60, 12, (120, 86, 58), 230)
            _rect(c, 158, 228, 10, 8, (210, 70, 60), 230)
            _rect(c, 172, 227, 8, 9, (90, 180, 70), 230)
            _rect(c, 184, 229, 9, 7, (240, 180, 60), 230)
            _rect(c, 204, 80, 50, 36, (6, 10, 16), 200)
            _rect(c, 206, 82, 46, 2, accent, 180)
            _rect(c, 212, 94, 38, 3, accent2, 160)
        elif prop == "realestate":
            _rect(c, 14, 200, 62, 54, (18, 30, 40), 220)
            for i in range(6):
                _rect(c, 14 + i * 10, 200 - i * 4, 62 - i * 20, 8, (28, 50, 60), 210)
            _rect(c, 24, 224, 10, 12, highlight, 120)
            _rect(c, 44, 224, 10, 12, highlight, 120)
            _rect(c, 34, 242, 10, 12, accent, 150)
            _rect(c, 70, 232, 14, 5, (240, 200, 90), 220)
            _rect(c, 74, 236, 6, 18, (90, 70, 50), 200)
            _rect(c, 226, 230, 16, 4, (200, 180, 90), 220)
            _rect(c, 238, 226, 6, 6, (200, 180, 90), 220)
            _rect(c, 242, 228, 3, 3, (6, 10, 16), 220)
        elif prop == "education":
            for i, col in enumerate(((200, 70, 70), (70, 140, 220), (220, 190, 80))):
                _rect(c, 12, 236 - i * 6, 34 - i * 3, 6, col, 230)
            _rect(c, 16, 216, 4, 20, (180, 180, 190), 220)
            _rect(c, 16, 214, 4, 3, (240, 160, 120), 240)
            _rect(c, 210, 100, 30, 6, (20, 24, 30), 230)
            _rect(c, 218, 94, 14, 6, (30, 36, 44), 230)
            _rect(c, 224, 106, 2, 10, (240, 200, 90), 220)
            for i in range(4):
                _rect(c, 200, 124 + i * 8, 40 - i * 5, 2, (140, 220, 170), 100)
        elif prop == "tech":
            _rect(c, 10, 96, 46, 86, (14, 20, 28), 230)
            for i in range(3):
                y = 102 + i * 26
                _rect(c, 14, y, 38, 20, (24, 34, 46), 240)
                _rect(c, 17, y + 5, 5, 4, good if int(t * 3 + i) % 2 else accent, 220)
                _rect(c, 26, y + 5, 5, 4, accent2, 180)
                _rect(c, 35, y + 5, 5, 4, bad if int(t * 2 + i) % 3 else muted, 180)
                for j in range(3):
                    _rect(c, 17 + j * 10, y + 13, 8, 2, (80, 100, 120), 120)
            for i in range(5):
                _rect(c, 196, 110 + i * 10, 50 - i * 6, 2, accent2, 60)
                _pixel(c, 250 - i * 6, 110 + i * 10, highlight, 120)
        elif prop == "health":
            for dx, dy in ((4, 4), (7, 7), (10, 4), (13, 7), (10, 13), (7, 13)):
                _rect(c, 20 + dx * 2, 170 + dy * 2, 8, 8, bad, 180)
            _rect(c, 196, 84, 58, 40, (6, 10, 16), 200)
            for i in range(10):
                y = 104 - (10 if i % 4 == 1 else 0)
                _rect(c, 200 + i * 5, y, 4, 2, good, 180)
            _rect(c, 220, 230, 14, 6, (240, 240, 250), 220)
            _rect(c, 220, 236, 14, 6, (200, 70, 80), 220)
        elif prop == "travel":
            px = 200 + int(math.sin(t * 0.3) * 4)
            _rect(c, px, 92, 30, 5, (220, 230, 240), 220)
            _rect(c, px + 10, 86, 14, 4, (220, 230, 240), 220)
            _rect(c, px + 12, 98, 8, 4, (220, 230, 240), 220)
            _rect(c, px + 26, 90, 4, 10, (220, 230, 240), 220)
            _rect(c, 14, 226, 34, 24, (180, 90, 60), 230)
            _rect(c, 22, 220, 18, 6, (120, 60, 40), 220)
            _rect(c, 18, 232, 4, 12, (240, 200, 90), 200)
            _rect(c, 70, 154, 8, 12, bad, 220)
            _rect(c, 68, 146, 12, 12, bad, 220)
            _rect(c, 72, 150, 4, 4, (240, 240, 250), 230)
        elif prop == "business":
            _rect(c, 10, 244, 96, 14, (44, 34, 28), 230)
            _rect(c, 18, 210, 54, 34, (12, 16, 22), 230)
            _rect(c, 22, 214, 46, 26, (20, 40, 60), 230)
            for i in range(4):
                _rect(c, 26 + i * 10, 234 - i * 5, 7, 4 + i * 4, accent, 200)
            _rect(c, 80, 234, 8, 10, (200, 180, 150), 220)
            _rect(c, 120, 244, 24, 8, (220, 220, 210), 200)

    def _draw_chart_panel(self, c, t, chart, accent, accent2, highlight, good, bad, bg, card, muted):
        _rect(c, 52, 70, 168, 172, gfx.blend(card, (0, 0, 0), 0.06))
        _rect(c, 58, 76, 156, 160, gfx.blend(bg, accent, 0.12))
        _rect(c, 52, 70, 168, 2, accent, 170)
        _rect(c, 52, 70, 2, 172, accent, 70)
        for i in range(5):
            _rect(c, 60, 88 + i * 28, 152, 1, gfx.blend(muted, bg, 0.55))
        if chart == "progress":
            for i in range(5):
                y = 92 + i * 26
                w = 24 + 104 * (0.30 + 0.12 * i) + int(5 * math.sin(t * 1.4 + i))
                _rect(c, 64, y, 132, 10, gfx.blend(bg, muted, 0.35), 210)
                _rect(c, 64, y, min(132, int(w)), 10, accent if i % 2 else accent2, 225)
                _rect(c, 64, y, min(132, int(w)), 2, highlight, 200)
                _rect(c, 200, y + 2, 8, 6, good if i > 2 else muted, 180)
            _rect(c, 64, 226, 90, 2, muted, 120)
        elif chart == "timer":
            cx, cy, r = 136, 144, 50
            progress = 0.55 + 0.25 * math.sin(t * 0.25)
            for a in range(0, 360, 6):
                rad = math.radians(a)
                x = cx + math.cos(rad) * r
                y = cy + math.sin(rad) * r
                on = a / 360.0 <= progress
                _rect(c, x - 2, y - 2, 4, 4,
                      accent if on else gfx.blend(muted, bg, 0.55), 220 if on else 80)
            _rect(c, cx - 16, cy - 4, 32, 8, gfx.blend(card, accent, 0.2), 220)
            _rect(c, cx - 12, cy - 1, 24, 2, highlight, 200)
            for i in range(3):
                sy = 84 - int((t * 12 + i * 9) % 20)
                _rect(c, cx - 10 + i * 8, sy, 3, 3,
                      gfx.blend(highlight, bg, 0.4), 90)
        elif chart == "ecg":
            pts = []
            for i in range(56):
                x = 64 + i * 2.6
                base = 150
                u = (i * 0.35 + t * 2.2) % 6.0
                y = base
                if 2.5 < u < 2.8:
                    y = base - 44
                elif 2.8 <= u < 3.05:
                    y = base + 22
                elif 3.05 <= u < 3.3:
                    y = base - 14
                pts.append((x, y))
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                _pixel_line(c, x1, y1, x2, y2, 1, good, 190)
            _rect(c, 64, 220, 144, 1, muted, 80)
        elif chart == "funnel":
            for i, w in enumerate((150, 120, 90, 60)):
                y = 88 + i * 34
                _rect(c, 136 - w // 2, y, w, 26, accent if i < 2 else accent2, 210)
                _rect(c, 136 - w // 2, y, w, 3, highlight, 180)
                _rect(c, 136 - w // 2 + 4, y + 6, max(8, w - 30), 2, bg, 90)
        elif chart == "line":
            pts = []
            for i in range(14):
                x = 64 + i * 10
                y = 190 - i * 6 - (i * 13) % 28 + int(math.sin(t * 0.7 + i) * 4)
                pts.append((x, y))
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                _pixel_line(c, x1, y1, x2, y2, 1, accent2, 180)
            for x, y in pts[::3]:
                _rect(c, x - 1, y - 1, 3, 3, highlight, 200)
            for x in range(62, 210, 8):
                _rect(c, x, 120, 4, 1, highlight, 70)
        elif chart == "bars":
            for i in range(10):
                x = 64 + i * 13
                h = 18 + (i * 17) % 60
                _rect(c, x, 220 - h, 9, h, accent if i % 2 else accent2, 210)
                _rect(c, x, 220 - h, 9, 2, highlight, 180)
        else:
            closes = []
            for i in range(12):
                x = 64 + i * 12
                wobble = math.sin(t * 0.55 + i * 0.7) * 3
                base_y = 198 - i * 7 - (i * 13) % 24
                oy = base_y + wobble
                cy = oy - (8 + (i * 11) % 16)
                hi = min(oy, cy) - 5 - (i * 7) % 10
                lo = max(oy, cy) + 4 + (i * 5) % 8
                color = good if cy < oy else bad
                _rect(c, x + 3, hi, 1, max(2, lo - hi), color, 190)
                _rect(c, x, min(oy, cy), 7, max(3, abs(oy - cy)), color, 230)
                if i == 11:
                    _rect(c, x - 2, hi - 2, 11, max(4, lo - hi) + 4, highlight, 35)
                closes.append((x + 3, cy))
            for (x1, y1), (x2, y2) in zip(closes, closes[1:]):
                _pixel_line(c, x1, y1, x2, y2, 1, accent2, 150)
            for x in range(62, 210, 8):
                _rect(c, x, 108, 4, 1, highlight, 80)
            _rect(c, 198, 105, 12, 6, highlight, 120)
            for i in range(12):
                x = 64 + i * 12
                h = 4 + (i * 7) % 12
                _rect(c, x, 232 - h, 7, h, accent if i % 3 else accent2, 60)
            sx = 60 + int((t * 26) % 150)
            _rect(c, sx, 78, 1, 156, highlight, 18)
            _lx, ly = closes[-1]
            _rect(c, 196, ly - 3, 14, 6, good, 180)
            _rect(c, 197, ly - 2, 5, 1, (10, 14, 10), 180)

    def _draw_smc_chart(self, c, t, scene, variant, accent, accent2, highlight,
                        good, bad, bg, card, muted, text, y0=92):
        """A teaching chart for Smart Money Concept scenes.

        Instead of generic candles, each variant animates the exact mechanic
        the voice-over is explaining: stops being swept, an order block being
        retested, an imbalance being filled or market structure breaking.
        """
        X0, Y0, W = 24, float(y0), 222
        H = max(52.0, min(82.0, 176.0 - Y0))
        X1, Y1 = X0 + W, Y0 + H
        px0, px1 = X0 + 8, X1 - 24
        py0, py1 = int(Y0 + 16), int(Y1 - 10)
        bw = 7

        # panel shell
        _rect(c, X0 - 3, Y0 - 3, W + 6, H + 6, (0, 0, 0), 70)
        _rect(c, X0, Y0, W, H, gfx.blend(card, bg, 0.16), 246)
        _rect(c, X0, Y0, W, 1, accent, 200)
        _rect(c, X0, Y0, 1, H, accent, 90)
        _rect(c, X0, Y1 - 1, W, 1, gfx.blend(accent, bg, 0.5), 130)
        _rect(c, X1 - 1, Y0, 1, H, gfx.blend(accent, bg, 0.5), 80)
        for cx, cy, dx, dy in ((X0, Y0, 1, 1), (X1, Y0, -1, 1),
                               (X0, Y1, 1, -1), (X1, Y1, -1, -1)):
            _rect(c, min(cx, cx + 7 * dx), cy if dy > 0 else cy - 1, 7, 1, accent, 150)
            _rect(c, cx if dx > 0 else cx - 1, min(cy, cy + 7 * dy), 1, 7, accent, 150)

        # grid + scanline
        for gy in (py0, (py0 + py1) // 2, py1):
            for gx in range(px0, px1, 5):
                _rect(c, gx, gy, 2, 1, highlight, 20)
        for k in range(1, 4):
            gx = px0 + (px1 - px0) * k // 4
            for gy in range(py0, py1, 5):
                _rect(c, gx, gy, 1, 2, highlight, 12)
        sweep_x = px0 + (px1 - px0) * gfx.ease_out(gfx.clamp((t - 0.05) / 0.7))
        if t < 1.0:
            _rect(c, sweep_x, py0 - 2, 1, py1 - py0 + 4,
                  highlight, int(26 * (1.0 - t)))

        names = {
            "sweep": ("LIQ HUNT", bad),
            "ob": ("ORDER BLOCK", good),
            "imbalance": ("FVG / GAP", accent2),
            "structure": ("BOS / STRUCTURE", accent2),
        }
        label, lcolor = names.get(variant, ("SMART MONEY", accent))
        _rect(c, X0 + 7, Y0 + 7, 3, 3, accent, 230)
        _draw_pixel_text(c, label, X0 + 14, Y0 + 5, lcolor, 215)
        _rect(c, X1 - 21, Y0 + 6, 2, 3, good, 150 + int(90 * (0.5 + 0.5 * math.sin(t * 5))))
        _draw_pixel_text(c, "TF15", X1 - 18, Y0 + 5, muted, 180)

        def vmap(v):
            return py1 - float(v) * (py1 - py0)

        def hline(v, color, alpha, xa, xb, dash=4, gap=3):
            if alpha <= 0:
                return
            y = int(round(vmap(v)))
            xx = xa
            while xx < xb:
                _rect(c, xx, y, min(dash, xb - xx), 1, color, int(alpha))
                xx += dash + gap

        def tag(txt, x, y, color, alpha=255):
            if alpha <= 0:
                return
            tw = len(txt) * 4 + 2
            _rect(c, x, y - 2, tw, 8, (6, 9, 12), int(alpha * 0.80))
            _rect(c, x, y - 2, tw, 1, color, int(alpha * 0.55))
            _draw_pixel_text(c, txt, x + 1, y, color, int(alpha))

        sweep = [
            (0.60, 0.55, 0.62, 0.53, 0), (0.55, 0.49, 0.57, 0.47, 0),
            (0.49, 0.45, 0.51, 0.43, 0), (0.45, 0.41, 0.47, 0.39, 0),
            (0.41, 0.43, 0.45, 0.40, 1), (0.43, 0.37, 0.44, 0.34, 0),
            (0.37, 0.40, 0.42, 0.36, 1), (0.40, 0.35, 0.41, 0.32, 0),
            (0.35, 0.38, 0.39, 0.34, 1), (0.38, 0.34, 0.39, 0.31, 0),
            (0.34, 0.36, 0.37, 0.33, 1), (0.36, 0.33, 0.38, 0.08, 0),
            (0.33, 0.47, 0.49, 0.31, 1), (0.47, 0.61, 0.63, 0.45, 1),
            (0.61, 0.73, 0.75, 0.59, 1), (0.73, 0.86, 0.90, 0.71, 1),
        ]
        ob = [
            (0.30, 0.34, 0.36, 0.29, 1), (0.34, 0.33, 0.36, 0.31, 0),
            (0.33, 0.38, 0.40, 0.32, 1), (0.38, 0.43, 0.45, 0.37, 1),
            (0.43, 0.41, 0.45, 0.39, 0), (0.41, 0.47, 0.49, 0.40, 1),
            (0.47, 0.52, 0.54, 0.46, 1), (0.52, 0.55, 0.57, 0.51, 1),
            (0.55, 0.47, 0.57, 0.45, 0), (0.47, 0.56, 0.58, 0.46, 1),
            (0.56, 0.64, 0.66, 0.55, 1), (0.64, 0.72, 0.74, 0.62, 1),
            (0.72, 0.67, 0.74, 0.65, 0), (0.67, 0.57, 0.68, 0.55, 0),
            (0.57, 0.49, 0.59, 0.47, 0), (0.49, 0.54, 0.56, 0.48, 1),
            (0.54, 0.66, 0.68, 0.53, 1),
        ]
        imbalance = [
            (0.36, 0.40, 0.42, 0.35, 1), (0.40, 0.38, 0.42, 0.36, 0),
            (0.38, 0.43, 0.45, 0.37, 1), (0.43, 0.41, 0.45, 0.39, 0),
            (0.41, 0.46, 0.48, 0.40, 1), (0.46, 0.44, 0.47, 0.42, 0),
            (0.44, 0.50, 0.52, 0.43, 1), (0.50, 0.72, 0.74, 0.56, 1),
            (0.72, 0.78, 0.80, 0.70, 1), (0.78, 0.84, 0.86, 0.76, 1),
            (0.84, 0.78, 0.86, 0.75, 0), (0.78, 0.68, 0.80, 0.66, 0),
            (0.68, 0.58, 0.70, 0.56, 0), (0.58, 0.55, 0.60, 0.53, 0),
            (0.55, 0.62, 0.64, 0.54, 1), (0.62, 0.72, 0.74, 0.60, 1),
            (0.72, 0.84, 0.86, 0.70, 1),
        ]
        structure = [
            (0.30, 0.35, 0.37, 0.28, 1), (0.35, 0.31, 0.37, 0.28, 0),
            (0.31, 0.39, 0.41, 0.30, 1), (0.39, 0.44, 0.46, 0.38, 1),
            (0.44, 0.39, 0.45, 0.36, 0), (0.39, 0.49, 0.51, 0.38, 1),
            (0.49, 0.57, 0.59, 0.47, 1), (0.57, 0.51, 0.58, 0.49, 0),
            (0.51, 0.62, 0.64, 0.50, 1), (0.62, 0.70, 0.73, 0.61, 1),
            (0.70, 0.64, 0.71, 0.62, 0), (0.64, 0.71, 0.73, 0.63, 1),
            (0.71, 0.59, 0.72, 0.57, 0), (0.59, 0.47, 0.60, 0.45, 0),
            (0.47, 0.41, 0.49, 0.39, 0), (0.41, 0.35, 0.43, 0.33, 0),
            (0.35, 0.30, 0.37, 0.28, 0),
        ]
        candles = {"sweep": sweep, "ob": ob, "imbalance": imbalance,
                   "structure": structure}.get(variant, sweep)
        step = (px1 - px0 - bw) / max(1, len(candles) - 1)

        # background mechanic zones
        pulse = 0.5 + 0.5 * math.sin(t * 3.4)
        if variant == "ob":
            zap = gfx.ease_out(gfx.clamp((t - 0.85) / 0.5))
            zx = px0 + step * 8
            zy0, zy1 = vmap(0.56), vmap(0.45)
            _rect(c, zx, zy0, px1 - zx, zy1 - zy0, good,
                  int((26 + 16 * pulse) * zap))
            _rect(c, zx, zy0, px1 - zx, 1, good, int(120 * zap))
            _rect(c, zx, zy1 - 1, px1 - zx, 1, good, int(120 * zap))
            tag("OB", zx + 2, zy0 + 1, good, int(235 * zap))
        elif variant == "imbalance":
            iap = gfx.ease_out(gfx.clamp((t - 0.85) / 0.5))
            fill = gfx.ease_in_out(gfx.clamp((t - 2.1) / 1.5))
            gx = px0 + step * 6 + bw
            gy0, gy1 = vmap(0.58), vmap(0.50)
            _rect(c, gx, gy0, px1 - gx, gy1 - gy0, accent2,
                  int((34 + 20 * pulse) * iap))
            _rect(c, gx, gy0, px1 - gx, max(1, int((gy1 - gy0) * fill)),
                  gfx.blend(muted, bg, 0.35), int(150 * iap))
            hline(0.58, accent2, 150 * iap, gx, px1)
            hline(0.50, accent2, 150 * iap, gx, px1)
            tag("FVG", px1 + 2, gy0 - 1, accent2, int(235 * iap))

        # candles
        for i, (o, cl, hi, lo, _bull) in enumerate(candles):
            p = gfx.ease_out(gfx.clamp((t - (0.12 + i * 0.034)) / 0.16))
            if p <= 0.01:
                continue
            x = px0 + i * step
            oy = vmap(o)
            cy = vmap(o + (cl - o) * p)
            hy = vmap(o + (hi - o) * p)
            ly = vmap(o + (lo - o) * p)
            color = good if cl >= o else bad
            top = min(oy, cy)
            body_h = max(2.0, abs(cy - oy))
            _rect(c, x + bw // 2, hy, 1, max(1.0, ly - hy), color, int(165 * min(1, p * 2)))
            _rect(c, x, top, bw, body_h, color, int(235 * min(1, p * 2)))
            _rect(c, x, top, bw, 1, highlight, int(60 * p))

        # mechanic overlays
        if variant == "sweep":
            ap = gfx.ease_out(gfx.clamp((t - 0.85) / 0.5))
            liq_v = 0.315
            xa = px0 + step * 5
            xb = px0 + step * 12 + bw
            hline(liq_v, bad, 170 * ap, xa, xb)
            for i in (7, 9, 11):
                xx = px0 + step * i + bw // 2
                _rect(c, xx - 2, vmap(0.265), 5, 1, bad, int(170 * ap))
                _rect(c, xx, vmap(0.265) - 2, 1, 5, bad, int(140 * ap))
            tag("LIQ", px1 + 2, vmap(liq_v) - 2, bad, int(230 * ap))
            tag("STOPS", xa - 20, vmap(0.175) - 1, bad, int(210 * ap))
            mk = gfx.ease_out(gfx.clamp((t - 1.05) / 0.35))
            if mk > 0:
                mx = px0 + step * 11 + bw // 2
                my = vmap(0.08)
                _pixel_ring(c, mx, my, 4 + 4 * pulse, highlight, int(150 * mk), step=3.0)
                _rect(c, mx - 1, my - 1, 3, 3, highlight, int(240 * mk))
                if t > 1.5:
                    ax0, ay0 = mx, my - 6
                    ax1, ay1 = mx, vmap(0.82)
                    _pixel_line(c, ax0, ay0, ax1, ay1, 1, highlight, 70)
                    _pixel_line(c, ax1 - 3, ay1 + 4, ax1, ay1, 1, highlight, 150)
                    _pixel_line(c, ax1 + 3, ay1 + 4, ax1, ay1, 1, highlight, 150)
        elif variant == "ob":
            touch = gfx.ease_out(gfx.clamp((t - 2.15) / 0.45))
            if touch > 0:
                tx = px0 + step * 13 + bw // 2
                ty = vmap(0.50)
                _pixel_ring(c, tx, ty, 3 + 4 * pulse, good, int(170 * touch), step=3.0)
        elif variant == "imbalance":
            if t > 2.9:
                tx = px0 + step * 13 + bw // 2
                ty = vmap(0.555)
                _pixel_ring(c, tx, ty, 4 + 3 * pulse, accent2,
                            int(150 * gfx.clamp((t - 2.9) / 0.4)), step=3.0)
        elif variant == "structure":
            # swing labels
            for idx, txt, col, at in (
                    (3, "HH", good, 0.9), (6, "HH", good, 1.2), (9, "HH", good, 1.5),
                    (4, "HL", accent2, 1.1), (7, "HL", accent2, 1.4), (10, "HL", accent2, 1.7)):
                la = gfx.clamp((t - at) / 0.3)
                if la <= 0:
                    continue
                lx = px0 + step * idx + bw // 2 - 4
                ly = vmap(candles[idx][2]) - 8 if txt == "HH" else vmap(candles[idx][3]) + 4
                _rect(c, lx - 1, ly - 1, 14, 7, (6, 9, 12), int(150 * la))
                _draw_pixel_text(c, txt, lx, ly, col, int(225 * la))
            bos = gfx.ease_out(gfx.clamp((t - 2.0) / 0.5))
            if bos > 0:
                hline(0.49, bad, 170 * bos, px0 + step * 7, px1)
                tag("BOS", px1 + 2, vmap(0.49) - 2, bad, int(235 * bos))
                if t > 2.6:
                    bx = px0 + step * 13 + bw // 2
                    by = vmap(0.49)
                    _pixel_ring(c, bx, by, 4 + 4 * pulse, bad, 170, step=3.0)
                    _pixel_line(c, bx, by + 5, bx, vmap(0.29), 1, bad, 80)
                    _pixel_line(c, bx - 3, vmap(0.29) - 4, bx, vmap(0.29), 1, bad, 160)
                    _pixel_line(c, bx + 3, vmap(0.29) - 4, bx, vmap(0.29), 1, bad, 160)

        # last price marker
        last = candles[-1]
        lx = px0 + step * (len(candles) - 1) + bw // 2
        ly = vmap(last[1])
        _rect(c, lx + 4, ly - 2, 13, 5, good, 190)
        _rect(c, lx + 5, ly - 1, 6, 1, (8, 14, 9), 180)

    def _draw_chart_panel_v2(self, c, t, chart, accent, accent2, highlight, good, bad, bg, card, muted):
        _rect(c, 52, 70, 168, 172, gfx.blend(card, (0, 0, 0), 0.06))
        _rect(c, 58, 76, 156, 160, gfx.blend(bg, accent, 0.12))
        _rect(c, 52, 70, 168, 2, accent, 170)
        _rect(c, 52, 70, 2, 172, accent, 70)
        # HUD corners + live tag
        for cx, cy, sx, sy in ((54, 72, 1, 1), (218, 72, -1, 1),
                               (54, 240, 1, -1), (218, 240, -1, -1)):
            _rect(c, min(cx, cx + 7 * sx), cy, 7, 1, accent, 150)
            _rect(c, cx, min(cy, cy + 7 * sy), 1, 7, accent, 150)
        _rect(c, 56, 74, 3, 3, bad, 210)
        _rect(c, 61, 75, 8, 1, muted, 100)
        for i in range(5):
            _rect(c, 60, 88 + i * 28, 152, 1, gfx.blend(muted, bg, 0.55))
        sx = 60 + int((t * 22) % 150)
        _rect(c, sx, 78, 1, 156, highlight, 14)

        if chart == "progress":
            for i in range(5):
                y = 92 + i * 26
                grow = gfx.ease_out(gfx.clamp((t - 0.10 - i * 0.07) / 0.4))
                base = 24 + 104 * (0.30 + 0.12 * i) + int(4 * math.sin(t * 1.4 + i))
                w = max(2, int(base * grow))
                _rect(c, 64, y, 132, 10, gfx.blend(bg, muted, 0.35), 210)
                _rect(c, 64, y, min(132, w), 10, accent if i % 2 else accent2, 225)
                _rect(c, 64, y, min(132, w), 2, highlight, 200)
                hx = 64 + min(132, w)
                _rect(c, hx - 2, y - 2, 2, 14, highlight, 180)
                _rect(c, 64 + int(132 * 0.8), y - 3, 1, 16, highlight, 60)
            _rect(c, 64, 226, 90, 2, muted, 120)
        elif chart == "timer":
            cx, cy, r = 136, 144, 50
            progress = 0.15 + 0.75 * gfx.ease_out(gfx.clamp(t / 2.8))
            for a in range(0, 360, 6):
                rad = math.radians(a)
                x = cx + math.cos(rad) * r
                y = cy + math.sin(rad) * r
                on = a / 360.0 <= progress
                _rect(c, x - 2, y - 2, 4, 4,
                      accent if on else gfx.blend(muted, bg, 0.55), 220 if on else 80)
            for a in range(0, 360, 30):
                rad = math.radians(a)
                _rect(c, cx + math.cos(rad) * (r + 5) - 1, cy + math.sin(rad) * (r + 5) - 1,
                      2, 2, muted, 100)
            hx = cx + math.cos(math.radians(progress * 360)) * r
            hy = cy + math.sin(math.radians(progress * 360)) * r
            _rect(c, hx - 2, hy - 2, 4, 4, highlight, 240)
            _rect(c, cx - 16, cy - 4, 32, 8, gfx.blend(card, accent, 0.2), 220)
            _rect(c, cx - 12, cy - 1, 24, 2, highlight, 200)
            for i in range(3):
                sy = 84 - int((t * 12 + i * 9) % 20)
                _rect(c, cx - 10 + i * 8, sy, 3, 3,
                      gfx.blend(highlight, bg, 0.4), 90)
        elif chart == "ecg":
            pts = []
            for i in range(56):
                x = 64 + i * 2.6
                base = 150
                u = (i * 0.35 + t * 2.2) % 6.0
                y = base
                if 2.5 < u < 2.8:
                    y = base - 44
                elif 2.8 <= u < 3.05:
                    y = base + 22
                elif 3.05 <= u < 3.3:
                    y = base - 14
                pts.append((x, y))
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                _pixel_line(c, x1, y1, x2, y2, 1, good, 190)
            if pts:
                hx, hy = pts[-1]
                _rect(c, hx - 2, hy - 2, 4, 4, highlight, 240)
                _rect(c, hx, 78, 1, 150, good, 22)
            _rect(c, 64, 220, 144, 1, muted, 80)
        elif chart == "funnel":
            for i, w in enumerate((150, 120, 90, 60)):
                grow = gfx.ease_out(gfx.clamp((t - 0.10 - i * 0.08) / 0.4))
                ww = max(4, int(w * grow))
                y = 88 + i * 34
                _rect(c, 136 - ww // 2, y, ww, 26, accent if i < 2 else accent2, 210)
                _rect(c, 136 - ww // 2, y, ww, 3, highlight, 180)
                _rect(c, 136 - ww // 2 + 4, y + 6, max(8, ww - 30), 2, bg, 90)
        elif chart == "line":
            pts = []
            for i in range(14):
                x = 64 + i * 10
                y = 190 - i * 6 - (i * 13) % 28 + int(math.sin(t * 0.7 + i) * 4)
                pts.append((x, y))
            draw = gfx.ease_out(gfx.clamp((t - 0.10) / 0.9))
            n = max(2, int(len(pts) * draw))
            shown = pts[:n]
            for (x1, y1), (x2, y2) in zip(shown, shown[1:]):
                _pixel_line(c, x1, y1, x2, y2, 1, accent2, 180)
            for x, y in shown[::3]:
                _rect(c, x - 1, y - 1, 3, 3, highlight, 200)
            if shown:
                hx, hy = shown[-1]
                _rect(c, hx - 2, hy - 2, 4, 4, highlight, 240)
                _rect(c, hx, 78, 1, 150, highlight, 22)
            for x in range(62, 210, 8):
                _rect(c, x, 120, 4, 1, highlight, 70)
        elif chart == "bars":
            for i in range(10):
                grow = gfx.ease_out(gfx.clamp((t - 0.10 - i * 0.04) / 0.4))
                x = 64 + i * 13
                h = max(2.0, (18 + (i * 17) % 60) * grow)
                _rect(c, x, 220 - h, 9, h, accent if i % 2 else accent2, 210)
                _rect(c, x, 220 - h, 9, 2, highlight, 180)
                if i == 9:
                    _rect(c, x - 1, 220 - h - 3, 11, 1, highlight, 110)
        else:
            closes = []
            built = 0
            for i in range(12):
                build = gfx.ease_out(gfx.clamp((t - 0.08 - i * 0.045) / 0.34))
                if build <= 0.01:
                    continue
                built += 1
                x = 64 + i * 12
                wobble = math.sin(t * 0.55 + i * 0.7) * 3
                base_y = 198 - i * 7 - (i * 13) % 24
                oy = base_y + wobble
                cy = oy - (8 + (i * 11) % 16)
                cy_b = oy + (cy - oy) * build
                hi = min(oy, cy_b) - (5 + (i * 7) % 10) * build
                lo = max(oy, cy_b) + (4 + (i * 5) % 8) * build
                color = good if cy < oy else bad
                _rect(c, x + 3, hi, 1, max(2, lo - hi), color, int(190 * build))
                _rect(c, x, min(oy, cy_b), 7, max(2, abs(cy_b - oy)), color, int(230 * build))
                if i == 11:
                    pulse = 0.5 + 0.5 * math.sin(t * 4.0)
                    _rect(c, x - 2, hi - 2, 11, max(4, lo - hi) + 4, highlight,
                          int(25 + 30 * pulse))
                closes.append((x + 3, cy_b))
            for (x1, y1), (x2, y2) in zip(closes, closes[1:]):
                _pixel_line(c, x1, y1, x2, y2, 1, accent2, 150)
            # target / entry / stop levels
            for x in range(62, 210, 8):
                _rect(c, x, 108, 4, 1, highlight, 80)
                _rect(c, x, 168, 4, 1, accent2, 55)
                _rect(c, x, 208, 4, 1, bad, 45)
            _rect(c, 198, 105, 12, 6, highlight, 120)
            _rect(c, 198, 165, 12, 6, accent2, 100)
            _rect(c, 198, 205, 12, 6, bad, 90)
            for i in range(12):
                grow = gfx.ease_out(gfx.clamp((t - 0.22 - i * 0.04) / 0.4))
                h = max(1.0, (4 + (i * 7) % 12) * grow)
                x = 64 + i * 12
                _rect(c, x, 232 - h, 7, h, accent if i % 3 else accent2, 60)
            if closes:
                lx, ly = closes[-1]
                _rect(c, lx - 1, ly - 1, 3, 3, highlight, 230)
                for yy in range(int(ly) + 4, 232, 4):
                    _rect(c, lx, yy, 1, 2, highlight, 55)
                _rect(c, 196, ly - 3, 14, 6, good, 180)
                _rect(c, 197, ly - 2, 5, 1, (10, 14, 10), 180)
                for s in range(3):
                    _rect(c, lx + math.sin(t * 6 + s) * 4, ly - 6 - s * 3,
                          1, 1, highlight, 120)

        # live crosshair: a cursor walks across the chart, with a compact tooltip
        if chart in ("progress", "line", "bars", "candles", "timer"):
            cx = 66 + int((t * 18) % 140)
            cy = 126 + int(math.sin(t * 0.85) * 34)
            for yy in range(82, 238, 4):
                _rect(c, cx, yy, 1, 2, highlight, 28)
            for xx in range(64, 214, 4):
                _rect(c, xx, cy, 2, 1, highlight, 22)
            _rect(c, cx - 2, cy - 2, 5, 5, bg, 210)
            _rect(c, cx - 1, cy - 1, 3, 3, highlight, 230)
            tw = 48
            tx = cx + 6 if cx < 154 else cx - tw - 6
            ty = max(82, min(194, cy - 14))
            _rect(c, tx, ty, tw, 22, gfx.blend(card, (0, 0, 0), 0.04), 235)
            _rect(c, tx, ty, tw, 1, accent, 180)
            _rect(c, tx + 4, ty + 5, 20, 2, highlight, 190)
            _rect(c, tx + 4, ty + 10, 28, 2, good, 155)
            _rect(c, tx + 4, ty + 15, 15, 1, muted, 110)

    def _draw_cards(self, c, scene, t):
        kind = str(scene.get("kind") or "")
        profile = self.profile
        raw = (profile.get("cards_by_kind", {}).get(kind)
               or profile.get("cards")
               or [("ГЛАВНОЕ", "3", "accent"), ("ИТОГ", "1", "green")])
        color_map = {
            "accent": tuple(gfx.ACCENT), "accent2": tuple(gfx.ACCENT2),
            "green": tuple(gfx.GREEN), "bad": tuple(gfx.BAD),
            "highlight": tuple(gfx.HIGHLIGHT),
        }
        sparks = (
            (0.18, 0.32, 0.26, 0.52, 0.44, 0.72, 0.92),
            (0.74, 0.61, 0.68, 0.45, 0.52, 0.34, 0.28),
        )
        cards = []
        for i, item in enumerate(raw[:2]):
            label, value = item[0], item[1]
            color = color_map.get(item[2] if len(item) > 2 else "accent",
                                  tuple(gfx.ACCENT))
            spark = item[3] if len(item) > 3 else sparks[i % 2]
            if kind in ("problem", "error") and i == 0:
                color = tuple(gfx.BAD)
                spark = tuple(reversed(spark))
            cards.append((label, value, color, spark))
        positions = ((30, 1076, 276, 138, -1, 0.38), (774, 1110, 276, 132, 1, 0.52))

        for card_index, ((label, value, color, spark), (x, y, w, h, side, delay)) in enumerate(zip(cards, positions)):
            k = gfx.clamp((t - delay) / 0.55)
            if k <= 0.01:
                continue
            slide = gfx.ease_out_back(k, 1.5)
            dx = int((1 - slide) * side * 210)
            yy = y + int(math.sin(t * 1.3 + side) * 1.6)
            xx = x + dx
            panel = skia.Rect.MakeXYWH(xx, yy, w, h)
            pulse = 0.5 + 0.5 * math.sin(t * 3.4 + side)
            border_a = int(150 + 70 * pulse * k)
            gfx.rrect(c, xx, yy, w, h, 16, fill=(4, 8, 14), alpha=int(220 * k),
                      stroke=color, sw=1.4)
            gfx.rrect(c, xx + 2, yy + 2, w - 4, h - 4, 14, fill=None,
                      stroke=color, sw=0.6, alpha=border_a)
            # HUD corner brackets
            arm = 14
            for cx, cy, sx, sy in ((xx + 8, yy + 8, 1, 1), (xx + w - 8, yy + 8, -1, 1),
                                   (xx + 8, yy + h - 8, 1, -1), (xx + w - 8, yy + h - 8, -1, -1)):
                gfx.line(c, cx, cy, cx + arm * sx, cy, color, 2, int(190 * k), cap=False)
                gfx.line(c, cx, cy, cx, cy + arm * sy, color, 2, int(190 * k), cap=False)
            # header
            gfx.dot(c, xx + 18, yy + 24, 3.5, color, int(220 * k))
            gfx.draw_text(c, label, xx + 28, yy + 30, "mono", 15, gfx.MUTED,
                          int(220 * k), tracking=1.4)
            gfx.draw_text(c, f"{card_index + 1:02d}", xx + w - 16, yy + 29,
                          "mono", 11, color, int(150 * k), "right", tracking=1.0)
            # big value
            gfx.draw_text(c, _count_value(value, k), xx + 18, yy + 68, "black", 34,
                          color, int(250 * k), tracking=-0.7)

            # chart area
            cx0, cy0 = xx + 18, yy + 82
            cw, chh = w - 36, h - 94
            c.save()
            c.clipRect(skia.Rect.MakeXYWH(cx0, cy0, cw, chh))
            for gi in range(3):
                gy = cy0 + chh * (0.25 + gi * 0.25)
                for gx in range(int(cx0), int(cx0 + cw), 10):
                    _rect(c, gx, gy, 4, 1, gfx.MUTED, 26)
            draw_k = gfx.clamp((t - delay - 0.10) / 0.70)
            if card_index == 0:
                # glowing area/line chart
                n = len(spark)
                pts = []
                for i, v in enumerate(spark):
                    px = cx0 + cw * i / (n - 1)
                    py = cy0 + chh - 3 - v * (chh - 7)
                    pts.append((px, py))
                visible = 1 + int(draw_k * (n - 1))
                shown = pts[:visible]
                if visible < n and shown:
                    nxt = pts[visible]
                    u = (draw_k * (n - 1)) - (visible - 1)
                    shown = shown + [(shown[-1][0] + (nxt[0] - shown[-1][0]) * u,
                                      shown[-1][1] + (nxt[1] - shown[-1][1]) * u)]
                if len(shown) >= 2:
                    area = skia.Path()
                    area.moveTo(shown[0][0], cy0 + chh)
                    for px, py in shown:
                        area.lineTo(px, py)
                    area.lineTo(shown[-1][0], cy0 + chh)
                    area.close()
                    fill = skia.Paint(AntiAlias=True)
                    fill.setShader(skia.GradientShader.MakeLinear(
                        [skia.Point(0, cy0), skia.Point(0, cy0 + chh)],
                        [gfx.col(color, 95), gfx.col(color, 0)],
                        [0.0, 1.0],
                    ))
                    c.drawPath(area, fill)
                    for (x1, y1), (x2, y2) in zip(shown, shown[1:]):
                        gfx.glow_line(c, x1, y1, x2, y2, color, 3, int(230 * k))
                    lx, ly = shown[-1]
                    gfx.dot(c, lx, ly, 5, color, int(250 * k))
                    gfx.dot(c, lx, ly, 11, color, int(55 * k))
                    _rect(c, lx, cy0 + 1, 1, chh - 2, color, 40)
                    # trailing sparks
                    for si in range(3):
                        sx = lx - 10 - si * 9
                        sy = ly + math.sin(t * 5 + si) * 4
                        gfx.dot(c, sx, sy, max(1.5, 3 - si * 0.6), color, int(90 * k))
            else:
                # animated bars with staggered bounce
                n = len(spark)
                bw = cw / n * 0.62
                for i, v in enumerate(spark):
                    bx = cx0 + cw * i / n + (cw / n - bw) / 2
                    bk = gfx.clamp((t - delay - 0.14 - i * 0.045) / 0.38)
                    bk = gfx.ease_out_back(bk, 1.8) if bk < 1.0 else 1.0
                    bh = max(2.0, (chh - 4) * v * bk)
                    by = cy0 + chh - bh
                    bar_color = color if i % 2 == 0 else tuple(gfx.ACCENT2)
                    gfx.rrect(c, bx, by, bw, bh, 2.5, fill=bar_color,
                              alpha=int(210 * k))
                    gfx.rrect(c, bx, by, bw, min(3, bh), 2.5, fill=tuple(gfx.HIGHLIGHT),
                              alpha=int(190 * k))
                    if i == n - 1:
                        gfx.dot(c, bx + bw / 2, by - 3, 3, tuple(gfx.HIGHLIGHT),
                                int(220 * k))
                # target line
                ty = cy0 + chh * 0.28
                for gx in range(int(cx0), int(cx0 + cw), 10):
                    _rect(c, gx, ty, 5, 1, tuple(gfx.HIGHLIGHT), 70)
            c.restore()

            # scan shine
            scan = (t * 0.42 + side * 0.23) % 1.0
            bx = xx + scan * (w + 80) - 40
            shine = skia.Path()
            shine.moveTo(bx, yy + 4)
            shine.lineTo(bx + 26, yy + 4)
            shine.lineTo(bx + 8, yy + h - 4)
            shine.lineTo(bx - 18, yy + h - 4)
            shine.close()
            sp = skia.Paint(AntiAlias=True)
            sp.setColor(gfx.col(tuple(gfx.TEXT), int(16 * k)))
            c.drawPath(shine, sp)

    def _draw_ticker(self, c, t):
        text = str(self.profile.get("ticker") or "").strip()
        if not text:
            return
        y = 1632
        gfx.rrect(c, 40, y, config.W - 80, 34, 10, fill=(4, 8, 12), alpha=120)
        tw = gfx.text_w(text, "mono", 18, 1.2)
        span = tw + 90
        start = 54 - int((t * 48) % span)
        for k in range(2):
            gfx.draw_text(c, text, start + k * span, y + 23, "mono", 18,
                          gfx.MUTED, 150, tracking=1.2)

    def _draw_disclaimer(self, c):
        text = str(self.settings.get("disclaimer") or "").strip()
        if not text:
            return
        gfx.draw_text(c, text.upper(), config.W / 2, 1808, "mono", 15,
                      gfx.MUTED, 120, "center", tracking=1.0)

    def _draw_mascot(self, c, t, anim, tint):
        if self.settings.get("pixel_mascot", True) is False:
            return
        jump = 0
        shake = 0
        if anim in ("victory", "happy"):
            jump = int(abs(math.sin(t * 7.0)) * 4)
        elif anim == "error":
            shake = int(math.sin(t * 22.0) * 2)
        bob = int(math.sin(t * 3.1) * 1.2)
        x = SW - 34 + shake
        y = 312 - jump + bob
        body = (228, 78, 60)
        light = (255, 148, 96)
        dark = (118, 32, 34)
        _rect(c, x + 1, y + 15, 14, 3, (0, 0, 0), 90)
        _rect(c, x + 2, y + 2, 12, 13, body)
        _rect(c, x + 3, y + 1, 10, 2, body)
        _rect(c, x + 4, y + 3, 5, 2, light, 220)
        _rect(c, x + 3, y + 12, 10, 3, dark, 180)
        # feet
        _rect(c, x + 4, y + 14, 3, 3, dark)
        _rect(c, x + 10, y + 14, 3, 3, dark)
        blink = int(t * 2.2) % 6 == 0
        if anim == "error":
            _rect(c, x + 5, y + 6, 1, 1, dark)
            _rect(c, x + 7, y + 6, 1, 1, dark)
            _rect(c, x + 5, y + 8, 1, 1, dark)
            _rect(c, x + 7, y + 8, 1, 1, dark)
            _rect(c, x + 9, y + 6, 1, 1, dark)
            _rect(c, x + 11, y + 6, 1, 1, dark)
            _rect(c, x + 9, y + 8, 1, 1, dark)
            _rect(c, x + 11, y + 8, 1, 1, dark)
        elif blink:
            _rect(c, x + 5, y + 7, 3, 1, dark)
            _rect(c, x + 9, y + 7, 3, 1, dark)
        else:
            _rect(c, x + 5, y + 6, 3, 3, (248, 248, 255))
            _rect(c, x + 9, y + 6, 3, 3, (248, 248, 255))
            _rect(c, x + 6, y + 7, 1, 1, dark)
            _rect(c, x + 10, y + 7, 1, 1, dark)
        if anim in ("victory", "happy"):
            _rect(c, x + 6, y + 11, 4, 1, dark)
            _rect(c, x + 5, y + 10, 1, 1, dark)
            _rect(c, x + 11, y + 10, 1, 1, dark)
        elif anim in ("sad", "error"):
            _rect(c, x + 7, y + 12, 3, 1, dark)
        elif anim in ("talk", "explain", "point", "show"):
            _rect(c, x + 7, y + 11, 3, 2, dark)
        else:
            _rect(c, x + 7, y + 11, 3, 1, dark)
        _rect(c, x + 3, y + 5, 1, 2, light, 180)

    def _draw_character_fx(self, c, scene, t, x, y, char_w, scale, anim):
        bg, card, accent, accent2, highlight, good, bad, text, muted = self._palette()
        kind = scene.get("kind", "statement")
        fade = min(1.0, max(0.0, t / 0.5))
        if anim in ("victory", "happy") or kind == "cta":
            for i in range(18):
                px = (i * 47 + int(t * 26)) % SW
                py = (i * 29 + int(t * (18 + i % 5))) % 210
                color = (good, accent, accent2, highlight)[i % 4]
                _rect(c, px, py, 2, 2, color, int(150 * fade))
        if anim == "error":
            for i in range(4):
                gy = 30 + (i * 37 + int(t * 13)) % 170
                _rect(c, (i * 53) % SW, gy, 18 + (i * 7) % 24, 1, bad, 80)
        left = x - 24
        right = x + char_w + 6
        rows = (y + 16, y + 52, y + 86)
        if kind in ("chart", "stat", "bars", "dashboard", "terminal"):
            icons = (("arrow_up", good), ("coin", (255, 198, 86)))
        elif kind in ("checklist", "timeline", "compare"):
            icons = (("check", good), ("star", highlight))
        elif kind == "cta":
            icons = (("heart", accent2), ("star", (255, 198, 86)))
        elif anim == "error":
            icons = (("cross", bad), ("question", (255, 198, 86)))
        elif anim == "think":
            icons = (("question", highlight), ("coin", (255, 198, 86)))
        elif anim == "show":
            icons = (("coin", (255, 198, 86)), ("check", good))
        else:
            icons = (("question", accent), ("star", (255, 198, 86)))
        for i, (name, color) in enumerate(icons):
            bob = math.sin(t * 2.4 + i * 1.7) * 4
            ix = left if i % 2 == 0 else right
            iy = rows[i] + bob
            _draw_icon(c, name, ix, iy, color, 2, int(190 * fade))
        if t < 0.55:
            k = 1.0 - t / 0.55
            for i in range(14):
                ang = i * math.pi * 2 / 14
                r = 14 + 62 * (t / 0.55)
                px = x + char_w / 2 + math.cos(ang) * r
                py = y + 58 * scale + math.sin(ang) * r * 0.7
                _rect(c, px, py, 2, 2, accent if i % 2 else highlight, int(150 * k))

    def _draw_atmosphere(self, c, t, scene_index, tint, accent, accent2, highlight, kind, visual):
        """Dust, light shafts, bokeh and mood layers that make the flat set feel deep."""
        good = tuple(gfx.GREEN)
        if visual in ("chart", "terminal", "phone"):
            gfx.orb(c, 136, 152, 118, accent, 8, 3)
        for i in range(3):
            x = -24 + i * 104 + math.sin(t * 0.27 + i * 1.7) * 14
            path = skia.Path()
            path.moveTo(x, 0)
            path.lineTo(x + 24, 0)
            path.lineTo(x + 88, SH * 0.72)
            path.lineTo(x + 46, SH * 0.72)
            path.close()
            paint = skia.Paint(AntiAlias=False)
            paint.setColor(gfx.col(highlight, 9 + i * 2))
            c.drawPath(path, paint)
        for i in range(38):
            depth = 0.32 + (i % 5) * 0.14
            px = (i * 71 + int(t * (4 + i % 4) * depth * 2)) % (SW + 24) - 12
            py = 40 + (i * 37 + int(t * (2 + i % 3) * depth)) % 286
            alpha = int(14 + 42 * depth)
            size = 1 if depth < 0.62 else 2
            color = highlight if i % 7 == 0 else tint
            _rect(c, px, py, size, size, color, alpha)
        for i in range(7):
            bx = (i * 47 + int(t * (2 + i % 2))) % SW
            by = 48 + (i * 31) % 104
            radius = 4 + (i % 3) * 2
            gfx.orb(c, bx, by, radius, tint if i % 2 else highlight,
                    7 + (i % 3) * 2, 2)
        if kind in ("problem", "sad") and visual == "room":
            for i in range(16):
                rx = 156 + (i * 13 + int(t * 26)) % 74
                ry = 78 + (i * 19 + int(t * 52)) % 80
                _rect(c, rx, ry, 1, 3 + (i % 3), (170, 210, 235), 42)
        if kind in ("cta", "hook") or visual in ("chart", "terminal"):
            for i in range(8):
                fx = 24 + (i * 41 + int(t * 9)) % 220
                fy = 74 + (i * 27 + int(t * 6)) % 96
                pulse = 35 + int(35 * (0.5 + 0.5 * math.sin(t * 2.7 + i)))
                _pixel(c, fx, fy, (255, 220, 120), pulse)
        if visual in ("chart", "terminal"):
            gfx.orb(c, 214, 62, 10 + int(3 * (0.5 + 0.5 * math.sin(t * 1.9))),
                    highlight, 18, 2)
        for side in (0, 1):
            for i in range(5):
                lx = (3 + i * 4) if side == 0 else (SW - 4 - i * 4)
                ly = 318 + i * 12 + int(math.sin(t * 1.1 + i + side) * 2)
                _rect(c, lx, ly, 3 + (i % 2), 9 - i, 
                      gfx.blend(good if "fitness" in str(self.profile) else accent, (0, 0, 0), 0.62), 60)

    # ------------------------------------------------------ scene dioramas
    def _draw_topic_mood(self, c, t, scene_index, kind, tint, accent, accent2,
                         highlight, good, bad, text, muted, bg, card):
        """Per-scene lighting for gym / kitchen / office / classroom topics."""
        # tinted haze from the top and a soft horizon glow
        for i in range(9):
            _rect(c, 0, i * 9, SW, 9, tint, 5)
            _rect(c, 0, 314 - i * 9, SW, 9, tint, 3)
        gfx.orb(c, SW / 2, 338, 122, tint, 7, 3)
        # moving light shafts
        for i in range(3):
            x = -28 + i * 116 + math.sin(t * 0.3 + i * 1.6) * 12
            path = skia.Path()
            path.moveTo(x, 0)
            path.lineTo(x + 26, 0)
            path.lineTo(x + 84, 318)
            path.lineTo(x + 40, 318)
            path.close()
            paint = skia.Paint(AntiAlias=False)
            paint.setColor(gfx.col(highlight, 7 + i * 2))
            c.drawPath(path, paint)
        # dust and sparks
        for i in range(24):
            px = (i * 61 + int(t * (2 + i % 3))) % SW
            py = 60 + (i * 47 + int(t * (1 + i % 2))) % 250
            _pixel(c, px, py, highlight if i % 6 else tint, 30 + (i % 4) * 12)
        # large, low-contrast scene emblem
        emblem = {
            "hook": "star", "problem": "cross", "statement": "question",
            "checklist": "check", "dashboard": "check", "chart": "coin",
            "diagram": "question", "compare": "check", "cta": "heart",
            "insight": "star", "solution": "check", "stat": "coin",
            "bars": "coin", "quote": "question", "timeline": "check",
        }.get(kind, "star")
        _draw_icon(c, emblem, 18, 246, tint, 5, 13)
        _draw_icon(c, emblem, 226, 238, tint, 4, 10)
        # light rain on the night preset for tense scenes
        if scene_index % 4 == 3 and kind in ("problem", "statement", "diagram"):
            for i in range(18):
                rx = (i * 43 + int(t * 30)) % SW
                ry = 70 + (i * 37 + int(t * 70)) % 230
                _rect(c, rx, ry, 1, 4, (170, 210, 235), 30)

    def _bg_gradient(self, c, top, bottom):
        for i in range(24):
            u = i / 23.0
            _rect(c, 0, i * 20, SW, 21, gfx.blend(top, bottom, u))

    def _gallery_frame(self, c, x, y, w, h, art, glow):
        _rect(c, x - 3, y - 3, w + 6, h + 6, (10, 7, 12), 245)
        _rect(c, x - 2, y - 2, w + 4, 2, (214, 190, 120), 220)
        _rect(c, x - 2, y + h, w + 4, 2, (150, 128, 80), 200)
        _rect(c, x, y, w, h, gfx.blend((16, 12, 24), art, 0.28), 240)
        gfx.orb(c, x + w / 2, y + h / 2, w * 0.45, glow, 10, 3)
        for i in range(3):
            ax = x + 6 + (i * 13) % max(7, w - 14)
            ay = y + 7 + (i * 17) % max(7, h - 14)
            _rect(c, ax, ay, 5 + (i * 3) % 8, 5 + (i * 5) % 9,
                  (art, glow, (240, 220, 140))[i % 3], 200)
        _pixel_ring(c, x + w * 0.62, y + h * 0.42, min(w, h) * 0.22, glow, 180, 4)
        _rect(c, x + 5, y + h - 4, w - 10, 1, (240, 230, 200), 60)

    def _bg_skyline(self, c, t, scene_index, tint, accent, accent2, highlight,
                    good, bad, text, muted, bg, card):
        self._bg_gradient(c, (5, 7, 20), (20, 18, 48))
        # aurora ribbons
        for band in range(3):
            for x in range(0, SW, 4):
                yy = 82 + band * 30 + math.sin(x * 0.035 + t * 0.8 + band * 1.7) * 12
                col = gfx.blend((70, 110, 255), (90, 255, 210),
                                0.5 + 0.5 * math.sin(x * 0.012 + band))
                _rect(c, x, yy, 4, 16 + band * 4, col, 8 + band * 3)
        for i in range(46):
            sx = (i * 61 + 11) % SW
            sy = (i * 37 + 9) % 150
            tw = 0.4 + 0.6 * (0.5 + 0.5 * math.sin(t * 2.2 + i * 1.3))
            _pixel(c, sx, sy, highlight if i % 5 else text, int(90 * tw))
        # moon and its halo
        mx, my = 232, 96
        gfx.orb(c, mx, my, 34, (140, 170, 255), 18, 4)
        for dy in range(-11, 12):
            half = int(math.sqrt(max(0, 121 - dy * dy)))
            _rect(c, mx - half, my + dy, half * 2, 1, (222, 228, 210), 175)
        for cx0, cy0, rr in ((-3, -2, 2), (2, 3, 2), (0, 5, 1)):
            _rect(c, mx + cx0, my + cy0, rr, rr, (186, 196, 180), 140)
        # far skyline
        for i in range(14):
            w = 16 + (i * 9) % 14
            h = 24 + (i * 17) % 52
            x = (i * 23 - 8) % (SW + 20) - 10
            y = 224 - h
            _rect(c, x, y, w, h, gfx.blend((10, 14, 32), tint, 0.14), 210)
            for wy in range(y + 6, 220, 9):
                for wx in range(x + 3, x + w - 2, 8):
                    if (wx + wy + i) % 5 < 2:
                        _rect(c, wx, wy, 2, 2, highlight, 30)
        # near skyline with neon signs
        for i in range(10):
            w = 20 + (i * 13) % 18
            h = 38 + (i * 19) % 62
            x = (i * 31 + 5) % (SW + 30) - 15
            y = 250 - h
            _rect(c, x, y, w, h, gfx.blend((8, 11, 26), tint, 0.10), 235)
            _rect(c, x, y, w, 2, gfx.blend(accent2, (0, 0, 0), 0.3), 100)
            for wy in range(y + 7, 246, 10):
                for wx in range(x + 4, x + w - 3, 9):
                    if (wx * 3 + wy + i) % 7 < 3:
                        _rect(c, wx, wy, 3, 3, highlight if i % 3 else accent2, 55)
            if i in (2, 6):
                _rect(c, x + 2, y + 8, 2, min(h - 16, 34), accent, 150)
                _rect(c, x + 2, y + 8, 2, 4, (255, 255, 255), 180)
        # flying traffic
        for i in range(3):
            fx = (i * 97 + int(t * (8 + i * 5))) % (SW + 40) - 20
            fy = 116 + i * 24 + int(math.sin(t * 1.4 + i) * 4)
            _rect(c, fx, fy, 7, 2, (10, 12, 18), 220)
            _pixel(c, fx - 1, fy, (255, 90, 90), 190)
            _pixel(c, fx + 7, fy, (90, 220, 255), 190)
            _rect(c, fx - 10, fy + 1, 10, 1, accent2, 50)
        # rooftop deck
        _rect(c, 0, 330, SW, 4, gfx.blend(tint, (0, 0, 0), 0.25), 220)
        _rect(c, 0, 332, SW, 1, accent, 160)
        for i in range(0, SW, 18):
            _rect(c, i, 338, 9, 2, accent2, 20)
        for i in range(6):
            gfx.orb(c, 30 + i * 44, 340, 20, accent2, 6, 2)

    def _bg_library(self, c, t, scene_index, tint, accent, accent2, highlight,
                    good, bad, text, muted, bg, card):
        self._bg_gradient(c, (18, 11, 8), (52, 30, 18))
        # three arched windows with night glass
        for i, ax in enumerate((58, 116, 174)):
            _rect(c, ax + 2, 98, 38, 116, (8, 13, 24), 225)
            for k in range(7):
                _rect(c, ax + 2 + k * 3, 98 - (7 - k), 38 - k * 6, 2,
                      (8, 13, 24), 225)
            _rect(c, ax + 5, 104, 32, 107, gfx.blend((8, 14, 30), tint, 0.18), 235)
            for j in range(6):
                _pixel(c, ax + 8 + (j * 9) % 27, 110 + (j * 17) % 78,
                       highlight, 70 + int(50 * (0.5 + 0.5 * math.sin(t + j))))
            _rect(c, ax + 21, 104, 1, 107, (10, 16, 26), 190)
            _rect(c, ax + 5, 154, 32, 1, (10, 16, 26), 190)
            gfx.orb(c, ax + 21, 148, 14, (255, 190, 100), 8, 2)
        # warm hanging lamps
        for lx in (54, 216):
            _rect(c, lx, 42, 2, 18, (40, 30, 22), 220)
            _rect(c, lx - 7, 58, 16, 4, (230, 186, 110), 230)
            gfx.orb(c, lx, 64, 26, (255, 196, 110), 16, 3)
        # bookshelves on both sides
        book_cols = ((170, 66, 58), (70, 118, 160), (198, 156, 64),
                     (92, 150, 96), (150, 94, 160), (196, 110, 72))
        for side in (0, 1):
            sx = 0 if side == 0 else 224
            _rect(c, sx, 74, 46, 262, (38, 24, 16), 245)
            _rect(c, sx + (0 if side == 0 else 43), 74, 3, 262,
                  (82, 54, 32), 245)
            for row in range(9):
                y = 80 + row * 28
                _rect(c, sx, y + 24, 46, 3, (24, 14, 10), 245)
                for b in range(10):
                    bw = 3
                    bh = 11 + (b * 7 + row * 5) % 13
                    bx = sx + 3 + b * 4
                    _rect(c, bx, y + 24 - bh, bw, bh,
                          book_cols[(b + row) % len(book_cols)], 225)
                    if b % 4 == 0:
                        _rect(c, bx, y + 24 - bh, 1, bh, (255, 244, 220), 40)
        # floating pages
        for i in range(7):
            px = 24 + (i * 41 + int(t * 5)) % 214
            py = 138 + (i * 53 + int(t * 3)) % 128
            c.save()
            c.translate(px, py)
            c.rotate(math.sin(t * 0.9 + i) * 0.18)
            _rect(c, -4, -5, 9, 11, (236, 230, 208), 190)
            _rect(c, -2, -3, 5, 1, (120, 108, 88), 150)
            _rect(c, -2, 0, 6, 1, (120, 108, 88), 130)
            _rect(c, -2, 3, 4, 1, (120, 108, 88), 110)
            c.restore()
        # wooden floor and a worn rug
        for i in range(8):
            _rect(c, 0, 332 + i * 18, SW, 2, (74, 46, 26), 120)
        for i in range(10):
            _rect(c, (i * 31 + 7) % SW, 334, 2, 128, (46, 28, 18), 90)
        _rect(c, 82, 330, 106, 54, (96, 30, 30), 60)
        _rect(c, 92, 334, 86, 46, (120, 42, 38), 42)
        for i in range(5):
            _rect(c, 96 + i * 17, 334, 1, 46, (230, 190, 130), 45)

    def _bg_gallery(self, c, t, scene_index, tint, accent, accent2, highlight,
                    good, bad, text, muted, bg, card):
        self._bg_gradient(c, (18, 9, 24), (44, 18, 52))
        for x in range(0, SW, 54):
            _rect(c, x, 58, 1, 274, (255, 255, 255), 10)
        # spotlights
        for i, sx in enumerate((44, 135, 226)):
            path = skia.Path()
            path.moveTo(sx - 9, 0)
            path.lineTo(sx + 9, 0)
            path.lineTo(sx + 42, 330)
            path.lineTo(sx - 42, 330)
            path.close()
            paint = skia.Paint(AntiAlias=False)
            paint.setColor(gfx.col(highlight, 8 + i * 2))
            c.drawPath(path, paint)
        # framed pieces at both sides
        self._gallery_frame(c, 10, 150, 58, 68, (255, 108, 188), accent2)
        self._gallery_frame(c, 202, 146, 58, 72, (90, 220, 255), (255, 190, 90))
        # floating paint and color chips
        for i in range(12):
            px = (i * 47 + int(t * (3 + i % 3))) % SW
            py = 120 + (i * 31 + int(t * (2 + i % 2))) % 150
            col = (accent2, (255, 108, 188), (90, 220, 255), accent)[i % 4]
            gfx.orb(c, px, py, 3 + i % 3, col, 60, 2)
            if i % 3 == 0:
                _rect(c, px, py, 4, 2, (255, 244, 220), 100)
        # polished floor with coloured reflections
        _rect(c, 0, 330, SW, 5, (18, 10, 24), 235)
        _rect(c, 0, 332, SW, 1, accent2, 150)
        for i in range(8):
            _rect(c, 14 + i * 33, 340 + (i % 3) * 8, 18, 2,
                  (255, 108, 188) if i % 3 == 0 else accent2, 24)
        for i in range(4):
            gfx.orb(c, 40 + i * 64, 420, 34, accent2 if i % 2 else tint, 7, 2)

    def _bg_sound(self, c, t, scene_index, tint, accent, accent2, highlight,
                  good, bad, text, muted, bg, card):
        self._bg_gradient(c, (4, 15, 18), (10, 36, 38))
        # acoustic foam diamonds
        for side in (0, 1):
            x0 = 2 if side == 0 else SW - 58
            for gy in range(60, 226, 12):
                for gx in range(0, 56, 12):
                    shade = gfx.blend((8, 24, 26), (20, 58, 56),
                                      0.5 + 0.5 * math.sin(gx * 0.2 + gy * 0.3))
                    _rect(c, x0 + gx + 2, gy, 8, 4, shade, 175)
                    _rect(c, x0 + gx + 4, gy + 4, 4, 4, shade, 175)
        # big waveform behind the character
        cy0 = 188
        for x in range(8, SW - 8, 3):
            amp = 4 + 26 * abs(math.sin(x * 0.045 + t * 3.2)) * (
                0.35 + 0.65 * abs(math.sin(x * 0.011 + t * 0.7)))
            _rect(c, x, cy0 - amp, 2, amp * 2, gfx.blend(accent2, highlight, 0.45), 34)
            _rect(c, x, cy0 - amp, 2, 2, highlight, 95)
            _rect(c, x, cy0 + amp - 2, 2, 2, accent2, 85)
        # vinyl record
        vx, vy, vr = 50, 170, 27
        gfx.orb(c, vx, vy, vr, (5, 8, 10), 235, 1)
        for r0 in (24, 20, 16, 12):
            _pixel_ring(c, vx, vy, r0, accent2, 55, 4)
        gfx.orb(c, vx, vy, 8, accent, 190, 2)
        _pixel(c, vx - 2, vy - 2, highlight, 220)
        _rect(c, vx + 10, vy - 12, 12, 2, (255, 255, 255), 28)
        # side equalizers
        for side in (0, 1):
            for i in range(7):
                bh = 8 + int(28 * abs(math.sin(t * 3.1 + i * 0.8 + side)))
                bx = 4 + i * 4 if side == 0 else SW - 8 - i * 4
                _rect(c, bx, 330 - bh, 3, bh, accent if i % 2 else accent2, 120)
                _rect(c, bx, 330 - bh, 3, 2, highlight, 180)
        # floating notes
        for i in range(6):
            nx = 80 + (i * 37 + int(t * 8)) % 170
            ny = 120 + (i * 43 + int(t * 4)) % 120
            _rect(c, nx, ny, 4, 3, highlight, 90)
            _rect(c, nx + 3, ny - 6, 1, 7, highlight, 90)
        _rect(c, 0, 330, SW, 4, (6, 22, 24), 235)
        _rect(c, 0, 332, SW, 1, accent2, 170)

    def _bg_radar(self, c, t, scene_index, tint, accent, accent2, highlight,
                  good, bad, text, muted, bg, card):
        self._bg_gradient(c, (4, 12, 26), (8, 28, 48))
        for x in range(0, SW, 18):
            _rect(c, x, 54, 1, 286, (90, 170, 255), 9)
        for y in range(72, 340, 18):
            _rect(c, 0, y, SW, 1, (90, 170, 255), 9)
        cx, cy, r = 135, 198, 104
        for rr, aa in ((r, 7), (72, 6), (42, 6)):
            gfx.orb(c, cx, cy, rr, (60, 160, 255), aa, 3)
        for rr in (30, 52, 74, 96, 116):
            _pixel_ring(c, cx, cy, rr, accent2, 50, 4)
        _pixel_line(c, cx - r, cy, cx + r, cy, 1, accent2, 42)
        _pixel_line(c, cx, cy - r, cx, cy + r, 1, accent2, 42)
        # rotating sweep
        a0 = (t * 1.25) % math.tau
        path = skia.Path()
        path.moveTo(cx, cy)
        for k in range(15):
            a = a0 - math.radians(42) * k / 14
            path.lineTo(cx + math.cos(a) * r, cy + math.sin(a) * r)
        path.close()
        paint = skia.Paint(AntiAlias=False)
        paint.setColor(gfx.col(accent2, 18))
        c.drawPath(path, paint)
        _pixel_line(c, cx, cy, cx + math.cos(a0) * r, cy + math.sin(a0) * r,
                    1, highlight, 170)
        # contacts
        for i in range(8):
            a = i * 0.83 + 0.4
            rr = 24 + (i * 19) % 82
            bx = cx + math.cos(a) * rr
            by = cy + math.sin(a) * rr
            blink = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 3.4 + i * 1.6))
            _rect(c, bx - 1, by - 1, 3, 3, accent2 if i % 2 else good,
                  int(200 * blink))
            if i % 3 == 0:
                _pixel_line(c, bx, by, bx + 12, by - 7, 1, accent2, 45)
        # coordinates and status labels
        _draw_pixel_text(c, "LAT 55.7", 8, 64, muted, 100, 1)
        _draw_pixel_text(c, "LON 37.6", 8, 72, muted, 80, 1)
        _draw_pixel_text(c, "SCAN", SW - 44, 64, accent2, 150, 1)
        _rect(c, SW - 18, 65, 4, 4, good, int(120 + 100 * (0.5 + 0.5 * math.sin(t * 4))))
        _rect(c, 0, 330, SW, 4, (6, 18, 32), 235)
        _rect(c, 0, 332, SW, 1, accent2, 165)
        # perspective floor grid
        for i in range(-3, 8):
            _pixel_line(c, cx, 332, i * 42, 480, 1, accent2, 14)

    def _bg_neural(self, c, t, scene_index, tint, accent, accent2, highlight,
                   good, bad, text, muted, bg, card):
        self._bg_gradient(c, (11, 7, 22), (30, 14, 44))
        cx, cy = 135, 190
        gfx.orb(c, cx, cy, 94, (120, 84, 255), 9, 4)
        nodes = []
        for i in range(20):
            a = i * math.tau / 20 + 0.2
            rr = 54 + (i % 5) * 13
            nodes.append((cx + math.cos(a) * rr * 1.05,
                          cy + math.sin(a) * rr * 0.80))
        for i, (x1, y1) in enumerate(nodes):
            for j in (i + 3, i + 7):
                x2, y2 = nodes[j % len(nodes)]
                if abs(x1 - x2) + abs(y1 - y2) < 100:
                    _pixel_line(c, x1, y1, x2, y2, 1, (130, 104, 255), 26)
        for i, (x1, y1) in enumerate(nodes):
            pulse = 0.5 + 0.5 * math.sin(t * 3.1 + i * 0.9)
            gfx.orb(c, x1, y1, 4 + int(2 * pulse), accent if i % 3 else accent2,
                    55, 2)
            _rect(c, x1 - 1, y1 - 1, 2, 2, highlight, 190)
            if i % 4 == 0:
                x2, y2 = nodes[(i + 3) % len(nodes)]
                u = (t * 0.45 + i * 0.11) % 1.0
                _rect(c, x1 + (x2 - x1) * u, y1 + (y2 - y1) * u, 2, 2,
                      highlight, 210)
        # brain-like lobes
        gfx.orb(c, cx - 16, cy - 6, 28, accent2, 22, 3)
        gfx.orb(c, cx + 16, cy - 6, 28, accent, 22, 3)
        _pixel_line(c, cx - 22, cy - 4, cx - 2, cy + 8, 1, highlight, 90)
        _pixel_line(c, cx + 22, cy - 4, cx + 2, cy + 8, 1, highlight, 90)
        # drifting particles
        for i in range(26):
            px = (i * 67 + int(t * (4 + i % 4))) % SW
            py = 56 + (i * 41 + int(t * (2 + i % 3))) % 270
            _rect(c, px, py, 1 if i % 3 else 2, 1 if i % 3 else 2,
                  highlight if i % 5 else accent, 50 + (i % 4) * 18)
        # circuit floor
        _rect(c, 0, 330, SW, 4, (10, 7, 20), 235)
        _rect(c, 0, 332, SW, 1, accent2, 160)
        for i in range(9):
            y = 344 + i * 14
            _pixel_line(c, 0, y, SW, y, 1, accent2, 10)
        for i in range(6):
            lx = 18 + i * 47
            _pixel_line(c, lx, 334, lx, 390 + (i % 2) * 28, 1, accent2, 22)
            _rect(c, lx - 1, 334, 3, 3, accent, 110)

    def _bg_chat(self, c, t, scene_index, tint, accent, accent2, highlight,
                 good, bad, text, muted, bg, card):
        self._bg_gradient(c, (7, 15, 28), (14, 32, 50))
        for i in range(4):
            gfx.orb(c, 20 + i * 76, 110 + (i % 2) * 60, 42, tint, 8, 3)
        bubbles = (
            (10, 146, 56, 30, True, tint),
            (204, 128, 56, 30, False, accent2),
            (16, 232, 46, 24, True, accent),
            (210, 238, 48, 26, False, tint),
            (8, 292, 36, 20, True, accent2),
        )
        for idx, (bx, base, bw, bh, right, col) in enumerate(bubbles):
            by = base + math.sin(t * 0.9 + idx * 1.3) * 4
            gfx.rrect(c, bx, by, bw, bh, 5, fill=gfx.blend(card, col, 0.35),
                      alpha=150, stroke=col, sw=1)
            _rect(c, bx + 5, by + 6, bw - 14, 2, highlight, 100)
            _rect(c, bx + 5, by + 11, bw - 22, 2, muted, 90)
            _rect(c, bx + 5, by + 16, bw - 18, 2, muted, 60)
            if right:
                _rect(c, bx + 4, by + bh, 4, 2, col, 120)
                _rect(c, bx + 2, by + bh + 2, 2, 2, col, 90)
            else:
                _rect(c, bx + bw - 8, by + bh, 4, 2, col, 120)
                _rect(c, bx + bw - 4, by + bh + 2, 2, 2, col, 90)
        # paper planes with dotted trails
        for i in range(4):
            px = (i * 79 + int(t * (14 + i * 4))) % (SW + 70) - 35
            py = 102 + i * 44 + math.sin(t * 1.5 + i * 1.2) * 6
            path = skia.Path()
            path.moveTo(px, py)
            path.lineTo(px + 15, py + 3)
            path.lineTo(px + 4, py + 11)
            path.close()
            paint = skia.Paint(AntiAlias=False)
            paint.setColor(gfx.col(highlight if i % 2 else accent2, 190))
            c.drawPath(path, paint)
            _rect(c, px + 4, py + 3, 7, 1, (255, 255, 255), 110)
            for k in range(4):
                _pixel(c, px - 5 - k * 4, py + 4 + k, accent2, 90 - k * 18)
        # communication towers on the horizon
        for i in range(5):
            tx = 18 + i * 58
            th = 26 + (i * 13) % 30
            _rect(c, tx, 330 - th, 3, th, (8, 14, 24), 220)
            _pixel(c, tx + 1, 330 - th - 2, (255, 90, 120),
                   int(120 + 100 * (0.5 + 0.5 * math.sin(t * 3 + i))))
            for k in range(3):
                _pixel_ring(c, tx + 1, 330 - th, 5 + k * 5, accent2, 45, 4,
                            math.pi, math.tau)
        _rect(c, 0, 330, SW, 4, (6, 13, 24), 235)
        _rect(c, 0, 332, SW, 1, accent2, 160)

    def _bg_portal(self, c, t, scene_index, tint, accent, accent2, highlight,
                   good, bad, text, muted, bg, card):
        self._bg_gradient(c, (8, 14, 10), (34, 46, 12))
        lime = (198, 255, 61)
        gold = (255, 214, 96)
        gfx.orb(c, 135, 320, 132, lime, 15, 5)
        gfx.orb(c, 135, 320, 84, gold, 20, 4)
        # radial light rays
        for i in range(14):
            a = math.pi + i * math.pi / 13
            _pixel_line(c, 135 + math.cos(a) * 44, 320 + math.sin(a) * 44,
                        135 + math.cos(a) * 250, 320 + math.sin(a) * 250,
                        1, lime, 14)
        # concentric portal arches
        for i, rr in enumerate((44, 64, 86, 108, 132)):
            _pixel_ring(c, 135, 320, rr, lime if i % 2 else gold,
                        100 - i * 10, 5)
        # ascending sparks
        for i in range(34):
            px = (i * 47 + int(t * 6)) % SW
            py = 330 - ((i * 37 + int(t * 22)) % 280)
            _rect(c, px, py, 2, 2, gold if i % 3 else lime,
                  70 + (i % 4) * 22)
        # side arrows
        for side in (0, 1):
            ax = 28 if side == 0 else SW - 30
            for k in range(2):
                ay = 210 + k * 42 + int(math.sin(t * 2 + k + side) * 3)
                _rect(c, ax, ay, 2, 18, lime, 110)
                _rect(c, ax - 4, ay, 10, 2, lime, 110)
                _rect(c, ax - 2, ay - 3, 6, 2, lime, 110)
        # runway
        _rect(c, 0, 330, SW, 5, (20, 30, 10), 235)
        _rect(c, 0, 332, SW, 1, lime, 210)
        for i in range(8):
            _rect(c, 111 - i * 11, 338 + i * 16, 48 + i * 22, 2,
                  lime, 18 + i * 4)
        _rect(c, 96, 334, 78, 2, (255, 244, 180), 90)

    def _draw_scene_background(self, c, t, scene_index, theme, tint, accent,
                               accent2, highlight, good, bad, text, muted,
                               bg, card):
        key = theme["key"]
        if key == "skyline":
            self._bg_skyline(c, t, scene_index, tint, accent, accent2, highlight,
                             good, bad, text, muted, bg, card)
        elif key == "library":
            self._bg_library(c, t, scene_index, tint, accent, accent2, highlight,
                             good, bad, text, muted, bg, card)
        elif key == "gallery":
            self._bg_gallery(c, t, scene_index, tint, accent, accent2, highlight,
                             good, bad, text, muted, bg, card)
        elif key == "sound":
            self._bg_sound(c, t, scene_index, tint, accent, accent2, highlight,
                           good, bad, text, muted, bg, card)
        elif key == "radar":
            self._bg_radar(c, t, scene_index, tint, accent, accent2, highlight,
                           good, bad, text, muted, bg, card)
        elif key == "neural":
            self._bg_neural(c, t, scene_index, tint, accent, accent2, highlight,
                            good, bad, text, muted, bg, card)
        elif key == "chat":
            self._bg_chat(c, t, scene_index, tint, accent, accent2, highlight,
                          good, bad, text, muted, bg, card)
        else:
            self._bg_portal(c, t, scene_index, tint, accent, accent2, highlight,
                            good, bad, text, muted, bg, card)

    def _draw_story_prop(self, c, scene, t, scene_index, accent, accent2,
                         highlight, good, text, muted, card, bg):
        """Show the thing the scene is talking about: app, site, phone, book, etc."""
        prop = detect_story_prop(scene.get("text", ""), scene.get("title", ""))
        if not prop:
            return
        enter = gfx.ease_out(gfx.clamp((t - 0.35) / 0.50))
        if enter <= 0.01:
            return
        color = tuple(prop.get("color") or accent)
        w, h = 64, 88
        x = 194
        y = 132 + math.sin(t * 1.9 + scene_index * 0.7) * 2.0
        cx, cy = x + w / 2, y + h / 2
        gfx.orb(c, cx, cy, 46, color, 10, 3)
        c.save()
        c.translate(cx, cy)
        c.scale(0.72 + 0.28 * enter, 0.72 + 0.28 * enter)
        c.translate(-cx, -cy)
        _rect(c, x + 2, y + 3, w, h, (0, 0, 0), 100)
        _rect(c, x, y, w, h, (5, 8, 11), 240)
        _rect(c, x + 1, y + 1, w - 2, h - 2,
              gfx.blend(card, color, 0.13), 245)
        _rect(c, x, y, w, 1, color, 220)
        _rect(c, x, y, 1, h, color, 115)
        _rect(c, x + 1, y + 2, w - 2, 11, gfx.blend(card, color, 0.26))
        _draw_pixel_text(c, str(prop["label"])[:12], x + 5, y + 5, color, 255, 1)
        for i in range(3):
            _pixel(c, x + w - 11 + i * 3, y + 5, color if i == 0 else muted, 190)
        cx0, cy0 = x + 5, y + 16
        cw, ch = w - 10, h - 22
        kind = str(prop["kind"])
        if kind == "app":
            # chat window: user bubble, answer bubble, typing cursor
            for i in range(3):
                grow = gfx.clamp((enter - 0.18 - i * 0.16) / 0.30)
                if grow <= 0:
                    continue
                bw = 34 if i % 2 == 0 else 28
                bx = cx0 + (cw - bw - 1 if i % 2 else 1)
                by = cy0 + 4 + i * 16
                _rect(c, bx, by, bw, 9 + int(2 * grow),
                      gfx.blend(card, color, 0.35 if i % 2 else 0.16), 240)
                _rect(c, bx + 2, by + 2, bw - 5, 1, highlight, 150)
                _rect(c, bx + 2, by + 5, max(5, bw - 10), 1, muted, 130)
            for i in range(3):
                pulse = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(t * 7 + i * 1.4))
                _pixel(c, cx0 + 2 + i * 3, y + h - 9, color, int(220 * pulse))
            _rect(c, x + 5, y + h - 5, cw - 2, 1, muted, 80)
        elif kind == "site":
            _rect(c, cx0, cy0, cw, 8, gfx.blend(card, color, 0.18))
            _rect(c, cx0 + 2, cy0 + 2, 3, 3, good, 190)
            _draw_pixel_text(c, "TA.SITE", cx0 + 8, cy0 + 2, muted, 160, 1)
            load = gfx.clamp(t / 1.4)
            _rect(c, cx0, cy0 + 10, int(cw * load), 1, color, 220)
            for i in range(3):
                _rect(c, cx0, cy0 + 16 + i * 9, cw - (i % 2) * 12, 2,
                      highlight if i == 0 else muted, 150 - i * 20)
            _rect(c, cx0 + 4, cy0 + 44, 14, 9, gfx.blend(card, color, 0.32))
            _rect(c, cx0 + cw - 8, cy0 + 48 + math.sin(t * 4) * 3, 3, 3,
                  highlight, 210)
        elif kind == "phone":
            _rect(c, cx0 + 8, cy0, cw - 16, ch - 3, (8, 11, 14), 245)
            _rect(c, cx0 + 10, cy0 + 2, cw - 20, ch - 7,
                  gfx.blend(card, color, 0.14), 245)
            _rect(c, cx0 + cw // 2 - 4, cy0 + 2, 8, 2, muted, 150)
            _rect(c, cx0 + 13, cy0 + 8, cw - 26, 14,
                  gfx.blend(card, color, 0.35), 230)
            _rect(c, cx0 + 16, cy0 + 11, cw - 32, 1, highlight, 170)
            _rect(c, cx0 + 16, cy0 + 15, cw - 38, 1, muted, 140)
            _rect(c, cx0 + cw // 2 - 5, cy0 + ch - 10, 10, 3, color, 220)
        elif kind == "book":
            _rect(c, cx0 + 2, cy0 + 1, cw - 4, ch - 4, gfx.blend(card, color, 0.2), 245)
            _rect(c, cx0 + 6, cy0 + 4, 1, ch - 10, color, 220)
            for i in range(4):
                _rect(c, cx0 + 10, cy0 + 8 + i * 5, cw - 18 - (i % 2) * 8, 1,
                      highlight if i == 0 else muted, 150)
            flip = gfx.clamp((t - 0.9) / 0.8)
            _rect(c, cx0 + cw - 8, cy0 + 4, 2, int((ch - 10) * flip), color, 80)
        elif kind == "mug":
            _rect(c, cx0 + 6, cy0 + 8, cw - 20, ch - 18, (14, 18, 20), 245)
            _rect(c, cx0 + 8, cy0 + 10, cw - 24, ch - 22, gfx.blend(color, (0, 0, 0), 0.25), 245)
            _rect(c, cx0 + cw - 14, cy0 + 14, 8, 14, (14, 18, 20), 245)
            _rect(c, cx0 + cw - 13, cy0 + 16, 6, 10, color, 180)
            for i in range(3):
                sy = cy0 + 4 - int((t * 8 + i * 5) % 15)
                _pixel(c, cx0 + 12 + i * 4 + math.sin(t * 2 + i) * 1.5, sy,
                       highlight, 90)
        elif kind == "coin":
            for i in range(3):
                yy = cy0 + 10 + i * 13
                _rect(c, cx0 + 8, yy, cw - 16, 9, (14, 18, 20), 240)
                _rect(c, cx0 + 10, yy + 1, cw - 20, 7, (255, 198, 86), 240)
                _draw_pixel_text(c, "S", cx0 + cw // 2 - 2, yy + 2, (55, 42, 18), 220, 1)
                _rect(c, cx0 + 10, yy + 1, cw - 20, 1, (255, 238, 170), 180)
        elif kind == "house":
            path = skia.Path()
            path.moveTo(cx0 + 2, cy0 + 26)
            path.lineTo(cx0 + cw // 2, cy0 + 6)
            path.lineTo(cx0 + cw - 2, cy0 + 26)
            path.close()
            paint = skia.Paint(AntiAlias=False)
            paint.setColor(gfx.col(color, 230))
            c.drawPath(path, paint)
            _rect(c, cx0 + 8, cy0 + 26, cw - 16, ch - 34, gfx.blend(card, color, 0.25), 245)
            _rect(c, cx0 + 13, cy0 + 33, 9, 18, color, 220)
            _rect(c, cx0 + 26, cy0 + 33, 9, 8, highlight, 180)
        elif kind == "car":
            _rect(c, cx0 + 3, cy0 + 26, cw - 6, 14, color, 230)
            _rect(c, cx0 + 12, cy0 + 16, cw - 24, 12, color, 230)
            _rect(c, cx0 + 15, cy0 + 18, cw - 30, 7, highlight, 120)
            for wx in (cx0 + 10, cx0 + cw - 14):
                _rect(c, wx, cy0 + 38, 8, 8, (10, 12, 14), 245)
                _rect(c, wx + 2, cy0 + 40, 4, 4, muted, 180)
        elif kind == "clock":
            _rect(c, cx0 + 8, cy0 + 4, cw - 16, ch - 8, (10, 14, 17), 240)
            _rect(c, cx0 + 10, cy0 + 6, cw - 20, ch - 12, gfx.blend(card, color, 0.25), 245)
            cx2, cy2 = cx0 + cw // 2, cy0 + ch // 2
            for i in range(12):
                a = math.radians(i * 30)
                _pixel(c, cx2 + math.cos(a) * 12, cy2 + math.sin(a) * 12, color, 150)
            ah = math.radians(t * 12)
            _pixel_line(c, cx2, cy2, cx2 + math.cos(ah) * 8, cy2 + math.sin(ah) * 8, 1, highlight)
        elif kind == "key":
            _rect(c, cx0 + 2, cy0 + 12, 18, 18, color, 230)
            _rect(c, cx0 + 7, cy0 + 17, 8, 8, bg, 255)
            _rect(c, cx0 + 20, cy0 + 20, cw - 26, 5, color, 230)
            _rect(c, cx0 + cw - 14, cy0 + 20, 4, 9, color, 230)
            _rect(c, cx0 + cw - 8, cy0 + 20, 3, 7, color, 230)
        elif kind == "rocket":
            path = skia.Path()
            path.moveTo(cx0 + cw // 2, cy0 + 2)
            path.lineTo(cx0 + cw // 2 + 9, cy0 + 28)
            path.lineTo(cx0 + cw // 2 - 9, cy0 + 28)
            path.close()
            paint = skia.Paint(AntiAlias=False)
            paint.setColor(gfx.col(color, 235))
            c.drawPath(path, paint)
            _rect(c, cx0 + cw // 2 - 3, cy0 + 28, 6, 9, (255, 150, 60), 230)
            _rect(c, cx0 + cw // 2 - 1, cy0 + 36, 2, 5, (255, 220, 100), 220)
        elif kind == "bulb":
            gfx.orb(c, cx0 + cw // 2, cy0 + 22, 18, color, 70, 3)
            _rect(c, cx0 + cw // 2 - 7, cy0 + 12, 14, 17, color, 230)
            _rect(c, cx0 + cw // 2 - 4, cy0 + 29, 8, 4, muted, 220)
            for i in range(5):
                a = math.radians(-140 + i * 35)
                _pixel(c, cx0 + cw // 2 + math.cos(a) * 24,
                       cy0 + 22 + math.sin(a) * 24, highlight, 140)
        elif kind == "target":
            for rr, cc in ((20, color), (14, highlight), (8, color), (3, (255, 255, 255))):
                gfx.orb(c, cx0 + cw // 2, cy0 + 24, rr, cc, 190, 2)
            _pixel_line(c, cx0 + cw // 2 - 26, cy0 + 24, cx0 + cw // 2 + 26, cy0 + 24, 1, color, 70)
            _pixel_line(c, cx0 + cw // 2, cy0 - 2, cx0 + cw // 2, cy0 + 50, 1, color, 70)
        elif kind == "checklist":
            _rect(c, cx0 + 4, cy0 + 3, cw - 8, ch - 8, gfx.blend(card, color, 0.22), 245)
            _rect(c, cx0 + cw // 2 - 5, cy0 + 1, 10, 4, color, 230)
            for i in range(3):
                _rect(c, cx0 + 8, cy0 + 12 + i * 10, 5, 5, color if i == 0 else muted, 220)
                _rect(c, cx0 + 16, cy0 + 13 + i * 10, cw - 24, 2, highlight if i == 0 else muted, 150)
                if i == 0:
                    _pixel(c, cx0 + 9, cy0 + 13, bg, 230)
                    _pixel(c, cx0 + 10, cy0 + 14, bg, 230)
                    _pixel(c, cx0 + 11, cy0 + 12, bg, 230)
        elif kind == "journal":
            _rect(c, cx0 + 4, cy0 + 2, cw - 8, ch - 6, gfx.blend(card, color, 0.2), 245)
            _rect(c, cx0 + 4, cy0 + 2, 4, ch - 6, color, 220)
            for i in range(4):
                _rect(c, cx0 + 12, cy0 + 8 + i * 8, cw - 20 - (i % 2) * 10, 1, highlight if i == 0 else muted, 140)
            _rect(c, cx0 + cw - 14, cy0 + 36, 7, 2, color, 220)
        else:
            gfx.orb(c, cx0 + cw // 2, cy0 + 22, 18, color, 50, 3)
            _draw_pixel_text(c, "AI", cx0 + cw // 2 - 4, cy0 + 20, color, 255, 2)
        for i in range(6):
            a = i * math.tau / 6 + t * 0.8
            rr = 34 + 4 * math.sin(t * 3 + i)
            _pixel(c, cx + math.cos(a) * rr, cy + math.sin(a) * rr,
                   color if i % 2 else highlight, int(120 * enter))
        c.restore()

    def _draw_world(self, c, scene, t, scene_index):
        bg, card, accent, accent2, highlight, good, bad, text, muted = self._palette()
        parallax = bool(self.settings.get("pixel_parallax", True))
        if parallax:
            bg_shift = math.sin(t * 0.25 + scene_index * 0.8) * 2.8
            bg_lift = math.sin(t * 0.19 + scene_index) * 1.6
            c.save()
            c.translate(SW / 2, SH / 2)
            c.scale(1.035, 1.035)
            c.translate(-SW / 2, -SH / 2)
            c.translate(bg_shift, bg_lift)
        set_id = str(scene.get("pixel_set") or self.profile.get("set") or "studio")
        use_diorama = (
            set_id == "server"
            and self.settings.get("pixel_scene_backdrops", True) is not False
        )
        raw_visual = scene.get("pixel_visual")
        visual = raw_visual
        if not visual or visual == "auto":
            visual = self.settings.get("pixel_background") or _default_visual(
                scene.get("kind", "statement"), self.profile)
        if visual not in VISUALS:
            visual = _default_visual(scene.get("kind", "statement"), self.profile)
        # Smart Money explainers replace the generic panel with a teaching chart.
        smc = (smc_variant_for_text(scene.get("text", ""))
               if self.topic == "trading" and not use_diorama
               and self.settings.get("pixel_smc", True) is not False else None)
        self._smc_scene = bool(smc)
        if smc and (not raw_visual or raw_visual in ("auto", "chart", "phone", "board", "room")):
            visual = "none"
        if use_diorama and (not raw_visual or raw_visual == "auto"):
            # The diorama is the set now; floating chart panels would cover it.
            visual = "none"

        _rect(c, 0, 0, SW, SH, bg)
        kind = str(scene.get("kind") or "")
        tint = tuple(self.profile.get("tint", (64, 140, 255)))
        if kind == "problem":
            tint = gfx.blend(tint, (255, 82, 120), 0.55)
        elif kind == "cta":
            tint = gfx.blend(tint, (255, 188, 78), 0.35)
        scene_start = float(scene.get("start", 0) or 0)
        env = self._env_at(scene_start + t)
        if use_diorama:
            theme = SCENE_THEMES[scene_index % len(SCENE_THEMES)]
            if kind == "hook":
                theme = SCENE_THEMES[0]
            elif kind == "cta":
                theme = SCENE_THEMES[-1]
            tint = tuple(theme.get("tint", tint))
            if kind == "problem":
                tint = gfx.blend(tint, (255, 82, 120), 0.35)
            elif kind == "cta":
                tint = gfx.blend(tint, (255, 188, 78), 0.22)
            self._active_tint = tint
            self._diorama_active = True
            self._draw_scene_background(
                c, t, scene_index, theme, tint, accent, accent2, highlight,
                good, bad, text, muted, bg, card)
        elif set_id == "studio":
            self._active_tint = tint
            self._diorama_active = False
            self._draw_sky(c, t, scene_index, tint, accent, accent2, highlight, text, bg)
            self._draw_beams(c, t, accent2, highlight)
            self._draw_city(c, t, scene_index, tint, accent, accent2, highlight, bg)
            # dotted tech grid, slowly scrolling
            gx_off = int(t * 2) % 12
            for gx in range(6 - gx_off, SW, 12):
                for gy in range(64, 252, 12):
                    _pixel(c, gx, gy, tint if (gx + gy) % 3 else highlight, 18)
            _rect(c, 0, 200, SW, 2, gfx.blend(bg, tint, 0.55), 90)
            _rect(c, 0, 340, SW, 140, gfx.blend(gfx.blend(bg, tint, 0.08), (0, 0, 0), 0.25))
            _rect(c, 0, 338, SW, 3, accent)
            self._draw_floor(c, t, scene_index, tint, accent, accent2, highlight)
            self._draw_backdrop(c, t, scene_index)
        else:
            mood = SCENE_MOOD_TINTS[scene_index % len(SCENE_MOOD_TINTS)]
            tint = gfx.blend(tint, mood, 0.26)
            self._active_tint = tint
            self._diorama_active = False
            self._draw_set(c, t, scene_index, set_id, tint, accent, accent2,
                           highlight, good, bad, bg, card, muted)
            if self.settings.get("pixel_mood", True) is not False:
                self._draw_topic_mood(c, t, scene_index, kind, tint, accent, accent2,
                                      highlight, good, bad, text, muted, bg, card)
        self._title_accent = (tint if (use_diorama or set_id != "studio")
                              else tuple(gfx.ACCENT))
        for sy in range(0, SH, 4):
            _rect(c, 0, sy, SW, 1, (0, 0, 0), 8)

        if visual == "room" and not use_diorama and set_id == "studio":
            # window
            _rect(c, 150, 70, 86, 92, gfx.blend(bg, accent2, 0.2))
            _rect(c, 154, 74, 78, 84, gfx.blend(bg, (0, 0, 0), 0.35))
            _rect(c, 192, 74, 2, 84, gfx.blend(bg, accent, 0.4))
            _rect(c, 154, 112, 78, 2, gfx.blend(bg, accent, 0.4))
            for i in range(6):
                twinkle = 115 + int(90 * (0.5 + 0.5 * math.sin(t * 2.2 + i * 0.9)))
                _pixel(c, 162 + (i * 17) % 62, 82 + (i * 13) % 54, highlight, twinkle)
            # poster
            if scene.get("kind") not in ("hook", "cta"):
                _rect(c, 36, 62, 62, 44, gfx.blend(card, accent, 0.16))
                _rect(c, 40, 66, 54, 5, accent)
                _rect(c, 40, 76, 38, 3, muted)
                _rect(c, 40, 83, 48, 3, muted)
                _rect(c, 40, 90, 30, 3, accent2)
            # desk + laptop
            _rect(c, 8, 320, 254, 16, gfx.blend(card, (0, 0, 0), 0.18))
            _rect(c, 8, 336, 254, 6, gfx.blend(card, (0, 0, 0), 0.35))
            _rect(c, 24, 286, 58, 38, gfx.blend(card, (0, 0, 0), 0.05))
            _rect(c, 28, 290, 50, 28, gfx.blend(bg, accent, 0.28))
            _rect(c, 32, 294, 28, 2, highlight)
            _rect(c, 32, 300, 38, 2, accent)
            _rect(c, 32, 306, 22, 2, muted)
            _rect(c, 42, 328, 22, 4, gfx.blend(card, (0, 0, 0), 0.3))
            # plant
            _rect(c, 220, 304, 12, 18, gfx.blend(good, (0, 0, 0), 0.35))
            _rect(c, 222, 294, 8, 10, good)
            _rect(c, 218, 290, 4, 7, gfx.blend(good, (255, 255, 255), 0.15))
            # coffee mug with animated steam and a notebook
            _rect(c, 94, 308, 11, 11, gfx.blend(card, (0, 0, 0), 0.2))
            _rect(c, 95, 309, 9, 3, gfx.blend(text, (0, 0, 0), 0.35), 210)
            _rect(c, 105, 311, 3, 5, gfx.blend(card, (0, 0, 0), 0.25))
            for i in range(3):
                sy = 304 - int((t * 9 + i * 5) % 14)
                _rect(c, 97 + i * 3 + math.sin(t * 2 + i) * 1.5, sy, 1, 3,
                      gfx.blend(text, (0, 0, 0), 0.25), 55)
            _rect(c, 112, 314, 26, 2, gfx.blend(card, accent, 0.22))
            _rect(c, 112, 316, 26, 12, gfx.blend(bg, accent, 0.10), 230)
            _rect(c, 115, 319, 18, 1, muted, 130)
            _rect(c, 115, 322, 14, 1, muted, 100)
            _rect(c, 132, 313, 2, 12, highlight, 90)
        elif visual == "chart":
            self._draw_chart_panel_v2(c, t, str(self.profile.get("chart", "candles")),
                                   accent, accent2, highlight, good, bad, bg, card, muted)
        elif visual == "board":
            _rect(c, 42, 66, 178, 164, (34, 40, 42))
            _rect(c, 45, 69, 172, 158, (150, 160, 152))
            _rect(c, 45, 69, 172, 3, accent)
            _rect(c, 56, 84, 80, 5, accent)
            # sticky notes and marker annotations
            _rect(c, 172, 78, 32, 28, (255, 208, 86), 230)
            _rect(c, 178, 84, 20, 2, (60, 50, 30), 180)
            _rect(c, 178, 90, 15, 2, (60, 50, 30), 160)
            _rect(c, 154, 120, 40, 26, (255, 136, 116), 215)
            _rect(c, 160, 127, 26, 2, (80, 40, 36), 170)
            _rect(c, 92, 150, 18, 2, (220, 70, 70), 200)
            _rect(c, 90, 146, 2, 8, (220, 70, 70), 200)
            for i in range(4):
                _rect(c, 56, 102 + i * 22, 6, 6, good if i != 3 else bad)
                _rect(c, 68, 103 + i * 22, 112 - (i * 8), 3, (40, 52, 48))
                _rect(c, 68, 109 + i * 22, 70, 2, (100, 112, 105))
            _rect(c, 46, 70, 1, 156, (120, 130, 122), 140)
        elif visual == "phone":
            _rect(c, 150, 56, 92, 196, gfx.blend(card, (0, 0, 0), 0.04), 255)
            _rect(c, 156, 64, 80, 180, gfx.blend(bg, accent, 0.2))
            _rect(c, 160, 68, 72, 22, gfx.blend(card, accent2, 0.12))
            _rect(c, 166, 74, 38, 3, text, 190)
            _rect(c, 160, 96, 52, 20, gfx.blend(card, accent, 0.2))
            _rect(c, 166, 102, 38, 3, muted)
            _rect(c, 196, 122, 44, 18, gfx.blend(card, accent2, 0.25))
            _rect(c, 202, 128, 30, 3, text, 190)
            _rect(c, 160, 148, 46, 18, gfx.blend(card, accent, 0.2))
            _rect(c, 166, 154, 32, 3, muted)
            _rect(c, 204, 174, 32, 16, accent, 190 + int(65 * (0.5 + 0.5 * math.sin(t * 3))))
            _rect(c, 210, 180, 20, 3, (10, 12, 10))
        elif visual == "terminal":
            _rect(c, 48, 66, 174, 168, gfx.blend(card, (0, 0, 0), 0.18))
            _rect(c, 52, 70, 166, 160, gfx.blend(bg, good, 0.06))
            _rect(c, 52, 70, 166, 12, gfx.blend(card, good, 0.18))
            _rect(c, 58, 74, 4, 4, bad)
            _rect(c, 66, 74, 4, 4, (255, 190, 92))
            _rect(c, 74, 74, 4, 4, good)
            for i in range(8):
                _rect(c, 60, 92 + i * 16, 54 + (i * 17) % 70, 3, good if i % 3 else accent)
                _rect(c, 60, 97 + i * 16, 26 + (i * 11) % 40, 2, muted, 150)
            _rect(c, 60, 220, 74, 3, highlight)
            if int(t * 2) % 2 == 0:
                _rect(c, 60, 226, 10, 2, highlight)
        else:
            _rect(c, 0, 340, SW, 140, gfx.blend(bg, accent, 0.08))

        if set_id == "studio" or (set_id == "server" and not use_diorama):
            self._draw_topic_props(c, t, kind)
        # extra reusable props: object count controls density
        try:
            object_count = max(1, min(6, int(self.settings.get("pixel_objects", 3) or 3)))
        except (TypeError, ValueError):
            object_count = 3
        if visual != "none":
            for i in range(object_count):
                ox = 12 + (i * 47) % 240
                oy = 54 + (i * 31) % 120
                _rect(c, ox, oy, 3, 3, accent2 if i % 2 else highlight, 150)
                _rect(c, ox + 1, oy + 1, 1, 1, text, 190)

        # Push the scene graphics behind the character. The character is the
        # storyteller; charts and windows are supporting context.
        _rect(c, 0, 44, SW, 196, (0, 0, 0), 26)
        self._draw_atmosphere(c, t, scene_index, tint, accent, accent2, highlight, kind, visual)
        if not smc and self.settings.get("pixel_story_props", True) is not False:
            self._draw_story_prop(c, scene, t, scene_index,
                                  tint if use_diorama else accent, accent2, highlight,
                                  good, text, muted, card, bg)
        # foreground silhouettes frame the stage and add depth
        for i in range(10):
            _rect(c, i * 3, 350 + i * 4, 26 - i * 2, 4, (2, 4, 6), 120)
            _rect(c, SW - 26 + i * 2, 350 + i * 4, 26 - i * 2, 4, (2, 4, 6), 120)

        mascot_anim = scene.get("pixel_animation") or "auto"
        if mascot_anim == "auto":
            mascot_anim = auto_animation(scene.get("text", ""), scene.get("kind", ""))
        if mascot_anim not in ANIMATIONS:
            mascot_anim = "talk" if scene.get("text") else "idle"
        self._draw_mascot(c, t, mascot_anim, tint)

        # character
        if parallax:
            c.restore()
        character_on = scene.get("character")
        if character_on is False or self.settings.get("pixel_character") is False:
            return
        anim = scene.get("pixel_animation") or "auto"
        if anim == "auto":
            anim = auto_animation(scene.get("text", ""), scene.get("kind", ""))
        if anim not in ANIMATIONS:
            anim = "talk" if scene.get("text") else "idle"
        scene_end = float(scene.get("end", scene_start + 1) or scene_start + 1)
        speech_start = max(0.0, float(scene.get("place", scene_start) or scene_start) - scene_start)
        speech_dur = float(scene.get("dur", 0) or 0)
        speech_end = speech_start + speech_dur if speech_dur > 0 else scene_end - scene_start
        talking = bool(scene.get("text")) and speech_start - 0.06 <= t <= speech_end + 0.12
        if talking and (scene_end - scene_start) > 4.2 and anim in ("talk", "explain", "idle"):
            beat = int(max(0.0, t - speech_start) // 2.6)
            if beat % 2 == 1:
                anim = "point" if visual in ("chart", "board", "terminal", "phone") else (
                    "happy" if scene.get("kind") == "cta" else "explain")
        intensity = str(self.settings.get("pixel_animation_intensity") or "medium")
        speed = {"low": 5.0, "medium": 8.5, "high": 12.5}.get(intensity, 8.5)
        frame = self._frame(anim, t * (speed / 7.0))
        position = scene.get("character_position") or self.settings.get("pixel_position") or "auto"
        if position == "auto":
            position = "center"
        size = scene.get("character_size") or self.settings.get("pixel_size") or "medium"
        if smc and not scene.get("character_size"):
            # Leave the upper strip free for the SMC chart.
            size = "small"
        size_scale = {"small": 2.0, "medium": 2.8, "large": 3.3}.get(size, 2.8)
        height_scale = {"short": 0.90, "normal": 1.0, "tall": 1.12}.get(
            self.character.get("height", "normal"), 1.0)
        scale = size_scale * height_scale
        char_w = FRAME_W * scale
        if position == "left":
            x = 12
        elif position == "right":
            x = SW - char_w - 12
        else:
            x = (SW - char_w) / 2
        if anim == "walk" and position == "center":
            walk_start = float(scene.get("start", 0) or 0)
            walk_end = float(scene.get("end", walk_start + 1) or walk_start + 1)
            u = gfx.ease_in_out(gfx.clamp(t / max(0.1, walk_end - walk_start)))
            x = 18 + (SW - char_w - 36) * u
        elif anim == "walk":
            x += math.sin(t * speed * 0.3) * 8
        elif anim in ("talk", "idle", "explain", "think") or talking:
            x += math.sin(t * speed * 0.34) * (2.0 if talking else 1.2)
        bob_speed = 0.82 if talking else 0.55
        bob = math.sin(t * speed * bob_speed) * (3.8 if talking else (3.2 if intensity == "high" else 2.0))
        bob += env * (2.6 if talking else 0.4)
        # Keep the feet on the same baseline regardless of height/size.
        ground_y = 328 - FRAME_H * scale + bob
        hop = 0.0
        if anim in ("victory", "happy"):
            hop = max(0.0, math.sin(t * math.pi)) * 6.0
        y = ground_y - hop
        # soft stage light + floor highlight where the character stands
        if t < 0.6:
            dust_k = 1.0 - t / 0.6
            for i in range(3):
                _rect(c, x + char_w / 2 + (i - 1) * 10 * scale,
                      ground_y - 1, 4 * scale, 2 * scale,
                      (190, 190, 180), int(55 * dust_k))
        gfx.orb(c, x + char_w / 2, ground_y + FRAME_H * scale * 0.52,
                max(20, char_w * 0.78), tint, 10, 2)
        _rect(c, x - 5, ground_y + FRAME_H * scale - 2, char_w + 10, 3,
              gfx.blend(bg, accent, 0.45), 150)
        _rect(c, x + 4, ground_y + FRAME_H * scale - 2, max(6.0, char_w - 8), 3, (0, 0, 0), 110)
        # ---------- character acting: entrance, lean, procedural limbs
        feet_x = x + char_w / 2
        feet_y = y + FRAME_H * scale
        c.save()
        if t < 0.55:
            k = gfx.ease_out(gfx.clamp(t / 0.55))
            side = -1 if scene_index % 2 == 0 else 1
            c.translate(side * (1.0 - k) * 70, (1.0 - k) * 24)
        lean = math.sin(t * 0.85) * 0.7
        if anim in ("point", "show"):
            lean += -1.8
        elif anim == "error":
            lean += math.sin(t * 28.0) * 2.4
        elif anim in ("victory", "happy"):
            lean += math.sin(t * 5.5) * 1.2
        elif anim in ("thumbs_up", "present"):
            lean += -1.0 + math.sin(t * 3.2) * 0.5
        elif anim == "shrug":
            lean += 0.8 + math.sin(t * 2.7) * 0.6
        elif anim == "facepalm":
            lean += 1.4
        elif anim == "count":
            lean += math.sin(t * 4.0) * 0.5
        elif anim == "sad":
            lean += 1.6
        c.translate(feet_x, feet_y)
        c.rotate(lean)
        c.translate(-feet_x, -feet_y)
        if self.custom_image is not None:
            _draw_image_sprite(c, self.custom_image, x, y, char_w, FRAME_H * scale, self.nearest)
        else:
            # mirrored floor reflection (body only, subtle)
            c.save()
            c.clipRect(skia.Rect.MakeXYWH(x - 4, y + FRAME_H * scale - 2, char_w + 8, 62))
            c.translate(0, y + FRAME_H * scale * 2 - 2)
            c.scale(1, -1)
            _draw_sprite(c, self.sheet, x, y, 0, self.nearest, scale, 34)
            c.restore()
            body_dx = 0.0
            if anim in ("idle", "talk", "explain", "think") or talking:
                body_dx = math.sin(t * 0.9 + scene_index) * 0.8 * scale
            elif anim == "walk":
                body_dx = math.sin(t * 3.6) * 0.6 * scale
            elif anim in ("victory", "happy"):
                body_dx = math.sin(t * 5.0) * 0.5 * scale
            elif anim in ("thumbs_up", "present", "count"):
                body_dx = math.sin(t * 3.2) * 0.45 * scale
            elif anim == "shrug":
                body_dx = math.sin(t * 2.1) * 0.35 * scale
            elif anim == "facepalm":
                body_dx = math.sin(t * 1.4) * 0.2 * scale
            elif anim in ("error", "scared"):
                body_dx = math.sin(t * 18.0) * 0.5 * scale
            _draw_limbs(c, x, y, scale, self.character, anim, t, env, part="legs")
            rim = None
            try:
                rim = skia.Paint()
                rim.setColorFilter(skia.ColorFilters.Blend(
                    gfx.col(tint, 255), skia.BlendMode.kSrcIn))
                rim.setAlphaf(0.30)
                src_body = skia.Rect.MakeXYWH(0, 21, FRAME_W, FRAME_H - 21)
                dst_body = skia.Rect.MakeXYWH(
                    x + body_dx + 1.2 * scale, y + 19.8 * scale,
                    FRAME_W * scale, (FRAME_H - 21) * scale)
                c.drawImageRect(self.sheet, src_body, dst_body, self.nearest, rim)
                rim2 = skia.Paint()
                rim2.setColorFilter(skia.ColorFilters.Blend(
                    gfx.col(accent2, 255), skia.BlendMode.kSrcIn))
                rim2.setAlphaf(0.18)
                dst_body2 = skia.Rect.MakeXYWH(
                    x + body_dx - 1.4 * scale, y + 21.4 * scale,
                    FRAME_W * scale, (FRAME_H - 21) * scale)
                c.drawImageRect(self.sheet, src_body, dst_body2, self.nearest, rim2)
            except Exception:
                rim = None
            if self.settings.get("pixel_cloth", True):
                for i in range(3):
                    lag = math.sin(t * 2.2 + scene_index - i * 0.35) * (1.1 + i * 0.45)
                    _rect(c, x + body_dx + 10 * scale + lag,
                          y + (37 + i * 2.4) * scale,
                          (4.0 - i * 0.6) * scale, 2.6 * scale,
                          gfx.blend(self.character["shirt"], (0, 0, 0), 0.55 - i * 0.06), 205)
            else:
                _rect(c, x + body_dx + 10 * scale, y + 37 * scale,
                      4 * scale, 7 * scale,
                      gfx.blend(self.character["shirt"], (0, 0, 0), 0.55), 210)
            breath = 1.0 + 0.006 * math.sin(t * 2.1)
            waist_x = x + body_dx + 20 * scale
            waist_y = y + 40 * scale
            c.save()
            c.translate(waist_x, waist_y)
            c.scale(1.0, breath)
            c.translate(-waist_x, -waist_y)
            _draw_sprite_part(c, self.sheet, 0, 21, FRAME_W, FRAME_H - 21,
                              x + body_dx, y + 21 * scale, self.nearest, scale)
            c.restore()
            if self.settings.get("pixel_cloth", True):
                lx = x + body_dx + 19 * scale
                for i in range(3):
                    px = lx + math.sin(t * 2.4 - i * 0.4) * (0.5 + i * 0.35) * scale
                    _rect(c, px, y + (22 + i * 3.2) * scale, 1 * scale, 2 * scale,
                          (28, 34, 42), 215)
                _rect(c, lx + math.sin(t * 2.4 - 0.8) * 0.8 * scale,
                      y + 31.5 * scale, 2 * scale, 2 * scale, tuple(gfx.ACCENT), 225)
            else:
                _rect(c, x + body_dx + 19 * scale, y + 22 * scale,
                      1 * scale, 9 * scale, (28, 34, 42), 220)
                _rect(c, x + body_dx + 19 * scale, y + 30 * scale,
                      2 * scale, 2 * scale, tuple(gfx.ACCENT), 225)
            _draw_limbs(c, x + body_dx, y, scale, self.character, anim, t, env, part="arms")
            # articulated head: tilt, nod, yaw and reaction
            head_dx = 0.0
            head_dy = 0.0
            tilt = math.sin(t * 0.9) * 0.9
            yaw = 0.0
            if anim in ("point", "show"):
                head_dx = 0.4 * scale
                tilt = -1.6
                yaw = 0.55
            elif anim == "think":
                head_dx = -0.3 * scale
                head_dy = 0.4 * scale
                tilt = 2.6
                yaw = 0.30
            elif anim in ("thumbs_up", "present"):
                head_dy = -0.25 * scale
                tilt = -1.2
                yaw = 0.18
            elif anim == "shrug":
                head_dy = -0.15 * scale
                tilt = 1.4
                yaw = 0.10
            elif anim == "facepalm":
                head_dy = 0.35 * scale
                tilt = 2.2
                yaw = -0.10
            elif anim == "count":
                head_dy = 0.1 * scale
                tilt = -0.8
                yaw = 0.22
            elif anim in ("error", "scared"):
                head_dx = math.sin(t * 20) * 0.7 * scale
                head_dy = -0.4 * scale
                tilt = math.sin(t * 18) * 1.5
            elif anim == "walk":
                yaw = 0.40
            elif anim in ("victory", "happy"):
                head_dy = -0.4 * scale
                tilt = -1.5
            elif talking:
                head_dy = -env * 1.0 * scale
                tilt = math.sin(t * 2.2) * 0.6
                yaw = 0.12 * math.sin(t * 0.8)
            head_yaw_dx = yaw * 1.2 * scale
            neck_x = x + body_dx + 20 * scale
            neck_y = y + 21 * scale
            # solid neck column stays with the torso, the head moves above it
            _rect(c, x + body_dx + 18 * scale, y + 17.5 * scale, 4 * scale, 6 * scale,
                  self.character["skin"], 255)
            _rect(c, x + body_dx + 18 * scale, y + 21 * scale, 4 * scale, 2 * scale,
                  gfx.blend(self.character["skin"], (0, 0, 0), 0.16), 180)
            c.save()
            c.translate(neck_x, neck_y)
            c.rotate(tilt)
            c.scale(1.0 - abs(yaw) * 0.10, 1.0)
            c.translate(-neck_x, -neck_y)
            if rim is not None:
                src_head = skia.Rect.MakeXYWH(0, 0, FRAME_W, 21)
                dst_head = skia.Rect.MakeXYWH(
                    x + body_dx + head_dx + head_yaw_dx + 1.2 * scale,
                    y + head_dy - 1.2 * scale,
                    FRAME_W * scale, 21 * scale)
                c.drawImageRect(self.sheet, src_head, dst_head, self.nearest, rim)
            _draw_sprite_part(c, self.sheet, 0, 0, FRAME_W, 21,
                              x + body_dx + head_dx + head_yaw_dx, y + head_dy,
                              self.nearest, scale)
            self._draw_face_overlay(c, x + body_dx + head_dx + head_yaw_dx, y + head_dy,
                                    scale, self.character, t, anim, env, scene_index, yaw)
            c.restore()
            if talking:
                self._draw_voice_bars(c, x, y, char_w, scale, t, env)
        c.restore()
        self._draw_character_fx(c, scene, t, x, y, char_w, scale, anim)
        self._draw_foreground(c, t, scene_index, anim, env, accent, accent2, highlight)

    def _frame(self, anim: str, t: float) -> int:
        frames = {
            "idle": (0, 1), "talk": (2, 3), "explain": (2, 8, 17, 3),
            "point": (8, 17), "wave": (9, 18), "surprise": (13, 25, 11, 19),
            "happy": (11, 19), "sad": (10, 24), "think": (12, 20),
            "scared": (13, 25), "show": (14, 22), "victory": (15, 21),
            "error": (16, 23), "walk": (4, 5, 6, 7),
            "shrug": (0, 1), "present": (14, 22), "thumbs_up": (11, 19),
            "facepalm": (10, 24), "count": (8, 17),
        }.get(anim, (0, 1))
        return frames[int(t * 3) % len(frames)]

    # ---------------------------------------------------------------- text
    def _title_plate_bottom(self, scene: dict) -> int:
        """Bottom edge (output pixels) of the title plate, so overlays can avoid it."""
        kind = scene.get("kind", "statement")
        title = str(scene.get("title") or "").strip()
        accent = str(scene.get("accent") or "").strip()
        size = 56 if kind != "hook" else 64
        font = "monobold" if self.settings.get("pixel_font") == "mono" else "black"
        title_lines = _wrap_text(title.upper(), font, size, 900)[:3] if title else []
        accent_lines = _wrap_text(accent.upper(), "bold", 27, 880)[:2] if accent else []
        plate_h = (248 + len(title_lines) * int(size * 1.06)
                   + (8 + len(accent_lines) * 34 if accent_lines else 0) - 178)
        return 180 + plate_h

    def _draw_title(self, c, scene, t, scene_index=0):
        kind = scene.get("kind", "statement")
        title = str(scene.get("title") or "").strip()
        accent = str(scene.get("accent") or "").strip()
        kicker = str(scene.get("kicker") or scene.get("label") or "").strip()
        if not title and not accent:
            return
        accent_rgb = tuple(getattr(self, "_title_accent", gfx.ACCENT))
        text_rgb = tuple(gfx.TEXT)
        muted = tuple(gfx.MUTED)
        a_kick = min(1.0, max(0.0, t / 0.28))
        a_title = min(1.0, max(0.0, (t - 0.06) / 0.42))
        a_accent = min(1.0, max(0.0, (t - 0.24) / 0.42))
        a_plate = min(1.0, max(0.0, (t - 0.02) / 0.30))
        rise_title = int((1 - a_title) * 34)
        rise_accent = int((1 - a_accent) * 22)
        size = 56 if kind != "hook" else 64
        title_font = "monobold" if self.settings.get("pixel_font") == "mono" else "black"
        title_lines = _wrap_text(title.upper(), title_font, size, 900)[:3] if title else []
        accent_lines = _wrap_text(accent.upper(), "bold", 27, 880)[:2] if accent else []
        widths = [gfx.text_w(line, title_font, size, -1.0) for line in title_lines]
        widths += [gfx.text_w(line, "bold", 27, 0.4) for line in accent_lines]
        if kicker:
            widths.append(gfx.text_w(kicker.upper(), "mono", 15, 2.0))
        plate_w = min(config.W - 72, int(max(widths or [320]) + 46))
        plate_h = 248 + len(title_lines) * int(size * 1.06) + (8 + len(accent_lines) * 34 if accent_lines else 0) - 178
        _rect(c, 36, 180, plate_w, plate_h, (4, 6, 8), int(192 * a_plate))
        _rect(c, 36, 180, 4, plate_h, accent_rgb, int(210 * a_plate))
        _rect(c, 36, 180 + plate_h - 2, plate_w, 2, gfx.blend(accent_rgb, (0, 0, 0), 0.35),
              int(120 * a_plate))
        for sy in range(180, 180 + plate_h, 4):
            _rect(c, 36, sy, plate_w, 1, (255, 255, 255), 4)
        # The scene number and tiny kicker read as service HUD, so they are
        # opt-in. Content titles stay; nothing sits above them.
        if self.settings.get("pixel_title_badge", False):
            gfx.rrect(c, 36, 136, 54, 30, 6, fill=(6, 10, 14),
                      alpha=int(220 * a_plate), stroke=accent_rgb, sw=1.0)
            gfx.draw_text(c, f"{scene_index + 1:02d}", 63, 158, "mono", 16,
                          accent_rgb, int(240 * a_plate), "center", tracking=1.0)
        if kicker and self.settings.get("pixel_title_kicker", False):
            gfx.draw_text(c, kicker.upper(), 52, 196, "mono", 15, accent_rgb,
                          int(230 * a_kick), tracking=2.0)
        y = 248
        for line in title_lines:
            yy = y + rise_title
            wx = 49.0
            words = line.split()
            for wi, word in enumerate(words):
                word_a = min(a_title, gfx.ease_out(
                    gfx.clamp((t - 0.10 - wi * 0.055) / 0.30)))
                alpha = int(255 * word_a)
                if alpha > 0:
                    color = accent_rgb if (wi == 0 and len(words) > 1) else text_rgb
                    gfx.draw_text(c, word, wx + 3, yy + 3, title_font, size,
                                  (0, 0, 0), int(alpha * 0.60), tracking=-1.0)
                    gfx.draw_text(c, word, wx, yy - int((1 - word_a) * 10),
                                  title_font, size, color, alpha, tracking=-1.0,
                                  glow=accent_rgb, glow_a=64, glow_w=18)
                wx += gfx.text_w(word + " ", title_font, size, -1.0)
            y += int(size * 1.06)
        if accent_lines:
            y += 8
            for line in accent_lines:
                gfx.draw_text(c, line, 52, y + rise_accent, "bold", 27, accent_rgb,
                              int(235 * a_accent), tracking=0.4)
                y += 34
        # pixel underline grows in
        k = min(1.0, max(0.0, (t - 0.34) / 0.42))
        if k > 0:
            _rect(c, 52, y + 2, int(90 * k), 4, accent_rgb)
            _rect(c, 52 + int(96 * k), y + 2, int(22 * k), 4, tuple(gfx.ACCENT2))

    def _draw_big_overlay(self, c, scene, t):
        """Cinematic full-frame title used for OROCHI and the final line."""
        raw = str(scene.get("pixel_big_text") or "").strip()
        if not raw:
            return
        delay = float(scene.get("pixel_big_delay", 0.55) or 0.0)
        k = gfx.ease_out(gfx.clamp((t - delay) / 0.70))
        if k <= 0.01:
            return
        lines = [line.strip() for line in raw.split("\n") if line.strip()]
        if not lines:
            return
        accent = tuple(getattr(self, "_title_accent", gfx.ACCENT))
        text_rgb = _rgb(scene.get("pixel_big_color"), tuple(gfx.TEXT))
        glow_rgb = _rgb(scene.get("pixel_big_glow"), accent)
        size = int(scene.get("pixel_big_size", 104) or 104)
        max_w = self.out_w - 150
        while size > 34 and max(
                gfx.text_w(line.upper(), "black", size, -2.0) for line in lines) > max_w:
            size -= 4
        line_h = int(size * 1.10)
        total_h = line_h * len(lines)
        cy = float(scene.get("pixel_big_y", 0.40) or 0.0)
        if cy <= 1.0:
            cy *= self.out_h
        top = cy - total_h / 2
        sub = str(scene.get("pixel_big_sub") or "").strip()
        # a soft dark band keeps the letters readable over busy pixel art
        band = float(scene.get("pixel_big_band", 0.45) or 0.0)
        if band > 0:
            _rect(c, 0, top - 34, self.out_w, total_h + 68 + (46 if sub else 0),
                  (3, 5, 9), int(200 * band * k))
        for i, line in enumerate(lines):
            rise = int((1.0 - k) * 34)
            y = top + i * line_h + int(size * 0.82) + rise
            alpha = int(255 * k)
            gfx.draw_text(c, line.upper(), self.out_w / 2 + 4, y + 5,
                          "black", size, (0, 0, 0), int(alpha * 0.65),
                          "center", tracking=-2.0)
            gfx.draw_text(c, line.upper(), self.out_w / 2, y,
                          "black", size, text_rgb, alpha, "center",
                          tracking=-2.0, glow=glow_rgb, glow_a=int(150 * k),
                          glow_w=38)
            if i == 0 and len(lines) > 1:
                gfx.draw_text(c, line.upper(), self.out_w / 2, y,
                              "black", size, accent, int(alpha * 0.18),
                              "center", tracking=-2.0)
        if sub:
            sk = gfx.ease_out(gfx.clamp((t - delay - 0.28) / 0.55))
            if sk > 0.01:
                gfx.draw_text(c, sub.upper(), self.out_w / 2,
                              top + total_h + 22, "mono", 22, accent,
                              int(235 * sk), "center", tracking=3.2)
        scan = int((t * 220) % max(1, self.out_h))
        _rect(c, 0, scan, self.out_w, 2, accent, int(12 * k))

    def _draw_hud(self, c, scene_index, t):
        # top bar
        _rect(c, 0, 0, config.W, 4, tuple(gfx.ACCENT), 80)
        gfx.draw_text(c, str(self.settings.get("brand", "TRADE AUTOPSY")).upper(),
                      52, 82, "mono", 19, tuple(gfx.TEXT), 220, tracking=2.4)
        gfx.draw_text(c, f"{scene_index + 1:02d}/{len(self.starts):02d}",
                      config.W - 52, 82, "mono", 17, tuple(gfx.MUTED), 180,
                      "right", tracking=1.4)
        if int(t * 2) % 2 == 0:
            _rect(c, config.W - 196, 74, 8, 8, tuple(gfx.BAD), 220)
        gfx.draw_text(c, "LIVE", config.W - 182, 84, "mono", 15, tuple(gfx.BAD),
                      210, tracking=1.4)
        n = len(self.starts)
        for i in range(n):
            x = config.W - 52 - (n - 1 - i) * 20
            active = i <= scene_index
            _rect(c, x, 106, 10, 4,
                  tuple(gfx.ACCENT) if active else (80, 90, 105),
                  190 if active else 90)
        # progress (global timeline, not the local scene time)
        x0, x1, y = 52, config.W - 52, 1848
        global_t = float(self.starts[scene_index]) + t if scene_index < n else t
        p = skia.Paint(AntiAlias=True)
        p.setColor(gfx.col((80, 90, 105), 90))
        c.drawRect(skia.Rect.MakeXYWH(x0, y, x1 - x0, 3), p)
        prog = max(0.0, min(1.0, global_t / max(0.01, self.duration)))
        q = skia.Paint(AntiAlias=True)
        q.setColor(gfx.col(tuple(gfx.ACCENT), 220))
        c.drawRect(skia.Rect.MakeXYWH(x0, y, (x1 - x0) * prog, 3), q)

    # ---------------------------------------------------------------- scene frame
    def render_scene(self, scene_index: int, t: float):
        scenes = self.plan.get("scenes") or []
        scene = scenes[scene_index] if scenes else {}
        low = self.low.getCanvas()
        low.resetMatrix()
        try:
            self._draw_world(low, scene, t, scene_index)
        except Exception:
            _rect(low, 0, 0, SW, SH, (8, 8, 11))
            _rect(low, 20, 200, 230, 80, tuple(gfx.ACCENT))
        full = self.full.getCanvas()
        full.resetMatrix()
        full.clear(gfx.col((8, 8, 11)))
        scene_start = float(scene.get("start", 0) or 0)
        duration = max(0.5, float(scene.get("end", scene_start + 1) or scene_start + 1) - scene_start)
        kind = str(scene.get("kind") or "")
        anim = scene.get("pixel_animation") or "auto"
        if anim == "auto":
            anim = auto_animation(scene.get("text", ""), kind)
        # cinematic scene-specific camera + impact shake
        intro = gfx.ease_out(min(1.0, t / max(0.6, min(2.2, duration * 0.35))))
        progress = gfx.clamp(t / max(0.1, duration))
        if kind == "hook":
            zoom = 1.045 + 0.045 * intro + 0.008 * math.sin(t * 0.45)
        elif kind == "problem":
            zoom = 1.055 - 0.018 * gfx.ease_out(progress)
        elif kind == "insight":
            zoom = 1.035 + 0.012 * math.sin(t * 0.4)
        elif kind == "solution":
            zoom = 1.025 + 0.05 * intro
        elif kind == "cta":
            zoom = 1.07 - 0.035 * gfx.ease_out(progress)
        elif kind == "outro":
            zoom = 1.12 - 0.085 * gfx.ease_in_out(progress)
        else:
            zoom = 1.0 + 0.03 * intro
        if kind in ("hook", "problem"):
            zoom += 0.025
        zoom = max(1.0, zoom)
        # impact punch at the scene start
        zoom *= 1.0 + 0.06 * (1.0 - gfx.ease_out(min(1.0, t / 0.38)))
        shake_x = shake_y = 0.0
        if anim in ("error", "scared"):
            shake_x = math.sin(t * 55) * 1.6
            shake_y = math.cos(t * 47) * 1.2
        src_w = SW / zoom
        src_h = SH / zoom
        cx = SW / 2 + math.sin(t * 0.27 + scene_index * 1.3) * 1.8 + shake_x
        if kind == "insight":
            cx += math.sin(t * 0.35) * 2.5
        cy = SH * 0.53 + shake_y
        x0 = max(0.0, min(SW - src_w, cx - src_w / 2))
        y0 = max(0.0, min(SH - src_h, cy - src_h / 2))
        full.save()
        angle = math.sin(t * 0.52 + scene_index * 0.9) * (0.45 if kind in ("hook", "problem") else 0.10)
        if kind in ("hook", "problem"):
            angle += math.sin(t * 1.7) * 0.12 * (1 - gfx.ease_out(min(1.0, t / 1.2)))
        full.translate(self.out_w / 2, self.out_h / 2)
        full.rotate(angle)
        full.translate(-self.out_w / 2, -self.out_h / 2)
        full.drawImageRect(
            low_img := self.low.makeImageSnapshot(),
            skia.Rect.MakeXYWH(x0, y0, src_w, src_h),
            skia.Rect.MakeWH(self.out_w, self.out_h),
            self.nearest,
            None,
        )
        full.restore()
        chroma_k = 0.0
        if anim in ("error", "scared"):
            chroma_k = 0.10 + 0.07 * (0.5 + 0.5 * math.sin(t * 31))
        elif kind == "hook" and t < 0.65:
            chroma_k = 0.16 * (1 - t / 0.65)
        elif anim in ("victory", "happy") and t < 0.45:
            chroma_k = 0.08 * (1 - t / 0.45)
        if chroma_k > 0.01:
            for dx, color in ((-3, (255, 60, 90)), (3, (60, 220, 255))):
                ghost = skia.Paint()
                ghost.setAlphaf(chroma_k)
                ghost.setColorFilter(skia.ColorFilters.Blend(
                    gfx.col(color, 255), skia.BlendMode.kSrcIn))
                full.save()
                full.translate(dx, 0)
                full.drawImageRect(
                    low_img,
                    skia.Rect.MakeXYWH(x0, y0, src_w, src_h),
                    skia.Rect.MakeWH(self.out_w, self.out_h),
                    self.nearest,
                    ghost,
                )
                full.restore()
        if kind in ("hook", "problem") and t < 1.0:
            k = 1.0 - t
            cx, cy = self.out_w / 2, self.out_h * 0.46
            for i in range(12):
                a = i * math.tau / 12 + t * 0.35
                r0 = self.out_w * (0.16 + 0.03 * (i % 3))
                r1 = self.out_w * (0.48 + 0.11 * ((i * 5) % 4))
                path = skia.Path()
                path.moveTo(cx + math.cos(a) * r0, cy + math.sin(a) * r0)
                path.lineTo(cx + math.cos(a) * r1, cy + math.sin(a) * r1)
                paint = skia.Paint(AntiAlias=True)
                paint.setStyle(skia.Paint.kStroke_Style)
                paint.setStrokeWidth(2.0)
                paint.setColor(gfx.col((255, 255, 255), int(26 * k)))
                full.drawPath(path, paint)
        if t < 0.22:
            k = 1.0 - t / 0.22
            blur = skia.Paint()
            blur.setAlphaf(0.28 * k)
            for dx in (-7, 7):
                full.save()
                full.translate(dx, 0)
                full.drawImageRect(
                    low_img,
                    skia.Rect.MakeXYWH(x0, y0, src_w, src_h),
                    skia.Rect.MakeWH(self.out_w, self.out_h),
                    self.nearest,
                    blur,
                )
                full.restore()
        if self.quality != "fast" and self.settings.get("pixel_bloom", True):
            try:
                bloom = skia.Paint()
                bloom.setAlphaf(0.28)
                bloom.setBlendMode(skia.BlendMode.kScreen)
                bloom.setImageFilter(skia.ImageFilters.Blur(6.0, 6.0))
                full.drawImageRect(
                    low_img,
                    skia.Rect.MakeXYWH(x0, y0, src_w, src_h),
                    skia.Rect.MakeWH(self.out_w, self.out_h),
                    self.nearest,
                    bloom,
                )
            except Exception:
                pass
        # scene color script
        tint = tuple(getattr(self, "_active_tint",
                             self.profile.get("tint", (120, 140, 200))))
        if not getattr(self, "_diorama_active", False):
            if kind == "problem":
                tint = gfx.blend(tint, (255, 82, 120), 0.55)
            elif kind == "cta":
                tint = gfx.blend(tint, (255, 188, 78), 0.35)
        grade = skia.Paint()
        grade.setShader(skia.GradientShader.MakeLinear(
            [skia.Point(0, 0), skia.Point(0, self.out_h)],
            [gfx.col(tint, 0), gfx.col(tint, 10), gfx.col(tint, 0)],
            [0.0, 0.55, 1.0],
        ))
        full.drawRect(skia.Rect.MakeWH(self.out_w, self.out_h), grade)
        leak = skia.Paint()
        leak.setShader(skia.GradientShader.MakeRadial(
            skia.Point(self.out_w * 0.9, self.out_h * 0.12), self.out_w * 0.75,
            [gfx.col(tint, 22), gfx.col(tint, 0)],
            [0.0, 1.0],
        ))
        full.drawRect(skia.Rect.MakeWH(self.out_w, self.out_h), leak)
        if kind == "hook" and t < 0.55:
            k = 1.0 - t / 0.55
            for i in range(5):
                y = self.out_h * (0.14 + i * 0.15)
                w = 80 + (i * 47) % 140
                x = self.out_w - int((t * 1500 + i * 110) % (self.out_w + 200))
                _rect(full, x, y, w, 2, (255, 255, 255), int(26 * k))
        if kind in ("problem", "error") and t < 0.35:
            k = 1.0 - t / 0.35
            for i in range(3):
                sy = int((i + 1) * SH / 4)
                sh = 6
                dx = int(math.sin(t * 70 + i * 2) * 10 * k)
                src = skia.Rect.MakeXYWH(0, sy, SW, sh)
                dst = skia.Rect.MakeXYWH(dx, sy * self.out_h / SH,
                                         self.out_w, sh * self.out_h / SH)
                full.drawImageRect(low_img, src, dst, self.nearest, None)
        if self.vignette is not None:
            full.drawImageRect(
                self.vignette,
                skia.Rect.MakeWH(config.W, config.H),
                skia.Rect.MakeWH(self.out_w, self.out_h),
                self.linear,
                None,
            )
        if self.text_scale != 1.0:
            full.save()
            full.scale(self.text_scale, self.text_scale)
        try:
            smc = (smc_variant_for_text(scene.get("text", ""))
                   if self.topic == "trading"
                   and self.settings.get("pixel_smc", True) is not False else None)
            if smc:
                smc_bg, smc_card, smc_accent, smc_accent2, smc_hi, smc_good, smc_bad, smc_text, smc_muted = self._palette()
                smc_scale = self.out_w / SW / self.text_scale
                full.save()
                try:
                    full.scale(smc_scale, smc_scale)
                    plate_bottom = self._title_plate_bottom(scene) / smc_scale
                    smc_y = max(92.0, plate_bottom + 5)
                    self._draw_smc_chart(full, t, scene, smc, smc_accent, smc_accent2,
                                         smc_hi, smc_good, smc_bad, smc_bg, smc_card,
                                         smc_muted, smc_text, y0=smc_y)
                finally:
                    full.restore()
        except Exception:
            pass
        try:
            self._draw_title(full, scene, t, scene_index)
        except Exception:
            pass
        try:
            self._draw_big_overlay(full, scene, t)
        except Exception:
            pass
        if self.settings.get("pixel_cards", True) is not False:
            try:
                self._draw_cards(full, scene, t)
            except Exception:
                pass
        try:
            self._draw_captions(full, scene, t)
        except Exception:
            pass
        try:
            if self.settings.get("pixel_hud", False):
                self._draw_hud(full, scene_index, t)
            if self.settings.get("pixel_ticker", False):
                self._draw_ticker(full, scene_start + t)
            if self.settings.get("pixel_disclaimer", False):
                self._draw_disclaimer(full)
        except Exception:
            pass
        if self.settings.get("pixel_progress", False):
            scene_count = max(1, len(scenes))
            progress = (scene_index + gfx.clamp(t / max(0.1, duration))) / scene_count
            _rect(full, 0, 0, self.out_w * progress, 3, (198, 255, 61), 165)
        if self.text_scale != 1.0:
            full.restore()
        # light wipe + flash at the scene start
        if t < 0.38:
            k = t / 0.38
            fade = 1.0 - k
            flash_col = gfx.blend((255, 255, 255), tint, 0.55)
            _rect(full, 0, 0, self.out_w, self.out_h, flash_col,
                  int(30 * fade))
            band_w = 180 * (self.out_w / config.W)
            bx = -band_w + k * (self.out_w + band_w * 2)
            path = skia.Path()
            path.moveTo(bx, 0)
            path.lineTo(bx + band_w, 0)
            path.lineTo(bx + band_w - 180, self.out_h)
            path.lineTo(bx - 180, self.out_h)
            path.close()
            paint = skia.Paint(AntiAlias=True)
            paint.setColor(gfx.col(tint, int(52 * fade)))
            full.drawPath(path, paint)
            # expanding shockwave and speed streaks
            ring = skia.Paint(AntiAlias=True)
            ring.setStyle(skia.Paint.kStroke_Style)
            ring.setStrokeWidth(2.0)
            ring.setColor(gfx.col(tint, int(64 * fade)))
            full.drawCircle(self.out_w / 2, self.out_h * 0.46,
                            self.out_w * (0.10 + 0.58 * k), ring)
            for i in range(3):
                sy = self.out_h * (0.18 + i * 0.22)
                sx = self.out_w * (1.0 - k) - i * 80
                _rect(full, sx, sy, 240, 2, tint, int(46 * fade))
        fade_dur = 0.85 if kind == "outro" else 0.36
        end_k = gfx.clamp((t - (duration - fade_dur)) / fade_dur)
        if end_k > 0.01:
            if kind == "outro":
                _rect(full, 0, 0, self.out_w, self.out_h, (3, 4, 6),
                      int(255 * end_k))
            else:
                cols = 10
                col_w = self.out_w / cols
                h = self.out_h * end_k
                for i in range(cols):
                    x = i * col_w
                    if i % 2 == 0:
                        _rect(full, x, 0, col_w + 0.5, h, (5, 7, 9), 240)
                        _rect(full, x, h - 2, col_w + 0.5, 2, tint,
                              int(150 * end_k))
                    else:
                        _rect(full, x, self.out_h - h, col_w + 0.5, h,
                              (5, 7, 9), 240)
                        _rect(full, x, self.out_h - h, col_w + 0.5, 2, tint,
                              int(150 * end_k))
                if end_k > 0.8:
                    _rect(full, 0, 0, self.out_w, self.out_h, (3, 4, 6),
                          int(220 * (end_k - 0.8) / 0.2))
        sweep = (t * 70) % self.out_h
        _rect(full, 0, sweep, self.out_w, 2, (255, 255, 255), 9)
        if self.grain:
            img = self.grain[0]
            full.drawImageRect(
                img,
                skia.Rect.MakeWH(540, 960),
                skia.Rect.MakeWH(self.out_w, self.out_h),
                self.linear,
                self.grain_paint,
            )
        return self.full

    def _draw_captions(self, c, scene, local_t):
        start = float(scene.get("start", 0))
        end = float(scene.get("end", start + 1))
        phrases = []
        for p in self.plan.get("phrases", []):
            if p.get("scene") == scene.get("id"):
                source = p
            elif start - 0.01 <= float(p.get("t0", 0)) <= end + 0.01:
                source = p
            else:
                continue
            phrases.append({
                **source,
                "t0": float(source.get("t0", 0)) - start,
                "t1": float(source.get("t1", 0)) - start,
                "words": [
                    {**w, "t": float(w.get("t", 0)) - start}
                    for w in source.get("words", [])
                ],
            })
        if not phrases:
            text = str(scene.get("text") or "").strip()
            if not text:
                return
            # Safety net: never ship a pixel scene without subtitles, even if
            # the TTS timeline is missing for this render.
            words = [w for w in text.split() if w]
            duration = max(1.2, end - start)
            mid = max(1, len(words) // 2) if len(words) > 10 else len(words)
            groups = [words[:mid], words[mid:]] if mid < len(words) else [words]
            parts = max(1, len(groups))
            phrases = []
            for gi, group in enumerate(groups):
                if not group:
                    continue
                offset = gi * duration / parts
                span = duration / parts
                step = span / max(1, len(group))
                timed = [
                    {"w": w, "display": w, "t": offset + i * step, "d": step * 0.9}
                    for i, w in enumerate(group)
                ]
                phrases.append({
                    "t0": offset,
                    "t1": offset + span,
                    "text": " ".join(group),
                    "words": timed,
                })
        self._caption.phrases = phrases
        self._caption.p_starts = [float(p["t0"]) for p in phrases]
        self._caption.duration = max(0.1, end - start)
        self._caption.draw_subs(c, local_t)

    def preview_scene(self, scene_index: int, t: float, path: Path):
        self.render_scene(scene_index, t).makeImageSnapshot().save(str(path), skia.kPNG)
        return path


def _draw_talk_overlay(c, x, y, scale: float, ch: dict, t: float):
    """Mouth open/close + tiny voice bars layered over any gesture pose."""
    ctype = ch.get("type", "human")
    mouth_x = 18.0
    mouth_y = 19.0 if ctype == "animal" else 17.0 if ctype == "robot" else 16.0
    open_mouth = int(t * 10) % 2 == 0
    mw = max(2, int(4 * scale))
    mh = max(1, int((2 if open_mouth else 1) * scale))
    _rect(c, x + mouth_x * scale, y + mouth_y * scale, mw, mh, (18, 22, 28), 240)
    if open_mouth:
        _rect(c, x + (mouth_x + 1) * scale, y + (mouth_y + 1) * scale,
              max(1, int(2 * scale)), max(1, int(scale)), (112, 38, 46), 220)
    accent = tuple(gfx.ACCENT)
    ex = x + (31.0 if ctype == "animal" else 30.0) * scale
    ey = y + (16.0 if ctype == "animal" else 13.0) * scale
    step = max(2, int(2.2 * scale))
    w = max(2, int(1.2 * scale))
    for i in range(3):
        h = max(2, int(scale * (1 + (int(t * 13) + i) % 4)))
        _rect(c, ex + i * step, ey - h, w, h, accent, 205)


def _draw_sprite_part(c, sheet, sx, sy, sw, sh, x, y, sampling, scale: float = 1.0, alpha: int = 255):
    src = skia.Rect.MakeXYWH(sx, sy, sw, sh)
    dst = skia.Rect.MakeXYWH(float(x), float(y), sw * scale, sh * scale)
    paint = None
    if alpha < 255:
        paint = skia.Paint()
        paint.setAlphaf(max(0.0, min(1.0, alpha / 255.0)))
    c.drawImageRect(sheet, src, dst, sampling, paint)


def _draw_sprite(c, sheet, x, y, frame: int, sampling, scale: float = 1.0, alpha: int = 255):
    src = skia.Rect.MakeXYWH(frame * FRAME_W, 0, FRAME_W, FRAME_H)
    dst = skia.Rect.MakeXYWH(float(x), float(y), FRAME_W * scale, FRAME_H * scale)
    paint = None
    if alpha < 255:
        paint = skia.Paint()
        paint.setAlphaf(max(0.0, min(1.0, alpha / 255.0)))
    c.drawImageRect(sheet, src, dst, sampling, paint)


def _pixel_line(c, x0, y0, x1, y1, width, color, alpha=255):
    """Thick pixel line with no anti-aliasing (keeps the 8/16-bit look)."""
    steps = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
    w = max(1, int(round(width)))
    for i in range(steps + 1):
        u = i / max(1, steps)
        x = x0 + (x1 - x0) * u
        y = y0 + (y1 - y0) * u
        _rect(c, round(x - w / 2), round(y - w / 2), w, w, color, alpha)


def _pixel_ring(c, cx, cy, r, color, alpha=200, step=5.0,
                start=0.0, end=math.tau):
    """Dotted pixel circle. Reads like a radar / hologram at low resolution."""
    if r <= 0 or alpha <= 0:
        return
    n = max(8, int(abs(end - start) * max(1.0, r) / max(1.0, step)))
    for i in range(n + 1):
        a = start + (end - start) * i / n
        _pixel(c, cx + math.cos(a) * r, cy + math.sin(a) * r, color, alpha)


def _draw_limbs(c, ox, oy, scale, ch, anim, t, env, part="arms"):
    """Procedural arms and legs: continuous angles, elbows, hands and shoes."""
    slim = ch.get("proportions") == "slim"
    wide = ch.get("proportions") == "wide"
    body_x = 14 if slim else 11 if wide else 12
    body_w = 12 if slim else 18 if wide else 16
    if ch.get("gender") == "female":
        body_x += 1
        body_w = max(10, body_w - 2)
    skin = ch["skin"]
    shirt = ch["shirt"]
    pants = ch["pants"]
    shoes = ch["shoes"]
    outline = (8, 10, 14)
    skin_shadow = gfx.blend(skin, (0, 0, 0), 0.18)
    cuff = gfx.blend(shirt, (0, 0, 0), 0.28)
    sway = math.sin(t * 1.65) * 4.0
    breath = math.sin(t * 2.1) * 2.0

    def arm(sh, a1, a2, sleeve=shirt, side="r"):
        a1r = math.radians(a1)
        a2r = math.radians(a1 + a2)
        ex = sh[0] + math.cos(a1r) * 7.4
        ey = sh[1] + math.sin(a1r) * 7.4
        hx = ex + math.cos(a2r) * 7.8
        hy = ey + math.sin(a2r) * 7.8
        sx, sy = ox + sh[0] * scale, oy + sh[1] * scale
        exx, eyy = ox + ex * scale, oy + ey * scale
        hxx, hyy = ox + hx * scale, oy + hy * scale
        _pixel_line(c, sx, sy, exx, eyy, 4.6 * scale, outline)
        _pixel_line(c, exx, eyy, hxx, hyy, 4.2 * scale, outline)
        _pixel_line(c, sx, sy, exx, eyy, 4.0 * scale, sleeve)
        _pixel_line(c, exx, eyy, hxx, hyy, 3.6 * scale, skin)
        _pixel_line(c, sx, sy, sx + (exx - sx) * 0.35, sy + (eyy - sy) * 0.35,
                    1.2 * scale, gfx.blend(sleeve, (255, 255, 255), 0.20))
        # cuff + watch
        _rect(c, exx - 2.0 * scale, eyy - 2.0 * scale, 4 * scale, 4 * scale, cuff)
        _rect(c, exx - 2.0 * scale, eyy - 2.0 * scale, 4 * scale, 1 * scale,
              tuple(gfx.ACCENT), 210)
        # hand + fingers
        hw = max(2, int(round(4.0 * scale)))
        _rect(c, hxx - hw / 2, hyy - hw / 2, hw, hw, skin)
        _rect(c, hxx - hw / 2, hyy - hw / 2, hw, max(1, int(scale * 0.7)),
              gfx.blend(skin, (255, 255, 255), 0.18))
        _rect(c, hxx - hw / 2 + hw * 0.18, hyy - hw / 2 + hw * 0.62,
              max(1, int(scale * 0.55)), max(1, int(scale * 0.55)), skin_shadow)
        _rect(c, hxx - hw / 2 + hw * 0.62, hyy - hw / 2 + hw * 0.62,
              max(1, int(scale * 0.55)), max(1, int(scale * 0.55)), skin_shadow)
        # pointing finger
        fx = hxx + math.cos(a2r) * 2.0 * scale
        fy = hyy + math.sin(a2r) * 2.0 * scale
        _pixel_line(c, hxx, hyy, fx, fy, max(1, int(scale * 0.8)), skin)
        if side == "r" and anim == "thumbs_up":
            _rect(c, hxx - 1.1 * scale, hyy - 4.2 * scale,
                  2.2 * scale, 4.0 * scale, skin)
            _rect(c, hxx - 0.5 * scale, hyy - 3.4 * scale,
                  1.0 * scale, 2.6 * scale, skin_shadow, 200)
        if side == "r" and anim == "point":
            px = hxx + math.cos(a2r) * 11 * scale
            py = hyy + math.sin(a2r) * 11 * scale
            _pixel_line(c, hxx, hyy, px, py, max(1, int(scale * 0.7)),
                        (210, 180, 120), 240)
            _rect(c, px - scale, py - scale, 2 * scale, 2 * scale,
                  (255, 220, 120), 240)
            for i in range(3):
                sx = px + math.sin(t * 7 + i * 2) * 4 * scale
                sy = py - (3 + i * 3) * scale
                _rect(c, sx, sy, max(1, int(scale * 0.6)), max(1, int(scale * 0.6)),
                      (255, 220, 120), 150)
        elif side == "r" and anim == "show":
            _rect(c, hxx - 2 * scale, hyy - 5 * scale, 8 * scale, 11 * scale,
                  (12, 16, 22), 240)
            _rect(c, hxx - 1 * scale, hyy - 4 * scale, 6 * scale, 7 * scale,
                  (30, 60, 90), 240)
            _rect(c, hxx - 0.5 * scale, hyy + 1 * scale, 4 * scale, 1 * scale,
                  tuple(gfx.ACCENT), 200)

    def leg(hip, a1, a2):
        a1r = math.radians(a1)
        a2r = math.radians(a1 + a2)
        kx = hip[0] + math.cos(a1r) * 7.5
        ky = hip[1] + math.sin(a1r) * 7.5
        ax = kx + math.cos(a2r) * 7.5
        ay = ky + math.sin(a2r) * 7.5
        hx, hy = ox + hip[0] * scale, oy + hip[1] * scale
        kxx, kyy = ox + kx * scale, oy + ky * scale
        axx, ayy = ox + ax * scale, oy + ay * scale
        _pixel_line(c, hx, hy, kxx, kyy, 5.0 * scale, outline)
        _pixel_line(c, kxx, kyy, axx, ayy, 4.8 * scale, outline)
        _pixel_line(c, hx, hy, kxx, kyy, 4.2 * scale, pants)
        _pixel_line(c, kxx, kyy, axx, ayy, 4.0 * scale, pants)
        _pixel_line(c, hx, hy, kxx, kyy, 1.1 * scale,
                    gfx.blend(pants, (255, 255, 255), 0.12))
        # shoe follows the ankle
        sw, sh = 8.0 * scale, 3.6 * scale
        _rect(c, axx - 4.3 * scale, ayy - 1.0 * scale, sw + 1.8 * scale, sh + 1.4 * scale, outline)
        _rect(c, axx - 3.8 * scale, ayy - 0.7 * scale, sw, sh, shoes)
        _rect(c, axx - 2.6 * scale, ayy + 0.2 * scale, 4.0 * scale, 0.9 * scale,
              gfx.blend(shoes, (255, 255, 255), 0.18))

    if part == "legs":
        hip_l = (body_x + 3, 39)
        hip_r = (body_x + body_w - 3, 39)
        if anim == "walk":
            swing = math.sin(t * 7.2) * 24
            leg(hip_l, 88 + swing, max(0, -swing * 0.45))
            leg(hip_r, 88 - swing, max(0, swing * 0.45))
        else:
            loop, keys = LEG_KEYS.get(anim, LEG_KEYS["idle"])
            a_l, e_l, a_r, e_r = _kf(t, keys, loop)
            leg(hip_l, a_l, e_l)
            leg(hip_r, a_r, e_r)
        return

    sh_l = (body_x, 24)
    sh_r = (body_x + body_w, 24)
    if anim == "walk":
        swing = math.sin(t * 7.2) * 26
        a_l, e_l = 92 + swing, 8 + max(0, -swing) * 0.4
        a_r, e_r = 92 - swing, 8 + max(0, swing) * 0.4
    else:
        loop, left_keys, right_keys = ARM_KEYS.get(anim, ARM_KEYS["idle"])
        a_l, e_l = _kf(t, left_keys, loop)
        a_r, e_r = _kf(t, right_keys, loop)
        if anim in ("talk", "explain"):
            a_r -= env * 8.0
            e_r += env * 4.0
    arm(sh_l, a_l, e_l, side="l")
    arm(sh_r, a_r, e_r, side="r")


def _draw_image_sprite(c, image, x, y, max_w: float, max_h: float, sampling):
    iw = float(image.width())
    ih = float(image.height())
    if iw <= 0 or ih <= 0:
        return
    scale = min(max_w / iw, max_h / ih)
    w = iw * scale
    h = ih * scale
    # Keep the uploaded character centred and standing on the same baseline.
    dx = x + (max_w - w) / 2
    dy = y + (max_h - h)
    dst = skia.Rect.MakeXYWH(dx, dy, w, h)
    src = skia.Rect.MakeWH(image.width(), image.height())
    c.drawImageRect(image, src, dst, sampling, None)


def _count_value(value: str, k: float) -> str:
    """Animate numbers inside a card value from 0 to the target."""
    if k >= 0.999:
        return value
    import re

    def repl(match):
        raw = match.group(0)
        cleaned = raw.replace(" ", "").replace(",", ".")
        try:
            number = float(cleaned)
        except ValueError:
            return raw
        current = number * k
        if "." in cleaned:
            return f"{current:.1f}".replace(".", ",")
        return f"{int(round(current)):,}".replace(",", " ")

    return re.sub(r"\d+(?:[ \u00a0]\d+)*(?:[.,]\d+)?", repl, value)


def _wrap_text(text: str, style: str, size: int, max_w: float) -> list[str]:
    words = str(text).split()
    lines: list[str] = []
    cur: list[str] = []
    for word in words:
        test = " ".join(cur + [word])
        if cur and gfx.text_w(test, style, size, -1.0) > max_w:
            lines.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        lines.append(" ".join(cur))
    return lines


def _encode_scene(renderer: PixelRenderer, scene_index: int, duration: float,
                  path: Path, fast: bool, progress=None, cancel=None) -> Path:
    total = max(1, int(round(duration * config.FPS)))
    if renderer.quality == "fast":
        preset, crf = "ultrafast", 24
        x264_params = ""
    elif renderer.quality == "ultra":
        preset, crf = "slow", 17
        x264_params = "aq-mode=3:aq-strength=1.15:deblock=-1,-1"
    else:
        preset, crf = "slow", 20
        x264_params = "aq-mode=3:aq-strength=1.05:deblock=-1,-1"
    cmd = [
        config.FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{renderer.out_w}x{renderer.out_h}",
        "-r", str(config.FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", preset,
        "-crf", str(crf), "-profile:v", "high", "-level", "4.2",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    if x264_params:
        cmd += ["-x264-params", x264_params]
    if renderer.out_w != config.W or renderer.out_h != config.H:
        cmd += ["-vf", f"scale={config.W}:{config.H}:flags=lanczos"]
    cmd.append(str(path))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in range(total):
            if cancel and cancel():
                break
            img = renderer.render_scene(scene_index, frame / config.FPS).makeImageSnapshot()
            proc.stdin.write(img.tobytes())
            if progress and frame % 30 == 0:
                progress(frame / max(1, total))
    finally:
        if proc.stdin:
            proc.stdin.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"FFmpeg завершился с кодом {code}")
    if not path.exists() or path.stat().st_size < 1000:
        raise RuntimeError("Не удалось собрать сцену")
    return path


def _render_scene_process(plan: dict, settings: dict, audio_path: str,
                          scene_index: int, duration: float, clip: str,
                          fast: bool, work_root: str) -> str:
    """Render one scene in a worker process (its own Skia surface and sprite)."""
    renderer = PixelRenderer(plan, settings, Path(work_root))
    renderer.set_audio(Path(audio_path))
    _encode_scene(renderer, scene_index, duration, Path(clip), fast)
    return clip


def render_pixel_video(plan: dict, settings: dict, out_path: Path, audio_path: Path,
                       workdir: Path, progress=None, cancel=None,
                       scene_index: int | None = None,
                       reuse_clips: dict[int, Path] | None = None) -> dict:
    scenes = plan.get("scenes") or []
    if not scenes:
        raise RuntimeError("Нет сцен для пиксельного рендера")
    fast = settings.get("quality") == "fast"
    workdir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    reuse = reuse_clips or {}
    total_scenes = len(scenes)

    # Full renders are scene-parallel: each worker gets its own renderer,
    # sprite sheet and FFmpeg pipe. This is the difference between a 70-second
    # video finishing in minutes instead of hitting the Actions timeout.
    parallel = (
        scene_index is None
        and len(scenes) >= 2
        and (os.name != "nt" or os.environ.get("PIXEL_PARALLEL") == "1")
        and (os.cpu_count() or 1) >= 2
    )
    if parallel:
        pending = {}
        for i, scene in enumerate(scenes):
            duration = max(1.0, float(scene.get("end", 0)) - float(scene.get("start", 0)))
            clip = workdir / f"scene-{i + 1:02d}.mp4"
            if i in reuse and Path(reuse[i]).exists():
                shutil.copyfile(reuse[i], clip)
                clips.append(clip)
                continue
            pending[i] = (duration, clip)
        if pending:
            workers = max(1, min(4, os.cpu_count() or 2, len(pending)))
            done = 0
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        _render_scene_process,
                        plan, settings, str(audio_path), i, duration, str(clip), fast,
                        str(workdir / f"worker-{i + 1:02d}"),
                    ): i
                    for i, (duration, clip) in pending.items()
                }
                for future in as_completed(futures):
                    if cancel and cancel():
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise RuntimeError("Генерация отменена")
                    i = futures[future]
                    future.result()
                    done += 1
                    if progress:
                        progress(
                            45 + int(40 * (len(clips) + done) / max(1, total_scenes)),
                            f"Пиксельная сцена {i + 1}/{total_scenes}",
                        )
            clips.extend(clip for _, clip in pending.values())
        # restore scene order after parallel workers
        order = {i: workdir / f"scene-{i + 1:02d}.mp4" for i in range(total_scenes)}
        clips = [order[i] for i in range(total_scenes) if order[i].exists()]
    else:
        renderer = PixelRenderer(plan, settings, workdir)
        renderer.set_audio(audio_path)
        for i, scene in enumerate(scenes):
            duration = max(1.0, float(scene.get("end", 0)) - float(scene.get("start", 0)))
            clip = workdir / f"scene-{i + 1:02d}.mp4"
            if scene_index is not None and scene_index != i and i in reuse and Path(reuse[i]).exists():
                shutil.copyfile(reuse[i], clip)
                clips.append(clip)
                continue
            if scene_index is None and i in reuse and Path(reuse[i]).exists():
                shutil.copyfile(reuse[i], clip)
                clips.append(clip)
                continue
            if progress:
                progress(45 + int(40 * i / max(1, total_scenes)),
                         f"Пиксельная сцена {i + 1}/{total_scenes}")
            _encode_scene(
                renderer, i, duration, clip, fast,
                progress=lambda p, idx=i: progress(
                    45 + int(40 * (idx + max(0.0, min(1.0, p))) / max(1, total_scenes)),
                    f"Пиксельная сцена {idx + 1}/{total_scenes}",
                ) if progress else None,
                cancel=cancel,
            )
            clips.append(clip)
    if progress:
        progress(88, "Склеиваю сцены и накладываю звук")
    render._concat_and_mux(clips, audio_path, out_path, workdir, config.FFMPEG)
    if not out_path.exists() or out_path.stat().st_size < 50_000:
        raise RuntimeError("Пиксельное видео не создано")
    if progress:
        progress(98, "Финальный MP4 готов")
    return {"scene_clips": clips, "duration": plan.get("duration"), "scenes": len(scenes)}


def render_pixel_poster(plan: dict, settings: dict, workdir: Path, path: Path) -> None:
    try:
        renderer = PixelRenderer(plan, settings, workdir)
        scenes = plan.get("scenes") or []
        if not scenes:
            return
        duration = max(1.0, float(scenes[0].get("end", 1)) - float(scenes[0].get("start", 0)))
        renderer.preview_scene(0, min(1.2, max(0.3, duration * 0.3)), path)
    except Exception:
        pass
