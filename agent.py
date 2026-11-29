"""Catalogue-grounded anticipatory shopping agent for the supplied evaluator.

The implementation intentionally uses only the Python standard library.  It
keeps request understanding separate from commitment: searches may happen
early, while a product is committed only when the current evidence is strong.
"""

import re
from collections import defaultdict

from search import FILTER_FIELDS, load_catalogue


FIELD_ORDER = ("category", "colour", "size", "brand", "max_price")

ALIASES = {
    "joggers": "track pants", "jogger": "track pants", "trackpants": "track pants",
    "runners": "running shoes", "runner": "running shoes",
    "jogging shoes": "running shoes", "running sneakers": "running shoes",
    "casual shoes": "sneakers", "casual sneaker": "sneakers", "casual sneakers": "sneakers",
    "floaters": "sandals", "floater": "sandals", "slides": "sandals", "slide": "sandals",
    "rucksack": "backpacks", "rucksacks": "backpacks", "bag pack": "backpacks", "bagpack": "backpacks",
    "tee": "t-shirts", "t shirt": "t-shirts", "tshirt": "t-shirts", "tshirts": "t-shirts",
    "denims": "jeans", "denim": "jeans", "hoodie": "hoodies", "hooded sweatshirt": "hoodies",
    "kurta": "kurtas", "shirt": "shirts", "jacket": "jackets", "headset": "headphones",
    "wrist watch": "watches", "wristwatch": "watches", "gray": "grey", "navy blue": "navy",
    "olive green": "olive", "dress": "dresses", "cap": "caps", "watch": "watches", "wallet": "wallets",
}

HINDI_WORDS = {
    "kaala": "black", "kaale": "black", "kala": "black", "laal": "red",
    "gulabi": "pink", "bhura": "brown", "neela": "blue", "neeli": "blue",
    "mujhe": "", "chahiye": "", "dikhao": "", "milega": "", "bhaiya": "",
    "mere liye": "", "kya aapke paas": "", "matlab": "matlab", "nahi": "nahi",
}

SIZE_ALIASES = {
    "extra small": "XS", "x small": "XS", "small": "S", "medium": "M", "med": "M",
    "large": "L", "extra large": "XL", "x large": "XL", "double xl": "XXL", "xxl": "XXL", "2xl": "XXL",
}

CORRECTION_MARKERS = (
    "oops", "sorry", "no wait", "make that", "change that to", "i meant",
    "actually", "no no", "wait", "matlab", "nahi",
)
TERMINAL_WORDS = {"please", "thanks", "thank", "it", "kya", "milega", "hai", "chahiye"}

ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
        "seventy": 70, "eighty": 80, "ninety": 90}


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def edit_distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def word_number(words):
    """Parse a small, commerce-focused English number phrase."""
    total = 0
    current = 0
    consumed = 0
    for word in words:
        if word in ONES:
            current += ONES[word]
        elif word in TENS:
            current += TENS[word]
        elif word == "hundred":
            current = max(1, current) * 100
        elif word in ("thousand", "k"):
            total += max(1, current) * 1000
            current = 0
        elif word in ("and", "point"):
            continue
        else:
            break
        consumed += 1
    return (total + current if consumed else None), consumed


def parse_amount(text):
    """Return the last amount in text, supporting numeric, k, and word forms."""
    # Only parse numbers in the budget portion.  Otherwise shoe/clothing sizes
    # such as 9, 10, 32, or 2XL can be mistaken for prices.
    lower = text.lower()
    hindi_amounts = {
        "pandrah sau": 1500, "satrah sau": 1700, "dhai hazaar": 2500,
        "saadhe teen hazaar": 3500, "paanch hazaar": 5000,
    }
    for phrase, value in hindi_amounts.items():
        if phrase in lower:
            return value
    adjacent = re.search(r"(\d+(?:\.\d+)?\s*k|\d[\d,]*)\s*(?:tak|se kam|ke andar|andar)\b", lower)
    if adjacent:
        raw = adjacent.group(1).replace(",", "").strip()
        return int(round(float(raw[:-1]) * 1000)) if raw.endswith("k") else int(float(raw))
    marker = re.search(r"(?:under|below|less than|within|up to|not more than|max|budget)\b", lower)
    if not marker:
        bare_k = re.search(r"(?<![a-z0-9])\d+(?:\.\d+)?\s*k(?![a-z])", lower)
        if bare_k:
            return int(round(float(bare_k.group(0).replace("k", "").strip()) * 1000))
    budget_text = lower[marker.end():] if marker else ""
    numeric = re.findall(r"(?<![a-z])(?:\d+(?:\.\d+)?\s*k|\d[\d,]*)(?![a-z])", budget_text)
    values = []
    for raw in numeric:
        value = raw.replace(",", "").strip()
        if value.endswith("k"):
            values.append(int(round(float(value[:-1]) * 1000)))
        else:
            values.append(int(float(value)))
    words = tokens(budget_text)
    value, used = word_number(words[:6])
    if used:
        return value
    # Hindi commerce phrases explicitly present in the supplied development set.
    # The first amount after a budget marker is the budget.  Later numbers are
    # commonly sizes or conversational details.
    return values[0] if values else None


class Agent:
    def __init__(self, tools):
        self.tools = tools
        self.catalogue = load_catalogue()
        self.vocab = {
            field: sorted({str(row[field]).lower() for row in self.catalogue if row[field]},
                          key=len, reverse=True)
            for field in ("category", "colour", "brand", "size")
        }
        self.category_aliases = {k: v for k, v in ALIASES.items()
                                 if v in self.vocab["category"]}
        self.colour_aliases = {k: v for k, v in {**HINDI_WORDS, "navy blue": "navy", "gray": "grey"}.items()
                               if v in self.vocab["colour"]}
        self.brand_aliases = {value: value for value in self.vocab["brand"]}
        self.size_aliases = {k: v for k, v in SIZE_ALIASES.items() if v.lower() in self.vocab["size"]}
        self.product_by_id = {row["product_id"]: row for row in self.catalogue}
        self.start(None)

    def start(self, request_id):
        self.request_id = request_id
        self.words = []
        self.text = ""
        self.filters = {field: None for field in FIELD_ORDER}
        self.evidence = {}
        self.rejected = defaultdict(set)
        self.cache = {}
        self.candidates = []
        self.current_commit = None
        self.last_key = None
        self.stable_candidate = None
        self.stable_count = 0

    def _normalised_text(self, text):
        text = text.lower().replace("₹", " rs ").replace("-", " ").replace("'", "")
        for source, target in sorted({**ALIASES, **HINDI_WORDS}.items(), key=lambda x: len(x[0]), reverse=True):
            if target:
                text = re.sub(rf"\b{re.escape(source)}\b", target, text)
            else:
                text = re.sub(rf"\b{re.escape(source)}\b", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _find_value(self, text, field):
        values = self.vocab[field]
        aliases = self.category_aliases if field == "category" else self.colour_aliases if field == "colour" else {}
        candidates = list(values) + list(aliases)
        found = []
        compact = re.sub(r"[^a-z0-9 ]", " ", text)
        for value in candidates:
            value_text = re.sub(r"[^a-z0-9 ]", " ", value)
            match = re.search(rf"(?<![a-z0-9]){re.escape(value_text)}(?![a-z0-9])", compact)
            if match:
                found.append((match.end(), len(value_text), aliases.get(value, value)))
        if found:
            return max(found)[2]
        return None

    def _find_size(self, text):
        if re.search(r"\bdas\s+number\b", text):
            return "10"
        number_words = {"six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
                        "eleven": "11"}
        correction_size = re.findall(
            r"(?:actually|oops|sorry|i meant|change that to|make that)\s+(?:size\s+)?([a-z0-9]+)", text
        )
        if correction_size:
            value = number_words.get(correction_size[-1], correction_size[-1]).upper()
            if value.lower() in self.vocab["size"]:
                return value
        found = []
        for alias, canonical in self.size_aliases.items():
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text):
                found.append((match.end(), len(alias), canonical))
        for match in re.finditer(r"(?<![a-z0-9])(xxl|2xl|xl|xs)(?![a-z0-9])", text):
            canonical = "XXL" if match.group(1) == "2xl" else match.group(1).upper()
            found.append((match.end(), len(match.group(1)), canonical))
        for match in re.finditer(r"(?<![a-z0-9])([sml])\s+size\b", text):
            found.append((match.end(), 1, match.group(1).upper()))
        for match in re.finditer(r"\b(?:size|uk|waist)\s+([a-z0-9]+)", text):
            value = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                     "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
                     "eleven": "11"}.get(match.group(1), match.group(1)).upper()
            if value.lower() in self.vocab["size"]:
                found.append((match.end(), len(match.group(1)), value))
        if found:
            return max(found)[2]
        size_words = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                      "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
                      "eleven": "11"}
        matches = re.findall(r"\b(?:size|uk|waist)\s+([a-z0-9]+)", text)
        if matches:
            value = size_words.get(matches[-1], matches[-1]).upper()
            if value.lower() in self.vocab["size"]:
                return value
        return None

    def _parse_filters(self, text):
        normal = self._normalised_text(text)
        result = {}
        for field in ("category", "colour", "brand"):
            value = self._find_value(normal, field)
            if value:
                result[field] = value
        size = self._find_size(normal)
        if size:
            result["size"] = size
        amount = parse_amount(normal)
        budget_words = ("under", "below", "less than", "within", "up to", "not more than", "max", "budget",
                        "tak", "se kam", "ke andar", "andar")
        if amount is not None and (any(marker in normal for marker in budget_words)
                                   or re.search(r"(?<![a-z0-9])\d+(?:\.\d+)?\s*k(?![a-z])", normal)):
            result["max_price"] = amount
        return normal, result

    def _is_correction(self, text):
        return any(marker in text for marker in CORRECTION_MARKERS)

    def _apply_filters(self, parsed, text):
        correction = self._is_correction(text)
        for field, value in parsed.items():
            if correction and self.filters.get(field) and self.filters[field] != value:
                self.rejected[field].add(self.filters[field])
            self.filters[field] = value
            self.evidence[field] = {"value": value, "correction": correction}

    def _query_and_filters(self):
        query = " ".join(str(self.filters[field]) for field in ("category", "colour", "brand", "size")
                          if self.filters[field] is not None)
        filters = {key: value for key, value in self.filters.items() if value is not None}
        return query, filters

    def _search(self):
        query, filters = self._query_and_filters()
        if len(filters) < 2:
            self.candidates = []
            return self.candidates
        key = (query, tuple(sorted(filters.items())))
        if key == self.last_key:
            return self.candidates
        if key not in self.cache:
            self.cache[key] = self.tools.search(query=query, filters=filters, k=10)
        self.last_key = key
        self.candidates = self.cache[key]
        return self.candidates

    def _score(self, product):
        score = 0.0
        for field in ("category", "colour", "size", "brand"):
            value = self.filters.get(field)
            if value is not None and product[field].lower() == str(value).lower():
                score += 5.0
        if self.filters.get("max_price") is not None:
            if product["price"] <= self.filters["max_price"]:
                score += 3.0
            else:
                return -1e9
        query_words = set(tokens(self.text))
        product_words = set(tokens(" ".join(str(product[k]) for k in ("title", "brand", "category", "colour", "size", "description"))))
        score += 0.25 * len(query_words & product_words)
        return score

    def _ranked(self):
        ranked = [(self._score(product), product) for product in self.candidates]
        ranked.sort(key=lambda item: (item[0], -int(item[1]["price"])), reverse=True)
        return ranked

    def observe(self, word):
        self.words.append(str(word))
        self.text = " ".join(self.words)
        normal, parsed = self._parse_filters(self.text)
        self._apply_filters(parsed, normal)
        candidates = self._search()
        ranked = self._ranked()
        if not ranked or ranked[0][0] < 0:
            return {"filters": dict(self.filters), "confidence": 0.0}
        # A commit is intentionally conservative: a unique strict candidate is
        # safer than guessing among similarly matching products.
        top_score, top = ranked[0]
        second_score = ranked[1][0] if len(ranked) > 1 else -1e9
        known = sum(value is not None for value in self.filters.values())
        unique = len([item for item in ranked if item[0] == top_score]) == 1
        strong_margin = (top_score - second_score) >= 3.0
        if len(candidates) == 1 and top["product_id"] == self.stable_candidate:
            self.stable_count += 1
        elif len(candidates) == 1:
            self.stable_candidate = top["product_id"]
            self.stable_count = 1
        else:
            self.stable_candidate = None
            self.stable_count = 0

        # A wrong commit costs more than a missed earliness opportunity.  This
        # gate therefore requires a strict singleton result, repeated stability,
        # several official constraints, and a natural terminal cue.
        terminal = self.words[-1].lower().strip(".,?!") in TERMINAL_WORDS
        recent_text = " ".join(self.words[-4:])
        if (unique and strong_margin and len(candidates) == 1
                and self.stable_count >= 2 and known >= 4
                and terminal and not self._is_correction(recent_text)):
            return {"commit": top["product_id"], "filters": dict(self.filters), "confidence": 0.98}
        return {"filters": dict(self.filters), "confidence": 0.5 if len(candidates) == 1 else 0.2}

    def finish(self):
        self.text = " ".join(self.words)
        normal, parsed = self._parse_filters(self.text)
        self._apply_filters(parsed, normal)
        self._search()
        ranked = self._ranked()
        return ranked[0][1]["product_id"] if ranked and ranked[0][0] >= 0 else None

