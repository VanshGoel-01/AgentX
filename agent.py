"""Catalogue-grounded anticipatory shopping agent for the supplied evaluator.

The implementation intentionally uses only the Python standard library.  It
keeps request understanding separate from commitment: searches use bounded
remote-style queries (`k=10`) with exact non-truncated subset caching, while
a product is committed only when the current evidence is unique and stable.
"""

import re
from collections import defaultdict

from search import load_catalogue


FIELD_ORDER = ("category", "colour", "size", "brand", "max_price")

CATEGORY_ALIASES = {
    "joggers": "track pants", "jogger": "track pants", "trackpants": "track pants",
    "trackpant": "track pants", "sweatpants": "track pants", "lower": "track pants",
    "lowers": "track pants",
    "runners": "running shoes", "runner": "running shoes",
    "jogging shoes": "running shoes", "jogging shoe": "running shoes",
    "running sneakers": "running shoes", "running sneaker": "running shoes",
    "sports shoes": "running shoes", "sport shoes": "running shoes",
    "casual shoes": "sneakers", "casual shoe": "sneakers",
    "casual sneaker": "sneakers", "casual sneakers": "sneakers",
    "trainers": "sneakers", "trainer": "sneakers",
    "floaters": "sandals", "floater": "sandals", "slides": "sandals", "slide": "sandals",
    "slippers": "sandals", "flip flops": "sandals", "chappal": "sandals", "chappals": "sandals",
    "rucksack": "backpacks", "rucksacks": "backpacks",
    "bag pack": "backpacks", "bag packs": "backpacks",
    "bagpack": "backpacks", "bagpacks": "backpacks",
    "daypack": "backpacks", "school bag": "backpacks", "laptop bag": "backpacks",
    "tee": "t-shirts", "tees": "t-shirts",
    "t shirt": "t-shirts", "t shirts": "t-shirts",
    "tshirt": "t-shirts", "tshirts": "t-shirts",
    "denims": "jeans", "denim": "jeans",
    "hooded sweatshirt": "hoodies", "hooded sweatshirts": "hoodies",
    "sweatshirt": "hoodies", "sweatshirts": "hoodies",
    "headset": "headphones", "headsets": "headphones",
    "earphones": "headphones", "earphone": "headphones",
    "wrist watch": "watches", "wrist watches": "watches",
    "wristwatch": "watches", "wristwatches": "watches",
    "purse": "wallets", "billfold": "wallets",
}

COLOUR_ALIASES = {
    "gray": "grey", "golden": "gold", "silvery": "silver",
    "navy blue": "navy", "olive green": "olive", "maroon red": "maroon",
    # Hindi colours
    "kaala": "black", "kaale": "black", "kaali": "black",
    "kala": "black", "kale": "black", "kali": "black",
    "safed": "white", "safaid": "white",
    "laal": "red", "lal": "red",
    "neela": "blue", "neele": "blue", "neeli": "blue", "nila": "blue", "nili": "blue",
    "hara": "green", "hare": "green", "hari": "green",
    "peela": "yellow", "peele": "yellow", "peeli": "yellow", "pila": "yellow", "pili": "yellow",
    "gulabi": "pink", "gulaabi": "pink",
    "bhura": "brown", "bhure": "brown", "bhuri": "brown",
    "bhoora": "brown", "bhoore": "brown", "bhoori": "brown",
    "sunehra": "gold", "sunahra": "gold",
    "chandi": "silver",
    "sleti": "grey", "saleti": "grey",
}

HINDI_FILLERS = (
    "kya aapke paas", "mere liye", "mujhe", "chahiye", "dikhao",
    "milega", "milegi", "bhaiya", "hai kya", "aur haan",
)

SIZE_ALIASES = {
    "extra small": "XS", "x small": "XS",
    "small": "S",
    "medium": "M", "med": "M",
    "large": "L",
    "extra large": "XL", "x large": "XL",
    "double xl": "XXL", "xxl": "XXL", "2xl": "XXL",
}

CORRECTION_MARKERS = (
    "oops", "sorry", "no wait", "make that", "make it", "change that to",
    "i meant", "i mean", "or rather", "actually", "no no", "wait",
    "instead", "matlab", "nahi",
)

ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

HINDI_NUMBERS = {
    "ek": 1, "do": 2, "teen": 3, "chaar": 4, "char": 4,
    "paanch": 5, "panch": 5, "chhe": 6, "che": 6, "chhah": 6,
    "saat": 7, "sat": 7, "aath": 8, "ath": 8, "nau": 9, "das": 10,
    "gyarah": 11, "barah": 12, "terah": 13, "chaudah": 14,
    "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18, "unnis": 19,
    "bees": 20, "pachees": 25, "pachis": 25, "tees": 30,
    "chalis": 40, "pachaas": 50, "pachas": 50, "saath": 60,
    "sattar": 70, "assi": 80, "nabbe": 90,
}

ALL_NUMBER_WORDS = {**ONES, **TENS, **HINDI_NUMBERS}
FRACTION_MODIFIERS = {"dedh": 1.5, "dhai": 2.5, "dhaai": 2.5}
HALF_PREFIXES = {"saadhe", "sadhe"}
QUARTER_PLUS_PREFIXES = {"sawa", "sava"}
QUARTER_MINUS_PREFIXES = {"paune"}
MULTIPLIER_WORDS = {"hundred": 100, "sau": 100, "thousand": 1000, "hazaar": 1000, "hazar": 1000, "k": 1000}

NUMBER_INCOMPLETE_WORDS = (
    set(ALL_NUMBER_WORDS)
    | set(FRACTION_MODIFIERS)
    | HALF_PREFIXES
    | QUARTER_PLUS_PREFIXES
    | QUARTER_MINUS_PREFIXES
    | {"point"}
)

PREFIX_BUDGET_RE = re.compile(
    r"\b(?:under|below|less\s+than|within|up\s+to|not\s+more\s+than|at\s+most|max|budget)\b"
)
POSTFIX_BUDGET_RE = re.compile(
    r"\b(?:(?:rs|rupees|rupaye)\s+)?(?:tak|se\s+kam|ke\s+andar|andar)\b"
)
CORRECTION_TRIGGER_RE = re.compile(
    r"\b(?:actually|oops|sorry|i\s+meant|i\s+mean|change\s+that\s+to|make\s+that|make\s+it|or\s+rather|no\s+wait|nahi)\b"
)

# Common words that must never be typo-matched to a catalogue value.
TYPO_STOPWORDS = {
    "about", "actually", "after", "again", "below", "bhaiya", "blank", "block",
    "brand", "brother", "budget", "casual", "chahiye", "change", "classic",
    "color", "colour", "cotton", "could", "crown", "dikhao", "eight", "eighteen",
    "eighty", "eleven", "extra", "father", "fellow", "fifteen", "fifty", "flashy",
    "formal", "forty", "friend", "greet", "hazaar", "hundred", "instead", "large",
    "leather", "little", "looking", "maybe", "medium", "milega", "modern", "mother",
    "mujhe", "never", "nineteen", "ninety", "nothing", "number", "office", "paanch",
    "pandrah", "party", "plastic", "please", "pretty", "price", "rather", "really",
    "rupees", "saadhe", "satrah", "seven", "seventeen", "seventy", "short", "should",
    "simple", "sister", "sixteen", "sixty", "small", "sorry", "still", "stylish",
    "summer", "thanks", "their", "there", "thing", "thirteen", "thirty", "thousand",
    "three", "twelve", "twenty", "under", "waist", "walking", "water", "wedding",
    "where", "which", "while", "winter", "within", "wooden", "would",
}

MIN_VALID_PRICE = 50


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


def singularize_category(category):
    """Return morphological singular variants for a catalogue category phrase."""
    variants = set()
    parts = category.split()
    last = parts[-1]
    singulars = set()
    if last.endswith("ies") and len(last) > 3:
        singulars.add(last[:-3] + "y")
        singulars.add(last[:-1])
    elif last.endswith(("sses", "shes", "ches", "xes")) and len(last) > 4:
        singulars.add(last[:-2])
    elif last.endswith("s") and not last.endswith("ss") and len(last) > 2:
        singulars.add(last[:-1])
    for sing in singulars:
        variants.add(" ".join(parts[:-1] + [sing]))
    return variants


def parse_number_words(words):
    """Parse an English or Hindi-English number phrase from the start of `words`.

    Supports compound values like "four thousand five hundred", "twenty five
    hundred", "saadhe teen hazaar", "dhai hazaar", "pandrah sau", "sawa do
    hazaar", "dedh hazaar", and "one point five thousand".
    """
    total = 0.0
    current = 0.0
    consumed = 0
    i = 0
    n = len(words)

    while i < n:
        w = words[i]
        if w in FRACTION_MODIFIERS:
            current += FRACTION_MODIFIERS[w]
            i += 1
            consumed = i
        elif w in HALF_PREFIXES:
            if i + 1 < n and words[i + 1] in ALL_NUMBER_WORDS:
                current += ALL_NUMBER_WORDS[words[i + 1]] + 0.5
                i += 2
                consumed = i
            else:
                break
        elif w in QUARTER_PLUS_PREFIXES:
            if i + 1 < n and words[i + 1] in ALL_NUMBER_WORDS:
                current += ALL_NUMBER_WORDS[words[i + 1]] + 0.25
                i += 2
                consumed = i
            elif i + 1 < n and words[i + 1] in MULTIPLIER_WORDS:
                current += 1.25
                i += 1
                consumed = i
            else:
                break
        elif w in QUARTER_MINUS_PREFIXES:
            if i + 1 < n and words[i + 1] in ALL_NUMBER_WORDS:
                current += max(0.0, ALL_NUMBER_WORDS[words[i + 1]] - 0.25)
                i += 2
                consumed = i
            else:
                break
        elif w in ALL_NUMBER_WORDS:
            current += ALL_NUMBER_WORDS[w]
            i += 1
            consumed = i
        elif w == "point" and consumed > 0 and i + 1 < n and words[i + 1] in ONES and ONES[words[i + 1]] < 10:
            current += ONES[words[i + 1]] / 10.0
            i += 2
            consumed = i
        elif w in MULTIPLIER_WORDS:
            mult = MULTIPLIER_WORDS[w]
            if mult == 100:
                current = max(1.0, current) * 100
            else:
                total += max(1.0, current) * 1000
                current = 0.0
            i += 1
            consumed = i
        elif w == "and" and consumed > 0 and i + 1 < n and (
            words[i + 1] in ALL_NUMBER_WORDS
            or words[i + 1] in FRACTION_MODIFIERS
            or words[i + 1] in HALF_PREFIXES
        ):
            i += 1
        else:
            break

    if not consumed:
        return None, 0
    return int(round(total + current)), consumed


def _parse_leading_amount(clause):
    """Parse an amount from the beginning of a clause (after optional currency)."""
    cleaned = re.sub(r"^\s*(?:rs\.?|inr|rupees|rupaye|about|around|roughly|like|approx\.?)\s+", "", clause.strip())
    # Numeric form first: e.g. "1.5k", "2000", "2.5 thousand"
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(k|thousand|hazaar|hazar|hundred|sau)?\b", cleaned)
    if m:
        num = float(m.group(1))
        unit = m.group(2)
        if unit in ("k", "thousand", "hazaar", "hazar"):
            return int(round(num * 1000)), True
        if unit in ("hundred", "sau"):
            return int(round(num * 100)), True
        return int(round(num)), False
    # Word form (English or Hindi-English)
    word_list = re.findall(r"[a-z]+", cleaned)
    if not word_list:
        return None, False
    val, used = parse_number_words(word_list[:8])
    if used:
        has_mult = any(w in MULTIPLIER_WORDS for w in word_list[:used])
        return val, has_mult
    return None, False


def _parse_trailing_amount(clause):
    """Parse an amount immediately preceding a Hindi postfix marker like `tak`."""
    cleaned = re.sub(r"\s*(?:rs\.?|rupees|rupaye)\s*$", "", clause.strip())
    # Trailing numeric form: "2000", "1.5k", "1700"
    m = re.search(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*(k)?$", cleaned)
    if m:
        num = float(m.group(1))
        return (int(round(num * 1000)), True) if m.group(2) else (int(round(num)), False)
    # Trailing word number phrase (scan the last up to 6 words for longest suffix parse)
    word_list = re.findall(r"[a-z]+", cleaned)
    for start in range(max(0, len(word_list) - 6), len(word_list)):
        sub = word_list[start:]
        val, used = parse_number_words(sub)
        if used == len(sub) and val is not None:
            has_mult = any(w in MULTIPLIER_WORDS for w in sub)
            return val, has_mult
    return None, False


def parse_amount(text):
    """Return `(value, end_pos)` for the latest valid budget amount in `text`.

    Preserves sentence/clause boundaries (e.g. "four thousand five hundred. one
    more thing") while keeping abbreviations ("Rs.") and decimals ("1.5k") intact.
    """
    # Normalize ₹, "Rs.", "approx.", and thousands commas inside numbers ("2,000" -> "2000")
    s = text.lower().replace("₹", " rs ")
    s = re.sub(r"\b(rs|approx)\.", r"\1 ", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    clause_sep = r"(?<!\d)\.(?!\d)|[,;?!]"

    candidates = []  # list of (end_pos, value)

    # 1. Prefix budget markers: "under 2000", "up to four thousand five hundred"
    for m in PREFIX_BUDGET_RE.finditer(s):
        rest = s[m.end():]
        clause = re.split(clause_sep, rest, maxsplit=1)[0]
        val, _ = _parse_leading_amount(clause)
        if val is not None and val >= MIN_VALID_PRICE:
            candidates.append((m.end() + len(clause.rstrip()), val))

    # 2. Postfix Hindi budget markers: "2000 tak", "pandrah sau se kam", "saadhe teen hazaar tak"
    for m in POSTFIX_BUDGET_RE.finditer(s):
        before = s[:m.start()]
        clause = re.split(clause_sep, before)[-1]
        val, _ = _parse_trailing_amount(clause)
        if val is not None and val >= MIN_VALID_PRICE:
            candidates.append((m.end(), val))

    # 3. Bare "<num>k" amounts anywhere (e.g. "1.5k", "2k")
    for m in re.finditer(r"(?<![a-z0-9])(\d+(?:\.\d+)?)\s*k(?![a-z])", s):
        val = int(round(float(m.group(1)) * 1000))
        if val >= MIN_VALID_PRICE:
            candidates.append((m.end(), val))

    # 4. Standalone Hindi/English hundred/thousand price phrases without marker
    for m in re.finditer(r"\b(?:sau|hazaar|hazar)\b", s):
        before = s[:m.end()]
        clause = re.split(clause_sep, before)[-1]
        val, has_mult = _parse_trailing_amount(clause)
        if val is not None and has_mult and val >= MIN_VALID_PRICE:
            candidates.append((m.end(), val))

    # 5. Budget correction without repeating "under/below":
    #    e.g. "under 2000, actually make that 3000" -> requires prior budget & >= 100
    if candidates:
        first_budget_pos = min(pos for pos, _ in candidates)
        for m in CORRECTION_TRIGGER_RE.finditer(s):
            if m.start() < first_budget_pos:
                continue
            rest = s[m.end():]
            clause = re.split(clause_sep, rest, maxsplit=1)[0]
            val, has_mult = _parse_leading_amount(clause)
            if val is not None and (val >= 100 or has_mult):
                candidates.append((m.end() + len(clause.rstrip()), val))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


class Agent:
    SEARCH_K = 10
    CORRECTION_WINDOW = 4
    STABLE_WORDS = 1   # post-filter non-correction words a unique candidate must survive
    PENDING_WORDS = {
        "size", "uk", "waist", "under", "below", "less", "than", "within", "up", "to",
        "max", "budget", "not", "more", "in", "rs", "no", "or", "and", "hundred", "thousand",
        "sau", "hazaar", "hazar", "point", "matlab", "nahi",
        # First words of correction / hesitation phrases: wait to see how they end
        "i", "make", "change", "oops", "sorry", "wait", "actually", "instead", "rather",
        "um", "uh",
    }

    def __init__(self, tools):
        self.tools = tools
        self.catalogue = load_catalogue()
        self.vocab = {
            field: sorted({str(row[field]).lower() for row in self.catalogue if row[field]},
                          key=len, reverse=True)
            for field in ("category", "colour", "brand", "size")
        }
        self.sized_categories = {
            str(row["category"]).lower() for row in self.catalogue if row["size"]
        }
        self.category_aliases = {k: v for k, v in CATEGORY_ALIASES.items()
                                 if v in self.vocab["category"]}
        for category in self.vocab["category"]:
            for variant in singularize_category(category):
                self.category_aliases.setdefault(variant, category)

        self.colour_aliases = {k: v for k, v in COLOUR_ALIASES.items()
                               if v in self.vocab["colour"]}
        self.size_aliases = {k: v for k, v in SIZE_ALIASES.items()
                             if v.lower() in self.vocab["size"]}

        # Precompute normalized lookup tables for fast, exact matching
        self._field_lookup = {
            "category": self._build_lookup(self.vocab["category"], self.category_aliases),
            "colour": self._build_lookup(self.vocab["colour"], self.colour_aliases),
            "brand": self._build_lookup(self.vocab["brand"], {}),
        }
        self._exact_tokens = (
            set(self.vocab["category"])
            | set(self.vocab["colour"])
            | set(self.vocab["brand"])
            | set(self.vocab["size"])
            | set(self.category_aliases)
            | set(self.colour_aliases)
            | set(self.size_aliases)
            | set(ALL_NUMBER_WORDS)
            | TYPO_STOPWORDS
        )
        self.start(None)

    @staticmethod
    def _build_lookup(values, aliases):
        entries = []
        seen = set()
        for raw, canonical in [(v, v) for v in values] + list(aliases.items()):
            norm = re.sub(r"[^a-z0-9 ]", " ", raw.lower()).strip()
            norm = re.sub(r"\s+", " ", norm)
            if norm and (norm, canonical) not in seen:
                seen.add((norm, canonical))
                entries.append((norm, canonical))
        entries.sort(key=lambda item: len(item[0]), reverse=True)
        return entries

    def start(self, request_id):
        self.request_id = request_id
        self.words = []
        self.text = ""
        self.filters = {field: None for field in FIELD_ORDER}
        self.filter_spans = {}
        self.rejected = defaultdict(set)
        self.search_cache = {}   # key -> (filters_dict, hits, is_complete)
        self.candidates = []
        self.current_commit = None
        self.stable = 0
        self.stable_id = None

    def _clean_text(self, text):
        """Lowercase, normalize hyphens/apostrophes/currency, strip fillers, keep spacing."""
        s = text.lower().replace("₹", " rs ").replace("-", " ").replace("'", "")
        for filler in HINDI_FILLERS:
            s = re.sub(rf"\b{re.escape(filler)}\b", " ", s)
        s = re.sub(r"[^a-z0-9 ]", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def _find_value(self, clean_text, field):
        """Return `(value, end_pos)` for the last mentioned value of `field`, with safe typo fallback."""
        found = []
        for pattern, canonical in self._field_lookup[field]:
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(pattern)}(?![a-z0-9])", clean_text):
                found.append((match.end(), len(pattern), canonical))

        # Check for typo matches when no exact match exists, or after the latest
        # correction trigger (so a typoed correction can override an earlier value).
        last_exact_end = max((item[0] for item in found), default=-1)
        last_corr_end = max((m.end() for m in CORRECTION_TRIGGER_RE.finditer(clean_text)), default=-1)
        if not found or last_corr_end > last_exact_end:
            search_start = last_corr_end if found else 0
            typo_match = self._find_typo(clean_text, field, start_pos=search_start)
            if typo_match is not None:
                found.append(typo_match)

        if not found:
            return None, -1
        best = max(found)
        return best[2], best[0]

    def _find_typo(self, clean_text, field, start_pos=0):
        """Safely match a single typoed token against single-word vocabulary entries."""
        lookup = [(norm, canon) for norm, canon in self._field_lookup[field]
                  if " " not in norm and len(norm) >= 5]
        if not lookup:
            return None
        best_found = None
        for m in re.finditer(r"[a-z]+", clean_text[start_pos:]):
            tok = m.group(0)
            if len(tok) < 5 or tok in self._exact_tokens:
                continue
            max_dist = 2 if (field == "brand" and len(tok) >= 7) else 1
            best_dist = max_dist + 1
            best_canon = set()
            for norm, canon in lookup:
                if abs(len(tok) - len(norm)) > max_dist:
                    continue
                if max_dist == 1 and len(tok) == 5 and tok[0] != norm[0]:
                    continue
                dist = edit_distance(tok, norm)
                if dist < best_dist:
                    best_dist = dist
                    best_canon = {canon}
                elif dist == best_dist:
                    best_canon.add(canon)
            if best_dist <= max_dist and len(best_canon) == 1:
                canon = next(iter(best_canon))
                best_found = (start_pos + m.end(), len(tok), canon)
        return best_found

    def _resolve_size_token(self, raw_token):
        """Map a single English/Hindi number or size code to canonical catalogue size."""
        low = raw_token.lower()
        if low in ALL_NUMBER_WORDS:
            low = str(ALL_NUMBER_WORDS[low])
        if low == "2xl":
            low = "xxl"
        if low in self.vocab["size"]:
            return low.upper()
        return None

    def _find_size(self, clean_text):
        """Find the last mentioned valid size across English & Hindi-English forms."""
        found = []

        # 1. Explicit size aliases ("extra small", "medium", "double xl", etc.)
        for alias, canonical in self.size_aliases.items():
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", clean_text):
                found.append((match.end(), len(alias), canonical))

        # 2. Unambiguous multi-letter size tokens ("xs", "xl", "xxl", "2xl")
        for match in re.finditer(r"(?<![a-z0-9])(xxl|2xl|xl|xs)(?![a-z0-9])", clean_text):
            canonical = "XXL" if match.group(1) == "2xl" else match.group(1).upper()
            found.append((match.end(), len(match.group(1)), canonical))

        # 3. Postfix markers: "M size", "das number", "8 UK", "30 waist"
        for match in re.finditer(r"(?<![a-z0-9])([a-z0-9]+)\s+(?:size|number|uk|waist)\b", clean_text):
            val = self._resolve_size_token(match.group(1))
            if val is not None:
                found.append((match.end(), len(match.group(0)), val))

        # 4. Prefix markers: "size 9", "size nine", "size nau", "UK 8", "waist 32"
        for match in re.finditer(r"\b(?:size|uk|waist)\s+(?:(?:uk|size)\s+)?([a-z0-9]+)\b", clean_text):
            val = self._resolve_size_token(match.group(1))
            if val is not None:
                found.append((match.end(), len(match.group(0)), val))

        # 5. Correction-retargeted size: "size 8, sorry 9", "size M, make that L"
        first_size_pos = min((pos for pos, _, _ in found), default=None)
        if first_size_pos is not None:
            for match in re.finditer(
                r"\b(?:actually|oops|sorry|i\s+meant|i\s+mean|change\s+that\s+to|make\s+that|make\s+it|or\s+rather|no\s+wait|nahi)\s+(?:in\s+|size\s+|uk\s+|waist\s+)?([a-z0-9]+)\b",
                clean_text,
            ):
                if match.start() < first_size_pos:
                    continue
                val = self._resolve_size_token(match.group(1))
                if val is not None:
                    found.append((match.end(), len(match.group(1)), val))

        if not found:
            return None, -1
        best = max(found)
        return best[2], best[0]

    def _parse_filters(self, raw_text):
        clean = self._clean_text(raw_text)
        result = {}
        spans = {}
        for field in ("category", "colour", "brand"):
            value, end_pos = self._find_value(clean, field)
            if value:
                result[field] = value
                spans[field] = (value, end_pos)
        size, size_end = self._find_size(clean)
        if size:
            result["size"] = size
            spans["size"] = (size, size_end)
        amount = parse_amount(raw_text)
        if amount is not None:
            result["max_price"] = amount
            spans["max_price"] = (amount, len(clean))
        return clean, result, spans

    def _is_correction(self, clean_text):
        return any(
            re.search(rf"(?<![a-z0-9]){re.escape(marker)}(?![a-z0-9])", clean_text)
            for marker in CORRECTION_MARKERS
        )

    def _apply_filters(self, parsed, clean_text):
        correction = self._is_correction(clean_text)
        for field, value in parsed.items():
            prev = self.filters.get(field)
            if correction and prev is not None and prev != value:
                self.rejected[field].add(prev)
            self.filters[field] = value

    def _active_filters(self):
        return {k: v for k, v in self.filters.items() if v is not None}

    @staticmethod
    def _filter_key(filters):
        return tuple(sorted(filters.items()))

    @staticmethod
    def _matches_filters(product, filters):
        for field in ("category", "colour", "size", "brand"):
            value = filters.get(field)
            if value is not None and str(product[field]).lower() != str(value).lower():
                return False
        if filters.get("max_price") is not None and product["price"] > filters["max_price"]:
            return False
        return True

    @staticmethod
    def _is_narrower(narrow, broad):
        """Return True if every constraint in `broad` is satisfied or tightened by `narrow`."""
        for field in ("category", "colour", "size", "brand"):
            if field in broad:
                if narrow.get(field) != broad[field]:
                    return False
        if "max_price" in broad:
            if "max_price" not in narrow or narrow["max_price"] > broad["max_price"]:
                return False
        return True

    def _lookup_cached(self, filters):
        """Reuse exact cache hits or filter a previously returned non-truncated (< k) pool."""
        key = self._filter_key(filters)
        if key in self.search_cache:
            return self.search_cache[key][1]
        for _, (cached_filters, cached_hits, is_complete) in self.search_cache.items():
            if is_complete and self._is_narrower(filters, cached_filters):
                return [p for p in cached_hits if self._matches_filters(p, filters)]
        return None

    def _counted_search(self, filters, query=None):
        """Execute a bounded counted search (`k=SEARCH_K`) and cache completeness."""
        key = self._filter_key(filters)
        if key in self.search_cache:
            return self.search_cache[key][1]
        if query is None:
            query = " ".join(str(filters[f]) for f in ("category", "colour", "brand", "size")
                             if f in filters)
        hits = self.tools.search(query=query, filters=filters, k=self.SEARCH_K)
        is_complete = len(hits) < self.SEARCH_K
        self.search_cache[key] = (dict(filters), hits, is_complete)
        return hits

    def _min_filters_for_commit(self):
        cat = self.filters.get("category")
        if cat is not None and cat not in self.sized_categories:
            return 3
        return 4

    def _should_search_now(self, filters, clean_text):
        """Avoid wasteful searches before enough constraints have arrived."""
        if not filters:
            return False
        words = clean_text.split()
        last = words[-1] if words else ""
        # Don't fire a remote search mid-phrase (e.g. "under four" before "thousand")
        if last in self.PENDING_WORDS or last in NUMBER_INCOMPLETE_WORDS:
            return False
        cat = filters.get("category")
        if cat is None:
            return len(filters) >= 3
        if cat not in self.sized_categories:
            return len(filters) >= 2
        return len(filters) >= 3

    def _search(self, clean_text="", final=False):
        filters = self._active_filters()
        if not filters:
            self.candidates = []
            return self.candidates

        cached = self._lookup_cached(filters)
        if cached is not None:
            self.candidates = cached
            return self.candidates

        if not final and not self._should_search_now(filters, clean_text):
            self.candidates = []
            return self.candidates

        self.candidates = self._counted_search(filters)
        return self.candidates

    def _score(self, product):
        score = 0.0
        for field in ("category", "colour", "size", "brand"):
            value = self.filters.get(field)
            if value is not None and str(product[field]).lower() == str(value).lower():
                score += 5.0
        if self.filters.get("max_price") is not None:
            if product["price"] <= self.filters["max_price"]:
                score += 3.0
            else:
                return -1e9
        query_words = set(tokens(self.text))
        product_words = set(tokens(" ".join(
            str(product[k]) for k in ("title", "brand", "category", "colour", "size", "description")
        )))
        score += 0.25 * len(query_words & product_words)
        return score

    def _ranked(self):
        ranked = [(self._score(product), product) for product in self.candidates]
        ranked.sort(key=lambda item: (item[0], -int(item[1]["price"])), reverse=True)
        return ranked

    def _safe_to_commit(self, clean_text):
        """Commit only when the words so far leave exactly one product, nothing
        suggests a correction is in progress, and no filter phrase is half-said."""
        if len(self.candidates) != 1:
            return False
        active = self._active_filters()
        if len(active) < self._min_filters_for_commit():
            return False
        cat = active.get("category")
        if cat in self.sized_categories and active.get("size") is None:
            return False
        words = clean_text.split()
        recent = " ".join(words[-self.CORRECTION_WINDOW:])
        if self._is_correction(recent):
            return False
        last = words[-1] if words else ""
        if last in self.PENDING_WORDS or last in NUMBER_INCOMPLETE_WORDS:
            return False
        # Small bare numbers (< 100 without "k") could still be followed by
        # "hundred", "thousand", "uk", or "waist". Complete prices (>= 100 or "k") are fine.
        if re.fullmatch(r"\d{1,2}", last):
            return False
        return True

    def observe(self, word):
        self.words.append(str(word))
        self.text = " ".join(self.words)
        clean, parsed, spans = self._parse_filters(self.text)
        prev_spans = dict(self.filter_spans)
        # Only track filter-span end positions for lexical fields (category/colour/brand/size)
        # plus value changes for max_price, so a multi-word filter completing
        # ("navy" -> "navy blue") does not count as a post-filter stability word.
        span_changed = any(
            spans.get(f) != prev_spans.get(f) for f in ("category", "colour", "brand", "size")
        ) or parsed.get("max_price") != self.filters.get("max_price")
        self._apply_filters(parsed, clean)
        self.filter_spans = spans
        candidates = self._search(clean_text=clean, final=False)
        filters = dict(self.filters)

        safe = self._safe_to_commit(clean)
        top = candidates[0]["product_id"] if safe else None
        if not safe:
            self.stable = 0
        elif top != self.stable_id or span_changed:
            self.stable = 0
        else:
            self.stable += 1
        self.stable_id = top

        if self.current_commit is None and safe and self.stable >= self.STABLE_WORDS:
            self.current_commit = candidates[0]["product_id"]
            return {"commit": self.current_commit, "filters": filters, "confidence": 0.95}

        confidence = 0.0 if not candidates else min(0.9, 1.0 / len(candidates))
        return {"filters": filters, "confidence": confidence}

    def finish(self):
        self.text = " ".join(self.words)
        clean, parsed, spans = self._parse_filters(self.text)
        self._apply_filters(parsed, clean)
        self.filter_spans = spans
        self._search(clean_text=clean, final=True)

        # If strict filters returned no hits (e.g. a misparsed constraint or missing
        # category), relax one filter at a time rather than returning None.
        if not self.candidates:
            relaxed = self._active_filters()
            for drop in ("max_price", "size", "brand", "colour", "category"):
                if drop in relaxed:
                    relaxed.pop(drop)
                    hits = self._lookup_cached(relaxed)
                    if hits is None:
                        hits = self._counted_search(relaxed, query=clean)
                    if hits:
                        self.candidates = hits
                        break
            if not self.candidates and clean:
                self.candidates = self._counted_search({}, query=clean)

        ranked = self._ranked()
        if ranked and ranked[0][0] >= 0:
            return ranked[0][1]["product_id"]
        return self.candidates[0]["product_id"] if self.candidates else None
