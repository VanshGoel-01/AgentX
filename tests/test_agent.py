"""Unit tests for the AgentX anticipatory shopping agent (standard library only)."""

import unittest

from agent import Agent, parse_amount, parse_number_words, singularize_category
from evaluate import Tools
from search import search as raw_search


class RecordingTools(Tools):
    """Test helper that records every counted search call and its `k`."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def search(self, query="", filters=None, k=10):
        self.calls.append((query, dict(filters or {}), k))
        return super().search(query=query, filters=filters, k=k)


class TestNumberAndAmountParsing(unittest.TestCase):
    def test_english_number_words(self):
        self.assertEqual(parse_number_words(["four", "thousand", "five", "hundred"])[0], 4500)
        self.assertEqual(parse_number_words(["twenty", "five", "hundred"])[0], 2500)
        self.assertEqual(parse_number_words(["two", "thousand", "and", "five", "hundred"])[0], 2500)
        self.assertEqual(parse_number_words(["one", "point", "five", "thousand"])[0], 1500)

    def test_compositional_hindi_numbers(self):
        self.assertEqual(parse_number_words(["pandrah", "sau"])[0], 1500)
        self.assertEqual(parse_number_words(["satrah", "sau"])[0], 1700)
        self.assertEqual(parse_number_words(["dhai", "hazaar"])[0], 2500)
        self.assertEqual(parse_number_words(["dedh", "hazaar"])[0], 1500)
        self.assertEqual(parse_number_words(["saadhe", "teen", "hazaar"])[0], 3500)
        self.assertEqual(parse_number_words(["saadhe", "chaar", "hazaar"])[0], 4500)
        self.assertEqual(parse_number_words(["sawa", "do", "hazaar"])[0], 2250)
        self.assertEqual(parse_number_words(["paune", "do", "hazaar"])[0], 1750)
        self.assertEqual(parse_number_words(["do", "hazaar", "paanch", "sau"])[0], 2500)

    def test_amount_formats_and_currency(self):
        self.assertEqual(parse_amount("below Rs. 3000 for the gym"), 3000)
        self.assertEqual(parse_amount("up to ₹2,500"), 2500)
        self.assertEqual(parse_amount("not more than 0.4k thank you"), 400)
        self.assertEqual(parse_amount("max 1.5k"), 1500)
        self.assertEqual(parse_amount("2000 tak chahiye"), 2000)
        self.assertEqual(parse_amount("teen hazaar ke andar dikhao"), 3000)
        self.assertEqual(parse_amount("saadhe chaar hazaar se kam"), 4500)

    def test_sentence_boundary_does_not_bleed(self):
        text = "black running sneakers up to four thousand five hundred. one more thing, size 8 UK"
        self.assertEqual(parse_amount(text), 4500)

    def test_budget_corrections_last_wins(self):
        self.assertEqual(parse_amount("under 2000, actually make that under 3000"), 3000)
        self.assertEqual(parse_amount("budget 1500, sorry make it 2500"), 2500)
        self.assertEqual(parse_amount("under 2000, size 8, sorry 9"), 2000)

    def test_incomplete_budget_ignored(self):
        self.assertIsNone(parse_amount("under four"))
        self.assertIsNone(parse_amount("size 9 black shoes"))


class TestFilterExtraction(unittest.TestCase):
    def setUp(self):
        self.tools = RecordingTools()
        self.agent = Agent(self.tools)

    def _parse(self, text):
        _, parsed, _ = self.agent._parse_filters(text)
        return parsed

    def test_singular_plural_categories(self):
        self.assertIn("backpack", singularize_category("backpacks"))
        self.assertIn("hoodie", singularize_category("hoodies"))
        self.assertIn("dress", singularize_category("dresses"))
        self.assertIn("watch", singularize_category("watches"))
        self.assertEqual(self._parse("Carrafel navy blue backpack max 2000")["category"], "backpacks")
        self.assertEqual(self._parse("black hoodie size M")["category"], "hoodies")

    def test_waist_uk_and_hindi_sizes(self):
        self.assertEqual(self._parse("navy denims Tanaro 30 waist")["size"], "30")
        self.assertEqual(self._parse("jeans waist size 34")["size"], "34")
        self.assertEqual(self._parse("running shoes 8 UK")["size"], "8")
        self.assertEqual(self._parse("running shoes UK 9")["size"], "9")
        self.assertEqual(self._parse("joota aath number")["size"], "8")
        self.assertEqual(self._parse("shoes das number")["size"], "10")
        self.assertEqual(self._parse("shirt double xl")["size"], "XXL")

    def test_hindi_and_variant_colours(self):
        self.assertEqual(self._parse("Wavlo wristwatch in golden")["colour"], "gold")
        self.assertEqual(self._parse("safed shirt chahiye")["colour"], "white")
        self.assertEqual(self._parse("hara jacket dikhao")["colour"], "green")
        self.assertEqual(self._parse("peela kurta")["colour"], "yellow")
        self.assertEqual(self._parse("kaala backpack")["colour"], "black")

    def test_corrections_and_double_corrections(self):
        parsed = self._parse("white shirt, actually black, wait no, white")
        self.assertEqual(parsed["colour"], "white")
        parsed = self._parse("Northweft, or rather Tanaro black jeans 32 waist")
        self.assertEqual(parsed["brand"], "tanaro")
        self.assertEqual(parsed["size"], "32")
        parsed = self._parse("size M, no, change that to XL")
        self.assertEqual(parsed["size"], "XL")

    def test_typo_tolerance_and_no_false_positives(self):
        self.assertEqual(self._parse("Urbanix black hoodie size M")["brand"], "urbanyx")
        self.assertEqual(self._parse("Pacebo sneekers maron size 9")["brand"], "pacevo")
        self.assertEqual(self._parse("Pacebo sneekers maron size 9")["category"], "sneakers")
        self.assertEqual(self._parse("Pacebo sneekers maron size 9")["colour"], "maroon")
        # Stopwords like "while", "blank", "crown" must not trigger colour typos
        self.assertNotIn("colour", self._parse("looking while blank crown"))


class TestAgentLifecycleAndSearch(unittest.TestCase):
    def setUp(self):
        self.tools = RecordingTools()
        self.agent = Agent(self.tools)

    def _run_words(self, text, req_id="test-1"):
        self.tools.searches = 0
        self.tools.calls.clear()
        self.agent.start(req_id)
        commits = []
        words = text.split()
        for t, w in enumerate(words, 1):
            out = self.agent.observe(w)
            if out and out.get("commit"):
                commits.append((t, out["commit"]))
        final = self.agent.finish()
        return commits, final

    def test_bounded_k_and_subset_caching(self):
        text = "looking for black Pacevo running shoes size nine under four thousand please"
        commits, final = self._run_words(text)
        self.assertIsNotNone(final)
        self.assertTrue(all(k <= Agent.SEARCH_K for _, _, k in self.tools.calls))
        # Narrowing an already non-truncated search should not waste searches
        self.assertLessEqual(self.tools.searches, 2)
        self.assertTrue(len(commits) <= 1)

    def test_no_wrong_commit_on_late_correction_after_multiword_colour(self):
        text = "hi, I want UK 9 Strydo sandals in navy blue, up to 1,500, actually, make it Urbanyx"
        commits, final = self._run_words(text)
        expected = raw_search(
            "", {"category": "sandals", "brand": "Urbanyx", "colour": "navy", "size": "9", "max_price": 1500}, k=1
        )[0]["product_id"]
        self.assertEqual(final, expected)
        for _, cid in commits:
            self.assertEqual(cid, expected)

    def test_fallback_when_category_missing(self):
        # Even without an explicit category word, finish() should still search & return a valid product
        _, final = self._run_words("Carrafel navy under 2000")
        self.assertIsNotNone(final)

    def test_state_resets_cleanly_between_requests(self):
        self._run_words("black Pacevo running shoes size 9 under 4000", "req-1")
        self.agent.start("req-2")
        self.assertEqual(self.agent.words, [])
        self.assertEqual(self.agent.search_cache, {})
        self.assertIsNone(self.agent.current_commit)
        self.assertTrue(all(v is None for v in self.agent.filters.values()))


if __name__ == "__main__":
    unittest.main()
