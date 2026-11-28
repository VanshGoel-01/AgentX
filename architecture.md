# AgentX Anticipatory Commerce

## Architecture and implementation plan

Status: planning document  
Challenge: Techfest 2026-27, AgentX Challenge 1

## 1. Purpose

This project builds the shopping agent required by the supplied PDF and starter ZIP. A request arrives one word at a time. The agent predicts the shopper's filters, searches the supplied catalogue early, handles corrections and late constraints, and commits to the correct product only when it is safe.

The design is catalogue-driven, offline-capable, explainable, and compatible with the provided evaluator. Its purpose is to improve the official score, not to build an unnecessarily large shopping platform.

## 2. Requirements and source of truth

The PDF requires:

- incremental filter prediction for category, colour, size, budget, and brand;
- early searches;
- confidence-based `commit` or `wait` behaviour;
- correction handling such as `black, no wait, white`;
- late constraint handling;
- text-only operation;
- optional Hindi-English and voice stretch goals;
- accuracy at least equal to the baseline;
- minimal wrong commits and wasted searches.

The ZIP defines the actual runtime contract. `evaluate.py` is the practical source of truth for local scoring. `README.md` defines the agent interface and states that the hidden set contains different requests and wording over the same supplied catalogue.

The solution must not read `dev.jsonl` or hidden answers at runtime.

The current development set uses `max_price` constraints and does not use `min_price`. Keep `min_price` for evaluator-compatible state, but prioritise accurate maximum-budget parsing.

## 3. Supplied data and scope

The catalogue contains 1,074 rows with:

```text
product_id, title, brand, category, colour, size, price, description
```

It covers multiple categories, including running shoes, sneakers, sandals, clothing, backpacks, caps, headphones, watches, and wallets. The agent must work generically across this supplied catalogue. It is not required to support new domains such as mobile phones unless the organisers provide a changed catalogue.

The hidden test is expected to vary request wording, word order, aliases, corrections, late constraints, and code-mixed language—not replace the catalogue with arbitrary external products.

## 4. Goals and non-goals

### Goals

1. Maximise final product accuracy.
2. Reach zero or near-zero wrong commits.
3. Commit the correct product as early as safely possible.
4. Handle natural language variation, prices, sizes, corrections, aliases, and Hindi-English requests.
5. Keep search count, latency, cost, and implementation complexity low.
6. Produce an explainable design suitable for the code walkthrough and jury Q&A.

### Non-goals

The initial solution does not need a frontend, database, user accounts, personalisation, voice, image search, cloud deployment, vector database, hosted LLM, paid API, or Challenge 2 functionality. These can only be added after explicit approval and evidence that they improve a required metric.

## 5. Technology stack and cost policy

### Required stack

```text
Python 3.9+
Python standard library
catalogue.csv
search.py
evaluate.py
JSONL development data
```

The first implementation requires no paid service, API key, hosting, database, subscription, or external model.

### Optional technologies

Only if experiments show a direct benefit:

- scikit-learn for calibration or classical models;
- LightGBM for LambdaMART ranking;
- a local embedding model for semantic retrieval.

Any optional dependency must document installation, licence, disk/runtime cost, offline fallback, and measured benefit. The core submission must remain runnable without paid services.

## 6. High-level architecture

```text
evaluate.py sends one word
          ↓
Agent lifecycle: start / observe / finish
          ↓
Request state manager
          ↓
Text normalisation and constraint extraction
          ↓
Counted catalogue search and cache
          ↓
Hard-filter validation and candidate ranking
          ↓
Confidence, ambiguity, and stability gate
          ↓
Early commit or wait
          ↓
Final full-request validation in finish()
```

The key distinction is:

```text
search early, commit selectively, answer finally
```

## 7. Required agent contract

```python
class Agent:
    def __init__(self, tools):
        self.tools = tools

    def start(self, request_id):
        pass

    def observe(self, word):
        pass

    def finish(self):
        pass
```

### `__init__`

Load process-level information only:

- catalogue-derived vocabularies;
- product indexes;
- alias tables;
- normalisation rules;
- optional pre-trained local configuration;
- search cache structures.

### `start(request_id)`

Reset all request-specific state. State must never leak between requests.

### `observe(word)`

Append the word, update the current interpretation, search if the state changed materially, rank candidates, and either return `None` or a commit dictionary.

### `finish()`

Parse the complete request again, validate every final constraint, search if necessary, rank valid candidates, and return the best final product ID. Even if no early commit was safe, `finish()` must still attempt the best final answer required by the evaluator.

## 8. Request state

```python
{
    "request_id": "...",
    "raw_words": [],
    "normalised_text": "",
    "filters": {
        "category": None,
        "colour": None,
        "size": None,
        "brand": None,
        "min_price": None,
        "max_price": None
    },
    "filter_evidence": {},
    "corrections": [],
    "rejected_values": {},
    "candidates": [],
    "last_search_key": None,
    "current_commit": None,
    "diagnostics": []
}
```

Each detected value should retain its source, raw text, word position, and confidence. This makes errors explainable and prevents an old value from silently surviving a correction.

## 9. Text normalisation and aliases

Text normalisation is a major quality area because users may use words not found literally in the catalogue.

### Pipeline

```text
raw text
→ lowercase, spacing, punctuation, hyphen cleanup
→ longest phrase detection
→ price and number parsing
→ size parsing
→ correction detection
→ catalogue-aware aliases
→ typo/character similarity
→ Hindi-English commerce vocabulary
→ canonical filters plus soft ranking features
```

### Dynamic catalogue knowledge

Read canonical brands, categories, colours, sizes, titles, and descriptions from `catalogue.csv`. This is allowed and avoids hardcoding product answers.

### Alias sources

Aliases may come from:

- common commerce language;
- variations seen in `dev.jsonl` during offline analysis;
- reviewed category mappings;
- spelling correction;
- Hindi-English vocabulary.

Examples:

```text
joggers → track pants
trackpants → track pants
runners → running shoes
jogging shoes → running shoes
running sneakers → running shoes
casual shoes → sneakers
casual sneakers → sneakers
floaters → sandals
slides → sandals
rucksack → backpacks
bag pack → backpacks
tee/tshirt → t-shirts
denims → jeans
hoodie → hoodies
hooded sweatshirt → hoodies
kurta → kurtas
shirt → shirts
jacket → jackets
headset → headphones
wrist watch → watches
gray → grey
navy blue → navy
```

Every hard alias must resolve to a value present in the catalogue. Ambiguous expressions such as `party wear` should be soft ranking signals, not automatic hard filters.

Aliases are language normalisation, not product-answer lookup. They may be prepared offline from reviewed commerce vocabulary and development examples, but runtime code must not use development targets or request-to-product mappings.

### Hindi-English commerce vocabulary

The first normaliser should support concrete forms observed in development data:

```text
kaala / kaale → black
laal → red
gulabi → pink
bhura → brown
neela → blue

ek → one
das → ten
pandrah sau → 1500
satrah sau → 1700
dhai hazaar → 2500
saadhe teen hazaar → 3500
paanch hazaar → 5000

mujhe, chahiye, dikhao, milega, bhaiya, mere liye,
kya aapke paas → conversational filler
matlab → correction/"I mean"
nahi → correction/negation
```

Conversational terms must not become filters. Hindi number phrases must be parsed into numeric values before budget extraction. `matlab` and `nahi` require nearby context; they are not unconditional corrections.

### Prices and sizes

Support forms such as:

```text
2000, 2,000, ₹2000, Rs 2000, 2k, 1.5k
two thousand, seventeen hundred
under, below, within, up to, not more than
small, medium, large, extra small, extra large, double XL, 2XL
size nine, UK 9, waist 32
```

### Corrections

Corrections replace old state:

```text
black → white
size M → XL
Pacevo → Urbanyx
shirt → dress
```

The old value is recorded as rejected evidence and stale candidates are invalidated.

Recognised correction triggers include:

```text
oops, sorry, no wait, make that, change that to,
I meant, actually, no no, wait, matlab, nahi
```

The trigger alone is not enough: the parser must identify which nearby field is being corrected and replace only that field.

## 10. Retrieval and search budget

All searches must use the evaluator-provided tools so they are counted.

Search when:

- a meaningful official filter is completed;
- a correction changes a filter;
- a price expression is completed;
- a phrase changes the category interpretation;
- `finish()` needs final validation.

Do not search again when the normalised search state has not changed.

Use a cache key based on:

```text
normalised query, category, colour, size, brand, min_price, max_price
```

Corrections invalidate affected keys. The system may search internally many times, but it must measure the trade-off because searches beyond the first are penalised.

### Query construction

Do not pass the entire conversational request because greetings and filler add noise. Construct the counted search query from extracted canonical product values:

```python
query = " ".join(
    value for value in [category, colour, brand, size]
    if value is not None
)
filters = {
    key: value
    for key, value in extracted_filters.items()
    if value is not None
}
results = tools.search(query=query, filters=filters, k=10)
```

Retain the original and normalised text for diagnostics and local ranking, but use canonical terms plus explicit filters for the counted catalogue search.

### Strict, diagnostic, and provisional retrieval

Use three distinct behaviours:

```text
strict retrieval:
    all known hard constraints must match

diagnostic retrieval:
    investigate why strict retrieval returned no result

provisional retrieval:
    retain uncertain candidates for ranking, but do not treat them as valid final answers
```

Progressive relaxation may diagnose an empty result or maintain provisional candidates, but it must never bypass a final user constraint. If the completed request says size 9, a size-8 product cannot be returned as the final answer merely because it is similar.

## 11. Candidate filtering and ranking

### Hard constraints

Trusted official fields are hard constraints:

```text
category, colour, size, brand, min_price, max_price
```

A product violating a hard constraint must not be selected as the final answer.

### Ranking evidence

Rank valid candidates using:

- exact field matches;
- title overlap;
- phrase match;
- description overlap;
- alias match;
- character similarity;
- price compatibility;
- query-term coverage;
- candidate uniqueness;
- top-vs-second score gap.

Start with a transparent weighted ranker. Add BM25-style lexical scoring, a learned ranker, or semantic retrieval only if controlled experiments show improvement.

Semantic or description similarity must never override a hard constraint.

## 12. Optional measured upgrades

The initial implementation is standard-library deterministic parsing, normalisation, strict filtering, transparent ranking, and safe commitment. This is the priority because the baseline's main weaknesses are parsing and normalisation.

Only after that system is measured should we test, one at a time:

1. character n-grams and typo tolerance;
2. BM25-style lexical ranking;
3. confidence calibration;
4. prefix-level learned reranking;
5. local semantic retrieval only if necessary.

For learned ranking, create prefix-level examples offline from development requests, but split by complete request to prevent leakage. Possible models are logistic regression, a standard-library pairwise ranker, or LightGBM LambdaMART if approved.

No advanced algorithm is part of the initial implementation. It is kept only if it improves held-out accuracy, wrong-commit rate, earliness, robustness, or search efficiency.

## 13. Commit policy

The agent should commit only when:

- the product satisfies current hard constraints;
- the top candidate has a strong score;
- the top-vs-second margin is sufficiently large;
- the candidate is stable under current information;
- no correction is unresolved;
- confidence is above the calibrated or experimentally selected threshold;
- the expected early reward is worth the wrong-commit risk.

For an ambiguous request such as `black shoes`, search and retain candidates but do not commit early if several remain close. At `finish()`, return the highest-ranked valid product because the evaluator requires a final answer.

## 14. Evaluation plan

First run the supplied baseline:

```powershell
python evaluate.py
```

Then run the agent:

```powershell
python evaluate.py --agent agent.py --log results.jsonl
```

Track:

- final score;
- accuracy;
- wrong commits;
- requests with wrong commits;
- early words and early-share;
- average searches and wasted searches;
- latency;
- correction accuracy;
- late-constraint accuracy;
- code-mixed accuracy;
- reported filter accuracy.

Maintain an experiment table:

```text
version | change | accuracy | wrong commits | earliness | searches | score | decision
```

Every change must state:

```text
failure addressed → proposed change → expected metric → verification command
```

## 15. Testing strategy

Unit tests should cover:

- casing, punctuation, spacing, and hyphens;
- aliases and phrases;
- spelling variations;
- prices and number words;
- sizes and waist sizes;
- colours;
- Hindi-English terms;
- corrections;
- late constraints;
- ambiguous requests;
- search-key caching;
- state reset;
- valid evaluator return shapes.

Error analysis should classify failures as parsing, aliasing, price, size, correction, ranking, commit threshold, search-budget, or runtime errors. Fix general causes rather than hardcoding failed request answers.

## 16. Implementation phases

### Phase 0: Inventory and baseline

- inspect the supplied files;
- run the baseline;
- record catalogue categories and field values;
- inspect development tags and request forms;
- create an edge-case inventory.

Exit condition: evaluator behaviour and baseline metrics are recorded.

### Phase 1: Minimal compliant agent

- implement the required `Agent` interface;
- reset request state;
- extract official filters;
- search and return a final answer;
- ensure no development data is read at runtime.

Exit condition: the agent runs through `evaluate.py` and is compared with baseline.

### Phase 2: Normalisation and corrections

- dynamic vocabulary;
- aliases and longest phrases;
- price and size parsing;
- spelling normalisation;
- colour normalisation;
- Hindi-English terms;
- correction replacement and stale-candidate invalidation.

Exit condition: targeted tests and tag-level evaluator results are measured.

### Phase 3: Ranking and search efficiency

- hard-filter validation;
- transparent candidate scoring;
- title/description evidence;
- candidate margin;
- search caching;
- full-request final validation.

Exit condition: accuracy is above baseline and search waste is understood.

### Phase 4: Safe early commitment

- ambiguity detection;
- stability checks;
- conservative commit gate;
- threshold experiments;
- commit diagnostics.

Exit condition: earliness improves without unacceptable wrong commits.

### Phase 5: Optional measured upgrades

Evaluate one at a time: BM25-style ranking, character features, learned ranking, calibration, and local semantic retrieval.

Exit condition for each upgrade: it improves a measured target metric without leakage or unacceptable cost.

### Phase 6: Final hardening

Test every supplied category, corrections, late constraints, code mixing, incomplete requests, similar products, state reset, search counts, latency, and final packaging.

## 17. File plan

```text
AGENTS.md              project operating rules
architecture.md        this architecture and plan
agent.py               required competition agent
tests/                 parser and contract tests
experiments/           measured results and notes
```

The supplied `catalogue.csv`, `search.py`, `evaluate.py`, and `dev.jsonl` remain the starter-kit files. Do not duplicate them unnecessarily. Additional modules should be created only when they own a clear responsibility.

## 18. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Wrong early commit | conservative score-margin and confidence gate |
| Hidden wording variation | aliases, phrases, character similarity, Hindi-English normalisation |
| Correction ignored | mutable state, correction history, cache invalidation |
| Late constraint missed | full-request reparse and final validation |
| False alias | confidence levels and catalogue validation |
| Wasted searches | material-state detection and cache |
| Data leakage | runtime isolation and request-level splits |
| Overfitting | held-out requests and baseline comparison |
| Dependency cost | standard-library-first implementation |
| State leakage | complete reset in `start()` and contract tests |

## 19. Innovation within scope

The defensible innovation is not adding unrelated AI features. It is a:

> catalogue-grounded, correction-aware, risk-controlled anticipatory search agent that searches early but commits only when the product is sufficiently stable.

This directly supports benchmark performance, technical depth, robustness, feasibility, and presentation.

## 20. Completion checklist

- [ ] required `Agent` interface works;
- [ ] baseline is recorded;
- [ ] runtime does not read development answers;
- [ ] product IDs are not hardcoded;
- [ ] all supplied catalogue categories work;
- [ ] official filters are extracted;
- [ ] aliases and normalisation are tested;
- [ ] prices and sizes are parsed;
- [ ] corrections and late constraints work;
- [ ] final answer is revalidated;
- [ ] early commits are conservative;
- [ ] wrong commits are measured;
- [ ] searches are counted and cached;
- [ ] accuracy is not below baseline;
- [ ] experiments are recorded;
- [ ] no paid service is required;
- [ ] dependencies and licences are documented;
- [ ] tests and evaluator results are reported honestly;
- [ ] final diff is reviewed by the project owner;
- [ ] no commit or submission is performed by the agent.

## Mandatory working principle

**Research first. Plan first. Explain first. Obtain approval. Implement one task. Test it. Measure it. Review it. Never commit or submit on the owner's behalf.**

