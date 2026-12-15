# TripMind: Multi-Agent AI Travel Planner

A **LangGraph** multi-agent system that turns a natural-language travel request
("3 days from San Francisco to Chicago, $1,700, private room, East-Asian food")
into a day-by-day itinerary. It is personalised using the traveller's real review
history and evaluated on the **RealTravel** benchmark.

![Results dashboard](results/combined_dashboard.png)

## Architecture

```
                    ┌──────────────────────┐
  user query ─────► │  Query Parser        │  structured constraints
                    └──────────┬───────────┘  (origin, dates, budget, cuisine…)
              ┌────────────────┼────────────────┐        ← parallel fan-out
              ▼                ▼                ▼
     ┌────────────────┐ ┌───────────────┐ ┌───────────────┐
     │ Restaurant     │ │ Accommodation │ │ Attraction    │  each = pandas
     │ agent          │ │ agent         │ │ agent         │  pre-filter + LLM
     └───────┬────────┘ └───────┬───────┘ └───────┬───────┘  re-ranking
              └────────────────┼────────────────┘        ← fan-in
                               ▼
                    ┌──────────────────────┐
                    │  Planner             │ ──► JSON itinerary + budget summary
                    └──────────────────────┘
```

* **Hybrid retrieval.** Each search agent first narrows the database with
  deterministic filters (city, cuisine, room type, rating, cost). The LLM only
  re-ranks a short candidate list, which keeps prompts small and grounded.
* **Graceful degradation.** Every agent retries, then falls back to a rule-based
  answer. Errors from parallel branches are merged with a LangGraph reducer
  instead of crashing the run.
* **LLM backend.** Groq (Llama 3.3 70B and Llama 3.1 8B).

## Evaluation

Five metrics, averaged into an aggregate score in [0, 1]:

| Metric | Type |
|---|---|
| Budget feasibility | rule-based |
| Constraint satisfaction (cuisine, room type, dates…) | rule-based |
| Preference alignment (Jaccard vs. user's review-derived likes) | deterministic |
| Plan completeness | rule-based |
| LLM-as-judge quality rating | LLM |

### Model size × temperature sweep

| Model | T = 0.0 | T = 0.3 | T = 0.7 | Avg latency |
|---|---|---|---|---|
| Llama 3.1 8B  | 0.840 | 0.522\* | 0.860 | 35–49 s |
| Llama 3.3 70B | 0.815 | 0.790   | 0.790 | 34–49 s |

*5 validation queries per cell, so differences of a few points are within noise.*

\* **Debugging note.** The 8B / T=0.3 dip was mostly not the model. At
non-zero temperature the 8B model sometimes returned a bare JSON array instead
of an object, and the planner crashed (`'list' object has no attribute 'get'`).
Output coercion (`src/config.py::coerce_agent_output`) now fixes this, and
`tests/test_graph.py` covers it. A second latent bug also had a test written
for it and was fixed: concurrent error writes from the parallel branches raised
LangGraph's `InvalidUpdateError`. The sweep above predates both fixes.

### Preference-matching fine-tune (experimental)

The notebook also fine-tunes a sentence-transformer to score user-profile ↔ POI
matches (`CosineSimilarityLoss`, two variants).
**Known limitation:** validation accuracy (0.94) and F1 (0.97) stay flat from
epoch 1. That pattern matches a majority-class predictor on an imbalanced
validation set, so this component has **not yet shown a real improvement**.
Next steps: balance the pairs with hard negatives, and report PR-AUC alongside
a majority-class baseline.

## Running it

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...            # free key: https://console.groq.com/keys
# place the RealTravel data as described in data/README.md
python -m src.main --model large --temperature 0.0 --samples 5
python -m src.experiments          # full model × temperature sweep
pytest                             # offline tests, no key or data needed
```

The notebook `notebooks/travel_planner.ipynb` runs end to end on Google Colab,
with the key read from Colab Secrets.

## Project layout

```
src/
  graph.py         LangGraph state + wiring (parallel fan-out / fan-in)
  agents/          query_parser, restaurant, accommodation, attraction, planner
  prompts.py       system / user prompt templates
  evaluate.py      5 evaluation metrics
  experiments.py   hyper-parameter sweep
  data_loader.py   dataset loading and filtering helpers
tests/             offline tests with stubbed agents
results/           saved experiment JSON + figures
```

## License

© 2026 Kareem Zakaria. All rights reserved. Published for portfolio viewing
only. See [LICENSE](LICENSE). Dataset credits: see [data/README.md](data/README.md).
