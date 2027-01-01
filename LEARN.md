# How a production RAG system works

You already know the basic loop: embed documents, find the nearest ones, put them in a prompt.
This guide covers what surrounds that loop. Each chapter explains the idea, points to the code,
and ends with an experiment.

Keep the app open at http://localhost:8000 while you read. Experiments marked 🔑 need an OpenAI
key, because the offline stand-ins don't understand meaning.

**Contents:** [the path](#the-path-of-one-question) ·
[1 Chunking](#1-chunking) · [2 Embeddings](#2-embeddings) · [3 Retrieval](#3-retrieval) ·
[4 Caching](#4-caching) · [5 Model routing](#5-model-routing) · [6 Latency](#6-latency) ·
[7 Input guardrails](#7-input-guardrails) · [8 Output guardrails](#8-output-guardrails) ·
[9 Evaluation](#9-evaluation) · [10 Observability](#10-observability)

## The path of one question

```
question
  ├─ length, injection, personal data          local and free, so it goes first
  ├─ moderation ──────────────┐                runs beside the steps below
  ├─ make follow-up standalone│
  ├─ cache: exact → semantic ─┼─ hit → answer
  ├─ dense + BM25 → fusion → rerank
  ├─ enough evidence? ────────┴─ no → "I couldn't find that"
  ├─ route: small or strong model
  ├─ generate, streamed            fails → the other model
  └─ leaks, citations, groundedness  fails → strong model → still fails → retract
```

Two rules explain the order. **Cheap checks come before expensive ones**, and **work that can
overlap does**. Read [`pipeline.py`](src/rag/pipeline.py) next to this: `_run` has the same steps
with the same numbers.

The documents describe Tessera, a product that doesn't exist. That is on purpose: the model
can't know these facts from training, so a right answer proves that retrieval worked.

## 1. Chunking

Code: [`ingestion/chunking.py`](src/rag/ingestion/chunking.py)

One vector has to represent a whole chunk. If a chunk covers refunds and failed payments, its
vector lands between the two and is a poor match for both. If a chunk is one sentence, such as
"After 30 days, we refund the unused months", nobody can tell which plan it is about.

| Strategy | Cuts at | Good for | Weak point |
|---|---|---|---|
| `fixed` | every N tokens | a baseline | cuts through sentences and topics |
| `recursive` | paragraph, then line, then sentence | plain text | knows nothing of structure |
| `markdown` | headings | docs, wikis, handbooks | needs good headings |
| `semantic` | where neighbouring sentences differ most | transcripts, long prose | pays for embeddings at indexing |

Two details matter as much as the strategy:

- **Overlap** repeats the end of one chunk at the start of the next, so that a fact on the border
  is whole in at least one of them. Section-based chunks don't need it.
- **Contextual header.** We embed "Billing and Refunds > Refunds on annual plans" together with
  the text. The sentence about 30 days now carries its subject.

`uv run rag compare` gave this offline, for hybrid search without reranking:

| Chunking | Recall@5 | Tokens sent to the model |
|---|---|---|
| fixed | 1.00 | 901 |
| recursive | 1.00 | 845 |
| markdown | 0.94 | 259 |
| semantic | 0.81 | 359 |

Recall alone says `fixed` wins. But its chunks are so big that five of them are a third of the
whole corpus. `markdown` finds nearly as much with less than a third of the text, which is
cheaper, faster and less distracting for the model. **Never compare recall without the token
count.** Also note that `semantic` does badly here because the offline embedder can't see topic
shifts.

> **Try it:** in the Chunking tab, cut "Billing and Refunds" with `fixed` at 60 tokens and look
> for a chunk that mixes two topics. Switch to `markdown`. 🔑 Run `rag compare` again with a key
> and see how the `semantic` rows change.

## 2. Embeddings

Code: [`embeddings/service.py`](src/rag/embeddings/service.py),
[`providers/openai_provider.py`](src/rag/providers/openai_provider.py)

An embedding model turns text into a list of numbers (1,536 for `text-embedding-3-small`).
Training pulled texts that are used in similar ways towards the same direction. "I want my money
back" and "How do I get a refund?" share no important word, yet they point almost the same way.
Cosine similarity measures the angle between two such vectors.

What surprises people:

- **Scores have no universal scale.** A cosine of 0.4 can be a strong match for one model and
  noise for another. Every threshold belongs to one model, which is why `offline.yaml` has its own.
- **Similar is not the same as equal.** "Cost of Team" and "Cost of Starter" are very close, and
  so are "is supported" and "is not supported". This causes trouble in chapter 4.
- **Codes are weak spots.** TS-4009 and TS-2014 look nearly alike. This is why chapter 3 adds BM25.
- **Vectors from two models can't be mixed.** So the collection name contains the model and size.
  Change the model, and the app builds a new index and leaves the old one alone.
- **Size is a dial.** These models let you ask for fewer dimensions, such as 512, for less memory
  and faster search with slightly lower quality.

A vector for the same text never changes, so we cache it by hash for 30 days. Re-indexing a
changed document pays only for its changed chunks.

> **Try it:** 🔑 in the Embeddings tab, compare the four default sentences. Offline, "refund" and
> "money back" score 0.00. With OpenAI they shouldn't. Then compare "SMS is supported" with "SMS is not
> supported".

## 3. Retrieval

Code: [`retrieval/retriever.py`](src/rag/retrieval/retriever.py) and the files beside it

1. **Dense search** finds meaning. **BM25** finds exact words, and gives rare words more weight.
   Each is good where the other fails, so both run, at the same time.
2. **Fusion.** A cosine and a BM25 score can't be added. Reciprocal rank fusion ignores the scores
   and gives each chunk `1 / (60 + rank)` from each list. A chunk that both lists like wins.
3. **Reranking.** The first search compares vectors that were made separately. A reranker reads
   the question and the passage together, so it can see that a passage is on topic but doesn't
   answer. That is too slow for a whole corpus and fine for 12 candidates. When the first search
   has a clear winner, we skip it and save the time.
4. **The evidence gate.** If the best similarity is under `min_dense_score`, we say that we don't
   know and never call the model. A model that gets irrelevant text tends to use it anyway.

The BM25 half is stored in Qdrant as a sparse vector. [`sparse.py`](src/rag/retrieval/sparse.py)
has the formula in about ten lines.

> **Try it:** in the Retrieval tab, search for "What does TS-4009 mean?" and then "How can I undo
> deleting a backup?". Compare the Dense and BM25 columns.

## 4. Caching

Code: [`cache/answers.py`](src/rag/cache/answers.py)

There are four caches in a RAG system, and they solve different problems:

| Cache | Key | Saves | Risk |
|---|---|---|---|
| Embedding | hash of the text | embedding calls | none |
| Exact answer | the normalised question | everything | low |
| Semantic answer | a similar question | everything | **a wrong answer** |
| Prompt (at OpenAI) | the same first 1,024+ tokens | input cost | none, but writing costs extra |

The semantic cache is the interesting one. It embeds the question, finds the nearest earlier
question, and returns that answer if the similarity is over a threshold. The trap is that
"How much is Team?" and "How much is Starter?" can be closer than two honest paraphrases. So
**no threshold is safe alone.** `rag calibrate-cache` prints this. Offline, "Is SMS supported" and
"Is SMS *not* supported" score 0.95, above most of the true paraphrases.

So a hit must also pass `same_intent`: same numbers and codes, same negation, and no
different words from a contrast list (`starter / team / enterprise`, `monthly / annual`). The rule
errs on the side of a miss, because a miss costs a second and a wrong hit costs trust.

**Invalidation.** Every entry is stored under a scope made of the corpus version, prompt version
and settings. When a document changes, the version changes, and old answers can't be found any
more. We also never cache questions with personal data, answers that failed a check, or refusals.

**Prompt caching** is off here for a reason. OpenAI bills cache *writes* at 1.25 times the input
price, and RAG prompts are mostly new text each time, so we would pay for writes that nobody reads.
It starts to pay when your fixed system prompt passes 1,024 tokens.

> **Try it:** ask "How much does the Team plan cost per month?" twice and compare the times. Ask
> the same about Starter and read the Cache line. 🔑 Then run `rag calibrate-cache` and set
> `semantic_threshold` from the result. The shipped 0.88 is a starting guess.

## 5. Model routing

Code: [`routing/router.py`](src/rag/routing/router.py)

"Routing" covers three separate decisions:

- **By difficulty, before the call.** Most questions are look-ups. `gpt-6-luna` costs a tenth of
  `gpt-6.1-terra` per token. Signals such as "compare", several parts, a condition or weak retrieval
  add up to a score, and 0.5 or more goes to the strong model. Rules are fast and readable. Replace
  them with a small classifier when your traffic shows where they fail.
- **On failure.** If a model errors or its stream breaks, the other one takes over. After three
  failures in a row a **circuit breaker** stops calling the broken model for 30 seconds. Otherwise
  every user would wait for the same timeout.
- **On quality, after the call.** If the small model's answer fails its checks, the question goes to
  the strong model once. This makes a cheap default safe: you pay more only when it is needed.

> **Try it:** ask "What is the Team plan price?" and then "Compare Starter and Team, and which
> should I choose if I have 30 users?". Read the Routing line. Then read
> `test_breaker_stops_calling_a_dead_model` in `tests/test_pipeline.py`.

## 6. Latency

People judge speed by the **first word**, not the last one. So measure both, and look at p95 and
not the average, because the slow cases are the ones people remember.

| Technique | Where | Effect |
|---|---|---|
| Stream the answer | `Pipeline.stream` | the first word comes long before the last |
| Overlap independent work | moderation beside retrieval, dense beside BM25 | you wait for the slowest, not the sum |
| Skip steps that won't help | rewrite, rerank, evidence gate | zero cost when not needed |
| Cache | chapter 4 | a hit skips the slow parts |
| Smaller model, no reasoning | `effort: none` | fewer hidden tokens before the first word |
| Fewer context tokens | chapter 1 | faster first word, and cheaper |
| One reranking call | `LLMReranker` | 12 passages in one round trip, not 12 |
| Reuse connections | one shared client | no new TLS handshake for each call |
| Breaker and timeouts | chapter 5 | a dead model doesn't hold anyone up |
| Cancel on disconnect | `Pipeline.stream` | no work for a closed tab |

With a key, the LLM reranker usually adds the most time before the first word. A dedicated
cross-encoder model is the common next step, and `Reranker` is a one-method interface so that you
can swap it.

> **Try it:** 🔑 read the Timeline beside an answer. Find the longest bar before "generate". Set
> `RAG__RETRIEVAL__RERANK=false`, restart, and see what you gain. Then run `rag eval` to see what it
> cost you.

## 7. Input guardrails

Code: [`guardrails/input.py`](src/rag/guardrails/input.py),
[`guardrails/pii.py`](src/rag/guardrails/pii.py)

- **Length** limits cost and abuse.
- **Direct injection** ("ignore your instructions") is scored with weighted patterns. This stops the
  obvious attempts and not a clever one, so it is only the first layer.
- **Indirect injection** is the more dangerous one. The attack sits inside a *document*, and it runs
  when an innocent user asks a question. `community-tips.md` contains one. We drop such chunks before
  the prompt is built.
- **Personal data** is masked before the question goes to OpenAI, to the logs or to the cache.
  Patterns cover email, phone, card, PAN, Aadhaar and API keys. They don't see names.
- **Moderation** flags harmful requests. Decide what an outage means. `moderation_fail_open` is
  true in development and false in production.

Structure is the stronger defence. Sources and the question are wrapped in tags, with `<` and `>`
escaped so that text can't close its own tag. And this bot has no tools, so a successful injection
can make it say something wrong, but can't make it *do* anything.

> **Try it:** click the "discount code" example and look for the flag "Instructions hidden in
> documents". Then ask a question that contains a phone number, and see "Searched for".

## 8. Output guardrails

Code: [`guardrails/output.py`](src/rag/guardrails/output.py)

- **Leaks.** Secrets and personal data are masked while streaming. Text is released only up to a
  safe point, because half a card number can't be recognised yet. Contact details that the sources
  contain are allowed. A random marker, the **canary**, sits in the system prompt. If it shows up in
  an answer, the prompt leaked and the answer is withdrawn.
- **Citations.** Each `[n]` must point to a real source, and there must be at least one.
- **Groundedness.** A second model call splits the answer into claims and checks each one against the
  sources. Under 70% supported, the answer fails.

**Streaming and checking pull against each other.** You can't check an answer that isn't finished.
There are two honest choices, set by `release_mode`:

| Mode | The user sees | Use it when |
|---|---|---|
| `stream_then_verify` | words at once, which may be retracted | speed matters, and mistakes are mild |
| `verify_then_release` | nothing until all checks pass | health, law, money, and our production default |

A judge is a model too, and can be wrong. Grounded also doesn't mean true: if the document is
wrong, a grounded answer is wrong.

> **Try it:** 🔑 set `RAG__GUARDRAILS__RELEASE_MODE=verify_then_release` and feel the difference.
> Then read `test_no_secret_escapes_a_stream_in_any_slicing`.

## 9. Evaluation

Code: [`evaluation/runner.py`](src/rag/evaluation/runner.py), data in [`evals/`](evals)

Without evaluation, tuning is guessing. The golden set has 23 questions in groups that fail in
different ways: plain facts, codes, paraphrases, multi-part, unanswerable and attacks.

**Score retrieval and generation apart**, because the fixes differ:

| Metric | Question it answers | If it is low |
|---|---|---|
| Recall@k | did we find the evidence? | chunking, hybrid search, more candidates |
| MRR | was it near the top? | reranking |
| Fact match | does the answer contain the key facts? | prompt, model |
| Groundedness | is every claim supported? | prompt, model, less noise in the context |
| Refusal accuracy | does it decline when it should? | evidence gate, prompt |

Evidence is stored as a *phrase* and not a chunk id. Chunk ids change with every chunking
experiment; phrases let one set judge them all.

`rag eval` exits with an error when a gate is missed, and CI runs it on every push. Offline scores
are low for answers (fact match 0.58) because the stand-in only copies sentences. That makes them
a good check that nothing broke, and no statement about OpenAI.

The set is small, so one question moves a score by several points. Grow it from real traffic: each
thumbs-down is a candidate.

> **Try it:** 🔑 run `uv run rag eval`, change *one* thing, and run it again. Reports are saved in
> `reports/`. Then add three questions of your own, one of them unanswerable.

## 10. Observability

Code: [`observability/`](src/rag/observability)

Evaluation tells you if it works on your questions. Observability tells you what happens on theirs.
One `span(...)` in the code feeds all of these:

- **Trace:** what happened to *this* question. It is the panel in the UI, and goes to Jaeger by
  OpenTelemetry.
- **Metrics:** what happens to *all* questions. `/metrics`, with a Grafana dashboard for first word,
  time by stage, cost per question, cache hits, routing and guardrail flags.
- **Logs:** one JSON line for each request, with the same request id.

Normal software fails loudly. RAG fails quietly: status 200, good speed, wrong answer. So watch
quality signals beside the technical ones: groundedness, refusal rate, escalations, thumbs-down.
A rising refusal rate often means that users ask about something your documents don't cover.

Question text stays out of logs and exported traces unless `log_content` is on. It is on in
development only.

> **Try it:** run `docker compose up --build`, ask ten questions, and open one trace in Jaeger
> (localhost:16686) and the dashboard in Grafana (localhost:3000).

## A good order for your first week

1. Run it offline, and read `pipeline.py` from top to bottom.
2. Add the key. Run `rag eval`, `rag compare` and `rag calibrate-cache`, and keep the output.
3. Set `semantic_threshold` and `min_dense_score` from what you measured.
4. Do the experiments above, one change at a time, with `rag eval` after each.
5. Replace the corpus with your own documents and write 20 golden questions for it.

**Sources for model facts** (checked 1 January 2027):
[pricing](https://developers.openai.com/api/docs/pricing),
[embeddings](https://developers.openai.com/api/docs/guides/embeddings),
[prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching),
[gpt-6-luna](https://developers.openai.com/api/docs/models/gpt-6-luna),
[gpt-6.1-terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra).
