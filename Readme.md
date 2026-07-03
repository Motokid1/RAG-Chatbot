# Learning LangGraph Through This Project

This guide walks you through every LangGraph concept you encounter in this codebase —
in the order you should read the code. Each section explains *why* the concept exists,
*what problem it solves*, and *exactly where* to find it.

---

## Table of Contents

1. [Before You Start — What Is LangGraph?](#1-before-you-start--what-is-langgraph)
2. [Concept 1 — State: The Single Source of Truth](#2-concept-1--state-the-single-source-of-truth)
3. [Concept 2 — Nodes: Pure Functions on State](#3-concept-2--nodes-pure-functions-on-state)
4. [Concept 3 — The StateGraph: Wiring Nodes Together](#4-concept-3--the-stategraph-wiring-nodes-together)
5. [Concept 4 — Conditional Edges: Branching Logic](#5-concept-4--conditional-edges-branching-logic)
6. [Concept 5 — Fan-Out: Running Nodes in Parallel](#6-concept-5--fan-out-running-nodes-in-parallel)
7. [Concept 6 — Compiling and Invoking the Graph](#7-concept-6--compiling-and-invoking-the-graph)
8. [Concept 7 — Async Nodes](#8-concept-7--async-nodes)
9. [Concept 8 — Streaming Graph Output](#9-concept-8--streaming-graph-output)
10. [The Full RAG Pipeline — End to End](#10-the-full-rag-pipeline--end-to-end)
11. [RAG Technique Deep Dives](#11-rag-technique-deep-dives)
12. [Suggested Learning Path](#12-suggested-learning-path)
13. [Exercises — Go Deeper](#13-exercises--go-deeper)

---

## 1. Before You Start — What Is LangGraph?

LangGraph is a library for building **stateful, multi-step LLM applications** as graphs.

You define:
- **Nodes** — Python functions that do work (call an LLM, query a database, etc.)
- **Edges** — directed connections that say "after node A, run node B"
- **State** — a shared dictionary that all nodes read from and write to

The graph runs nodes in sequence (or in parallel), passing state through each step
until it reaches a terminal node (`END`).

**Why not just write sequential Python?**

You could. But LangGraph gives you:
- **Conditional routing** — branch to different nodes based on runtime state
- **Fan-out / fan-in** — run multiple nodes in parallel and merge their results
- **Built-in streaming** — stream partial output from any node
- **Checkpointing** — pause and resume graph execution (for human-in-the-loop flows)
- **Visualisation** — draw the graph with one call for debugging

This project uses all of the above except checkpointing (persistence is handled by MongoDB directly).

---

## 2. Concept 1 — State: The Single Source of Truth

**File:** `backend/app/graph/state.py`

```python
from typing import TypedDict, List
from langchain_core.documents import Document

class GraphState(TypedDict):
    session_id: str
    query: str
    chat_history: List[dict]
    needs_retrieval: bool
    rewritten_query: str
    dense_docs: List[Document]
    sparse_docs: List[Document]
    retrieved_docs: List[Document]
    reranked_docs: List[Document]
    needs_web_fallback: bool
    web_docs: List[Document]
    final_docs: List[Document]
    answer: str
    sources: List[str]
```

### What is it?

`GraphState` is a `TypedDict` — a Python dictionary with typed keys. It is the *only*
object that travels through the entire graph. Every node reads from it and every node
returns updates to it.

### Why TypedDict?

LangGraph is designed around TypedDict because:
- It is a plain dict at runtime (no overhead)
- It gives you type hints and IDE autocomplete
- LangGraph can inspect it to validate edges and node signatures

### The key rule: nodes return partial state

A node does **not** return the entire state. It returns only the keys it wants to update:

```python
# This node only touches chat_history.
# LangGraph merges this dict into the running state automatically.
async def load_memory(state: GraphState) -> dict:
    history = await get_messages(state["session_id"])
    return {"chat_history": history}   # ← only the keys that changed
```

LangGraph merges the returned dict into the existing state using a shallow merge.
Keys not returned by the node are left untouched.

### How to read the state file

Look at each key and ask: *which node writes this, which node reads this?*

| Key | Written by | Read by |
|---|---|---|
| `session_id` | set at graph entry | `load_memory`, `save_memory` |
| `query` | set at graph entry | `classify_query`, `query_rewriter`, `generator` |
| `chat_history` | `load_memory` | `query_rewriter`, `generator` |
| `needs_retrieval` | `classify_query` | router function |
| `rewritten_query` | `query_rewriter` | `dense_retriever`, `sparse_retriever` |
| `dense_docs` | `dense_retriever` | `rrf_merger` |
| `sparse_docs` | `sparse_retriever` | `rrf_merger` |
| `retrieved_docs` | `rrf_merger` | `reranker` |
| `reranked_docs` | `reranker` | `corrective_rag` |
| `final_docs` | `corrective_rag` | `generator` |
| `answer` | `generator` | `save_memory` |
| `sources` | `generator` | `save_memory`, frontend |

---

## 3. Concept 2 — Nodes: Pure Functions on State

**Files:** `backend/app/graph/nodes/*.py`

A node is any Python function (sync or async) with this signature:

```python
def my_node(state: GraphState) -> dict:
    # read from state
    # do work
    # return only the keys you changed
    return {"some_key": new_value}
```

That is the entire contract. No decorators, no base classes, no registration.

### Look at the simplest node first

`backend/app/graph/nodes/memory.py`:

```python
async def load_memory(state: GraphState) -> dict:
    history = await get_messages(state["session_id"], limit=20)
    return {"chat_history": history}

async def save_memory(state: GraphState) -> dict:
    await add_message(
        session_id=state["session_id"],
        role="assistant",
        content=state["answer"],
        sources=state.get("sources", []),
    )
    return {}   # ← empty dict is valid; this node only has side effects
```

`load_memory` reads one key, calls the database, returns one key.
`save_memory` reads two keys, writes to the database, returns nothing.

Both are registered as nodes in the graph with `g.add_node("load_memory", load_memory)`.
The string `"load_memory"` is the node's name inside the graph — it can be anything,
but matching the function name keeps it readable.

### Nodes can also have side effects

`save_memory` does not update the state at all — it only writes to MongoDB.
Returning an empty dict `{}` is perfectly valid. Side-effect-only nodes are
common for logging, database writes, and notifications.

---

## 4. Concept 3 — The StateGraph: Wiring Nodes Together

**File:** `backend/app/graph/graph.py`

```python
from langgraph.graph import END, StateGraph
from app.graph.state import GraphState

def build_graph():
    g = StateGraph(GraphState)   # ← tell LangGraph what state shape to use

    # 1. Register every node
    g.add_node("load_memory",      load_memory)
    g.add_node("classify_query",   classify_query)
    g.add_node("query_rewriter",   query_rewriter)
    g.add_node("dense_retriever",  dense_retriever)
    g.add_node("sparse_retriever", sparse_retriever)
    g.add_node("rrf_merger",       rrf_merger)
    g.add_node("reranker",         reranker_node)
    g.add_node("corrective_rag",   corrective_rag)
    g.add_node("generator",        generator)
    g.add_node("save_memory",      save_memory)

    # 2. Set the entry point (first node to run)
    g.set_entry_point("load_memory")

    # 3. Add edges (directional connections between nodes)
    g.add_edge("load_memory",      "classify_query")
    g.add_edge("query_rewriter",   "dense_retriever")
    g.add_edge("query_rewriter",   "sparse_retriever")
    g.add_edge("dense_retriever",  "rrf_merger")
    g.add_edge("sparse_retriever", "rrf_merger")
    g.add_edge("rrf_merger",       "reranker")
    g.add_edge("reranker",         "corrective_rag")
    g.add_edge("corrective_rag",   "generator")
    g.add_edge("generator",        "save_memory")
    g.add_edge("save_memory",      END)           # ← END is a sentinel from langgraph

    return g.compile()
```

### The three-step pattern

Every LangGraph app follows this pattern:

```
StateGraph(YourState)          # 1. Create graph with state type
  .add_node(name, fn)          # 2. Register nodes
  .add_edge(from, to)          # 3. Connect nodes
  .compile()                   # 4. Validate and return a Runnable
```

### What does `END` mean?

`END` is a special sentinel imported from `langgraph.graph`. When any edge points to
`END`, it signals "the graph is done — stop executing and return the final state."
Every graph must have at least one path that reaches `END`, or compilation will raise
an error.

### What does `compile()` do?

`compile()` does three things:
1. Validates that every node referenced in edges is actually registered
2. Validates that every registered node has at least one edge leading to it (or is the entry point)
3. Returns a `CompiledGraph` object that implements LangChain's `Runnable` interface

After compilation, you have a runnable you can call `.invoke()`, `.ainvoke()`,
`.stream()`, or `.astream()` on — just like any LangChain component.

---

## 5. Concept 4 — Conditional Edges: Branching Logic

**File:** `backend/app/graph/nodes/query.py` and `backend/app/graph/graph.py`

Conditional edges let the graph take different paths at runtime based on the current state.

### The classify_query node

```python
async def classify_query(state: GraphState) -> dict:
    llm = get_llm()
    system = (
        "You are a query classifier. Respond with exactly one word: "
        "'retrieve' if the user query requires looking up specific documents or facts, "
        "'direct' if it is casual conversation, greetings, or general knowledge."
    )
    response = await llm.ainvoke([
        SystemMessage(content=system),
        HumanMessage(content=state["query"])
    ])
    decision = response.content.strip().lower()
    needs = "retrieve" in decision
    return {"needs_retrieval": needs, "rewritten_query": state["query"]}
```

This node uses an LLM to classify the query and writes the result into state
(`needs_retrieval: bool`). The node itself does not branch — it just sets a value.

### The router function

```python
def route_after_classify(state: GraphState) -> str:
    return "query_rewriter" if state.get("needs_retrieval") else "generator"
```

The router is a plain function (not a node) that takes the state and returns
the **name of the next node** as a string.

### Wiring the conditional edge

```python
g.add_conditional_edges(
    "classify_query",          # source node
    route_after_classify,      # router function
    {                          # mapping: return value → node name
        "query_rewriter": "query_rewriter",
        "generator":      "generator",
    },
)
```

`add_conditional_edges` takes:
1. The source node name
2. A router function that receives state and returns a string
3. A dict mapping each possible string return value to a destination node name

The mapping is optional — if your router returns node names directly and they all
exist in the graph, you can omit it. It is good practice to include it for clarity.

### The flow in plain English

```
classify_query runs
  ↓
  if "Hello! How are you?" → route to generator (no retrieval needed)
  if "What does the contract say about liability?" → route to query_rewriter
```

---

## 6. Concept 5 — Fan-Out: Running Nodes in Parallel

**File:** `backend/app/graph/graph.py`

```python
g.add_edge("query_rewriter",   "dense_retriever")
g.add_edge("query_rewriter",   "sparse_retriever")
g.add_edge("dense_retriever",  "rrf_merger")
g.add_edge("sparse_retriever", "rrf_merger")
```

When a single source node has two outgoing edges, LangGraph runs both target nodes
**in parallel**. When both complete, the graph fans back in to their shared successor.

```
query_rewriter
    ├──→ dense_retriever  ──┐
    └──→ sparse_retriever ──→ rrf_merger
```

### How the fan-in works

`rrf_merger` needs results from *both* retrievers. LangGraph waits until all nodes
that have an edge pointing to `rrf_merger` have completed before it starts. This is
automatic — you do not need to write any synchronisation code.

When both retrievers finish, `rrf_merger` receives the merged state containing
both `dense_docs` and `sparse_docs`, and can immediately use both.

### Why fan-out here?

Dense (FAISS) and sparse (BM25) retrieval are completely independent — one searches
embedding space, the other searches by keyword. They do not depend on each other's
results. Running them concurrently halves the retrieval latency.

---

## 7. Concept 6 — Compiling and Invoking the Graph

**File:** `backend/app/graph/graph.py` (bottom) and `backend/app/api/routes.py`

```python
# graph.py — compile once at import time
rag_graph = build_graph()
```

The graph is compiled once when the module is imported and reused for all requests.
Compilation is not cheap (it validates the graph structure), so you never compile
inside a request handler.

### Invoking the graph

```python
# Synchronous invocation — returns final state
result = rag_graph.invoke({
    "session_id": "abc123",
    "query": "What is the refund policy?",
    # ... all required keys
})
print(result["answer"])

# Async invocation (used in FastAPI)
result = await rag_graph.ainvoke(initial_state)

# Streaming invocation — yields state after each node
async for event in rag_graph.astream(initial_state):
    print(event)  # {"node_name": {...state changes...}}
```

### Initial state

The initial state must include all required keys. Optional keys can be left out if
their nodes handle missing values gracefully with `.get()`.

In this project the initial state is built in `api/routes.py`:

```python
initial_state: GraphState = {
    "session_id": session_id,
    "query": body.query,
    "chat_history": [],
    "needs_retrieval": True,
    "rewritten_query": body.query,
    "dense_docs": [],
    "sparse_docs": [],
    "retrieved_docs": [],
    "reranked_docs": [],
    "needs_web_fallback": False,
    "web_docs": [],
    "final_docs": [],
    "answer": "",
    "sources": [],
}
```

Empty lists and empty strings are the correct defaults — never `None` for list keys,
because nodes iterate over them directly.

---

## 8. Concept 7 — Async Nodes

Every node in this project is `async`. This is important because:

- MongoDB calls (`motor`) are async
- LLM calls (`langchain_groq`) are async
- Web search (`tavily`) is async

Mixing sync and async in LangGraph is allowed — you can register both sync and async
functions as nodes in the same graph. LangGraph detects the function type and handles
the event loop correctly.

**Rule of thumb:** if any operation in your node does I/O (network, disk, database),
make the node `async` and `await` the calls.

```python
# GOOD — async node, awaits I/O
async def dense_retriever(state: GraphState) -> dict:
    docs = similarity_search(state["rewritten_query"], k=8)  # FAISS is sync (in-memory)
    return {"dense_docs": docs}

# GOOD — async node, awaits LLM call
async def classify_query(state: GraphState) -> dict:
    response = await llm.ainvoke([...])
    return {"needs_retrieval": "retrieve" in response.content}
```

---

## 9. Concept 8 — Streaming Graph Output

**File:** `backend/app/api/routes.py` and `backend/app/graph/nodes/generator.py`

LangGraph has native streaming via `.astream()` and `.astream_events()`, but this
project uses a manual approach to get **token-level streaming** from the generator
— something LangGraph's built-in streaming does not easily expose.

### The generator streaming function

```python
# nodes/generator.py
async def generator_stream(state: GraphState) -> AsyncGenerator[str, None]:
    llm = get_llm()   # ChatGroq with streaming=True
    messages = _build_messages(state)

    async for chunk in llm.astream(messages):
        text = chunk.content
        if text:
            yield text   # yield each token as it arrives from Groq
```

`generator_stream` is a Python async generator — a function that `yield`s values
instead of `return`ing them. Each call to `next()` on the generator resumes it
until the next `yield`.

### The SSE endpoint wires it together

```python
# api/routes.py
async def event_stream():
    # ... run pipeline nodes manually up to corrective_rag ...

    async for token in generator_stream(state):
        payload = json.dumps({"type": "token", "content": token})
        yield f"data: {payload}\n\n"   # SSE format: "data: ...\n\n"

    yield f"data: {json.dumps({'type': 'done', 'sources': ...})}\n\n"

return StreamingResponse(event_stream(), media_type="text/event-stream")
```

### SSE format

Server-Sent Events (SSE) is a simple HTTP protocol for one-way streaming:

```
data: {"type": "token", "content": "Hello"}\n\n
data: {"type": "token", "content": " world"}\n\n
data: {"type": "done",  "sources": ["doc.pdf"]}\n\n
```

Each event is `data: <payload>\n\n` (two newlines terminate the event).
The frontend reads this with `fetch` + `ReadableStream`, parsing each line.

### Why not use `graph.astream()`?

`graph.astream()` yields the state dict after each node completes — great for
observability, but it does not give you individual tokens *within* the generator
node. For a chat UI you need token-by-token streaming, so we bypass the graph
for the final generation step and call the generator function directly.

This is a common LangGraph pattern: use the graph for structure and routing,
break out of it for streaming generation.

---

## 10. The Full RAG Pipeline — End to End

Here is the complete execution path for a retrieval query, showing which file handles
each step:

```
User sends: "What does the contract say about liability?"

① load_memory          [nodes/memory.py]
   MongoDB → last 20 messages for this session
   state: chat_history = [{role: "user", content: "..."}, ...]

② classify_query       [nodes/query.py]
   LLM classifies: "retrieve"
   state: needs_retrieval = True

③ route_after_classify [nodes/query.py]
   returns "query_rewriter"

④ query_rewriter       [nodes/query.py]
   LLM rewrites with history context:
   "What are the liability clauses in the contract?"
   state: rewritten_query = "What are the liability clauses in the contract?"

⑤a dense_retriever     [nodes/retrieval.py]   ─┐ parallel
   FAISS similarity search                      │
   state: dense_docs = [doc1, doc3, doc7, ...]  │

⑤b sparse_retriever    [nodes/retrieval.py]   ─┤ parallel
   BM25 keyword search                          │
   state: sparse_docs = [doc2, doc3, doc9, ...] │

⑥ rrf_merger           [nodes/retrieval.py]  ←─┘ fan-in
   Reciprocal Rank Fusion merges both lists
   state: retrieved_docs = [doc3, doc1, doc9, doc7, ...] (8 docs)

⑦ reranker             [nodes/retrieval.py]
   Cross-encoder scores each (query, doc) pair
   state: reranked_docs = [doc3, doc1, doc7, doc2] (top 4)

⑧ corrective_rag       [nodes/corrective.py]
   LLM grades each doc: doc3=yes, doc1=yes, doc7=no, doc2=yes
   2+ relevant → no web fallback
   state: final_docs = [doc3, doc1, doc2], needs_web_fallback = False

⑨ generator            [nodes/generator.py]
   LLM generates answer grounded in final_docs
   Streams tokens to SSE endpoint
   state: answer = "The contract specifies...", sources = ["contract.pdf"]

⑩ save_memory          [nodes/memory.py]
   MongoDB ← assistant message + sources

→ END
```

---

## 11. RAG Technique Deep Dives

### Dense Retrieval (FAISS)

**File:** `nodes/retrieval.py` → `dense_retriever`

Dense retrieval converts both your query and all document chunks into high-dimensional
vectors (embeddings) and finds the nearest neighbours.

```
query: "liability in contract"
  ↓ embedding model (all-MiniLM-L6-v2)
  ↓ 384-dimensional vector: [0.12, -0.44, 0.08, ...]
  ↓ FAISS cosine similarity search across all chunk vectors
  ↓ top-8 nearest chunks
```

**Good at:** semantic similarity — "indemnification" matches "liability" even though
they share no words.

**Bad at:** exact keyword matching — "Section 4.2" will not match unless the
embedding happened to encode that token distinctively.

**Model used:** `sentence-transformers/all-MiniLM-L6-v2` — small (80MB), fast, good
quality. Runs on CPU.

---

### Sparse Retrieval (BM25)

**File:** `nodes/retrieval.py` → `sparse_retriever`

BM25 (Best Match 25) is the classic information retrieval algorithm. It scores
documents by counting how often query terms appear, weighted by how rare those
terms are across all documents (IDF).

```
query: "Section 4.2 liability"
  ↓ tokenise: ["section", "4.2", "liability"]
  ↓ BM25 scores each chunk:
    chunk A: contains "liability" twice  → score 3.2
    chunk B: contains "Section 4.2"      → score 4.8  ← wins
    chunk C: no query terms              → score 0.0
```

**Good at:** exact terms, product codes, proper nouns, clause numbers.

**Bad at:** paraphrases — "financial obligation" will not match "liability" at all.

Dense and sparse are complementary. Together they have better recall than either alone.

---

### Reciprocal Rank Fusion (RRF)

**File:** `nodes/retrieval.py` → `rrf_merger`

RRF merges two ranked lists without caring about the scale of their scores.
BM25 scores range from 0–20; cosine similarity from 0–1. You cannot add them
directly. RRF works on *ranks* instead of *scores*:

```python
RRF_score(doc) = Σ  1 / (k + rank_in_list)
```

where `k = 60` is a smoothing constant.

**Example:**

| Doc | FAISS rank | BM25 rank | RRF score |
|-----|-----------|-----------|-----------|
| A   | 1         | 3         | 1/61 + 1/63 = 0.0323 |
| B   | 5         | 1         | 1/65 + 1/61 = 0.0318 |
| C   | 2         | 8         | 1/62 + 1/68 = 0.0308 |

Doc A wins because it ranked highly in both lists. Doc B ranked #1 in BM25 but
only #5 in FAISS — it still scores well. A doc ranked #1 in only one list usually
beats one that ranked #5 in both.

The formula is scale-invariant by design: it does not matter whether FAISS gives
scores of 0.92 and 0.87 while BM25 gives 14.3 and 9.1.

---

### Cross-Encoder Reranking

**File:** `nodes/retrieval.py` → `reranker_node`

After RRF you have 8 candidate chunks. The reranker picks the best 4.

**Bi-encoder (what FAISS uses):**
```
encode(query) → vector_q
encode(doc)   → vector_d
score = cosine_similarity(vector_q, vector_d)
```
Fast — both vectors are precomputed. But accuracy suffers because query and document
are encoded independently, so context between them is lost.

**Cross-encoder:**
```
encode([query, doc] together) → single relevance score
```
Slow — must run inference for every (query, doc) pair. But highly accurate because
the model sees both texts simultaneously and can attend across them.

The pipeline uses both strategically:
- Bi-encoder (FAISS): retrieve 8 candidates cheaply from millions of chunks
- Cross-encoder: score only those 8 pairs with high accuracy

```python
# nodes/retrieval.py
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
pairs = [(query, doc.page_content) for doc in docs]
scores = reranker.predict(pairs)   # scores all 8 pairs in one batch
```

---

### Corrective RAG (CRAG)

**File:** `nodes/corrective.py`

Even after reranking, some retrieved chunks may be irrelevant. Corrective RAG
adds an explicit relevance filter before generation.

```
For each reranked doc:
  LLM grades it: "Is this doc relevant to the query? yes/no"
  
If ≥2 docs are relevant → use them, skip web search
If <2 docs are relevant → call Tavily web search as fallback
```

The grader prompt is deliberately simple and binary. Avoid asking the LLM to rate
on a scale — binary classification is faster, cheaper, and more reliable.

**Why 2 as the threshold?** One relevant doc is risky (the generator may hallucinate
to fill gaps). Three makes web fallback trigger too rarely. Two is the pragmatic
sweet spot for most use cases — adjust to your domain.

---

### Query Rewriting

**File:** `nodes/query.py` → `query_rewriter`

Users often write ambiguous queries, especially in multi-turn conversations:

```
Turn 1: "Tell me about the contract's payment terms."
Turn 2: "What about penalties?"   ← "penalties" for what? in what context?
```

The rewriter uses the chat history to resolve this:

```
Rewritten: "What are the penalty clauses for late payment in the contract?"
```

**Technique used: step-back prompting.** The prompt instructs the LLM to make the
query more explicit and self-contained, resolving all pronouns and implicit references
using context from history.

**Alternative: HyDE (Hypothetical Document Embeddings).** Instead of rewriting the
query, generate a hypothetical ideal answer and embed *that* as the search query.
Works well for academic corpora. Swap in by changing the `query_rewriter` prompt.

---

## 12. Suggested Learning Path

Work through these files in order. Read the code first, then the comments, then run it.

### Week 1 — LangGraph fundamentals

| Day | File | Goal |
|-----|------|------|
| 1 | `graph/state.py` | Understand the state schema. Add a new key and trace where it flows. |
| 2 | `graph/nodes/memory.py` | Simplest nodes. Get MongoDB running, verify load/save works. |
| 3 | `graph/nodes/query.py` | Understand classify + conditional routing. |
| 4 | `graph/graph.py` | Read the full graph wiring. Draw it by hand. |
| 5 | `app/main.py` + `api/routes.py` | Run the backend. Call `/api/sessions` with curl. |

### Week 2 — RAG techniques

| Day | File | Goal |
|-----|------|------|
| 6 | `db/vector_store.py` + `ingest.py` | Ingest a PDF. Inspect the FAISS index. |
| 7 | `nodes/retrieval.py` (dense + sparse) | Call each retriever separately. Compare results. |
| 8 | `nodes/retrieval.py` (RRF) | Understand the RRF formula. Change `k` and observe effect. |
| 9 | `nodes/retrieval.py` (reranker) | Compare ranked vs unranked results on the same query. |
| 10 | `nodes/corrective.py` | Find a query where the fallback triggers. Inspect the Tavily results. |

### Week 3 — Streaming + frontend

| Day | File | Goal |
|-----|------|------|
| 11 | `nodes/generator.py` | Understand `AsyncGenerator`. Call `generator_stream` in isolation. |
| 12 | `api/routes.py` (SSE) | Read the SSE event format. Test with `curl --no-buffer`. |
| 13 | `frontend/src/api/client.js` | Read `streamChat`. Understand the `ReadableStream` parsing. |
| 14 | `frontend/src/components/ChatWindow.jsx` | Trace optimistic UI + state updates per token. |
| 15 | `frontend/src/components/SessionSidebar.jsx` | Full feature: create, rename, delete sessions. |

---

## 13. Exercises — Go Deeper

These are ordered from easier to harder. Each one forces you to touch a new part
of the LangGraph API.

### Exercise 1 — Add a new state key

Add a `query_language: str` key to `GraphState`. Set it in `classify_query` using
a second LLM call (or regex). Log it in `generator` before building the prompt.

*What you learn:* how state keys flow through the graph; how to extend the schema.

---

### Exercise 2 — Add a summarise_context node

Insert a new node between `corrective_rag` and `generator` that summarises
`final_docs` into a single paragraph when there are more than 3 docs.

```python
async def summarise_context(state: GraphState) -> dict:
    if len(state["final_docs"]) <= 3:
        return {}  # pass through unchanged
    # ... LLM summarisation call ...
    return {"final_docs": [Document(page_content=summary)]}
```

Register it and add edges:
```python
g.add_node("summarise_context", summarise_context)
g.add_edge("corrective_rag",    "summarise_context")
g.add_edge("summarise_context", "generator")
```

*What you learn:* inserting nodes mid-graph; returning empty dict to pass through.

---

### Exercise 3 — Parallel LLM grading in corrective_rag

The current `corrective_rag` grades documents sequentially (one LLM call per doc).
Refactor it to use `asyncio.gather()` to grade all docs concurrently.

```python
import asyncio

async def corrective_rag(state: GraphState) -> dict:
    docs = state.get("reranked_docs", [])
    query = state.get("rewritten_query") or state["query"]

    results = await asyncio.gather(*[grade_document(query, doc) for doc in docs])
    relevant_docs = [doc for doc, ok in zip(docs, results) if ok]
    # ...
```

*What you learn:* async patterns in LangGraph nodes; performance profiling.

---

### Exercise 4 — Add a fallback node with conditional edge

Currently, if Tavily fails, `corrective_rag` falls back to the ungraded reranked
docs. Instead, route to a dedicated `web_search_node` and add a conditional edge
from `corrective_rag`:

```python
def route_after_corrective(state: GraphState) -> str:
    return "web_search" if state.get("needs_web_fallback") else "generator"

g.add_conditional_edges("corrective_rag", route_after_corrective, {
    "web_search": "web_search_node",
    "generator":  "generator",
})
g.add_edge("web_search_node", "generator")
```

*What you learn:* chaining conditional edges; structuring fallback flows.

---

### Exercise 5 — LangSmith tracing

Add LangSmith tracing without changing any graph code — just set environment variables:

```bash
# .env
LANGSMITH_API_KEY=your_key_here
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=langgraph-rag-chatbot
```

Make a few queries, then open the LangSmith dashboard. You will see a visual trace
of every node, its inputs/outputs, latency, and LLM token counts.

*What you learn:* observability in LangGraph; how to debug slow nodes.

---

### Exercise 6 — Use `graph.astream_events()` in the SSE endpoint

Replace the manual node-by-node execution in `api/routes.py` with LangGraph's
native streaming:

```python
async for event in rag_graph.astream_events(initial_state, version="v2"):
    if event["event"] == "on_chat_model_stream":
        token = event["data"]["chunk"].content
        if token:
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
```

`astream_events` yields structured events for every node start/end and every LLM
token. The `version="v2"` argument uses the more detailed event schema.

*What you learn:* LangGraph's native streaming API; event filtering; the difference
between `astream` (node-level) and `astream_events` (token-level).

---

### Exercise 7 — Add LangGraph checkpointing

Checkpointing lets you pause the graph mid-execution and resume it later — essential
for human-in-the-loop workflows. Add an in-memory checkpointer:

```python
from langgraph.checkpoint.memory import MemorySaver

def build_graph():
    g = StateGraph(GraphState)
    # ... nodes and edges ...
    checkpointer = MemorySaver()
    return g.compile(checkpointer=checkpointer)

# Invoke with a thread_id so the checkpointer can track this run
result = await rag_graph.ainvoke(
    initial_state,
    config={"configurable": {"thread_id": session_id}}
)
```

With a checkpointer attached, every node's output is saved. You can inspect the
graph's state at any point, re-run from any node, or add a human approval step.

*What you learn:* LangGraph's persistence layer; the `thread_id` concept; interrupt
and resume patterns.

---

*Happy building. The best way to learn LangGraph is to break something and fix it.*

---

## 14. Common Errors and How to Fix Them

This section documents the errors you *will* hit and exactly what they mean.
Read it before you start, then come back when something breaks.

### Error: `KeyError` inside a node

```
KeyError: 'rewritten_query'
```

**Why it happens:** A node tries to read `state["rewritten_query"]` but the key
was never set because a previous node returned `{}` or didn't run at all.

**Fix:** Use `.get()` with a default for any key that might be absent:

```python
# WRONG — crashes if key missing
query = state["rewritten_query"]

# RIGHT — safe fallback
query = state.get("rewritten_query") or state["query"]
```

As a rule, only `session_id` and `query` are guaranteed to be in the initial state.
Every other key should be read with `.get()`.

---

### Error: `InvalidUpdateError` — node returned unexpected keys

```
langgraph.errors.InvalidUpdateError: Expected dict with keys [...], got key 'xyz'
```

**Why it happens:** A node returned a key that is not defined in `GraphState`.

**Fix:** Every key you return from a node must be declared in the `GraphState`
TypedDict. Either add the key to `GraphState`, or remove it from the node's return.

```python
# GraphState has no 'debug_info' key → this crashes
async def my_node(state: GraphState) -> dict:
    return {"answer": "...", "debug_info": "..."}   # ← debug_info not in GraphState

# Fix: add to GraphState, or drop the key
```

---

### Error: Graph hangs and never finishes

**Why it happens (most common causes):**

1. **Missing edge to END** — a node has no outgoing edge and is not connected to
   `END`. The graph runs until it cannot proceed, then waits forever.

   ```python
   # WRONG — save_memory has no outgoing edge
   g.add_edge("generator", "save_memory")
   # forgot: g.add_edge("save_memory", END)
   ```

2. **Fan-out never fans-in** — you added two edges from one node but the merger
   node only has one incoming edge registered.

   ```python
   g.add_edge("query_rewriter", "dense_retriever")
   g.add_edge("query_rewriter", "sparse_retriever")
   g.add_edge("dense_retriever", "rrf_merger")
   # forgot: g.add_edge("sparse_retriever", "rrf_merger")
   # → sparse_retriever runs but rrf_merger never sees its results
   ```

**Fix:** Call `graph.get_graph().draw_mermaid()` to print a Mermaid diagram of
the graph structure and visually verify all edges:

```python
compiled = build_graph()
print(compiled.get_graph().draw_mermaid())
```

---

### Error: `compile()` raises `NodeNotFoundError`

```
langgraph.errors.NodeNotFoundError: Node 'my_node' not found
```

**Why it happens:** You referenced `"my_node"` in an `add_edge()` call but
forgot to `add_node()` it first, or there's a typo in the name string.

**Fix:** Every string used in `add_edge`, `add_conditional_edges`, or
`set_entry_point` must exactly match a string used in a prior `add_node` call.

```python
g.add_node("rrf_merger", rrf_merger)      # ← register with this exact string
g.add_edge("dense_retriever", "rrf_merger")  # ← must match exactly
```

---

### Error: async node never awaited / `RuntimeWarning: coroutine was never awaited`

**Why it happens:** You registered an async function as a node but called it
somewhere in your own code without `await`. LangGraph handles the await internally
when it executes nodes — you should never call node functions directly.

If you need to test a node in isolation:

```python
import asyncio

async def test():
    result = await load_memory({"session_id": "test123", ...})
    print(result)

asyncio.run(test())
```

---

### Error: SSE stream closes immediately / no tokens received

**Why it happens (most common causes):**

1. **CORS** — the frontend origin is not in `CORS_ORIGINS` in `.env`
2. **Buffering** — a reverse proxy (nginx, etc.) buffers the stream. Add
   `X-Accel-Buffering: no` header (already set in `api/routes.py`).
3. **Exception inside the generator** — if an exception is raised inside
   `event_stream()`, FastAPI closes the stream silently. Add a top-level
   `try/except` and yield an error event:

   ```python
   async def event_stream():
       try:
           # ... pipeline ...
       except Exception as e:
           yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
   ```

4. **Missing `await`** on an async node call inside the manual pipeline in
   `routes.py`. Every `await node_fn(state)` must have the `await`.

---

### Error: FAISS returns empty results

**Why it happens:** The vector store has not been initialised — `get_vector_store()`
returns `None` because no documents have been ingested yet.

**Fix:** Upload at least one document via `POST /api/ingest` before querying.
`similarity_search` in `vector_store.py` already handles the `None` case by
returning `[]`. The `sparse_retriever` also handles an empty corpus gracefully.

---

## 15. LangGraph Internals — What Actually Happens at Runtime

Understanding what LangGraph does under the hood helps you debug and extend it.

### How the graph executes

When you call `graph.ainvoke(state)`, LangGraph:

1. Creates a **pregel-style execution engine** (inspired by Google's Pregel graph
   processing framework).
2. Places the initial state into a **channel** — a shared memory slot for each
   state key.
3. Determines which nodes are ready to run (their dependencies are satisfied).
4. Runs ready nodes, collecting their return dicts.
5. Merges each return dict into the channels using a **reducer function**.
6. Determines the next set of ready nodes based on edges.
7. Repeats until `END` is reached.

The default reducer is a simple overwrite: the last node to write a key wins.
This is why the fan-out works — `dense_retriever` writes `dense_docs` and
`sparse_retriever` writes `sparse_docs`. They are different keys, so they do
not conflict. `rrf_merger` can safely read both after both nodes complete.

### Custom reducers with `Annotated`

For keys where you want a different merge strategy — like appending to a list
rather than overwriting — you can annotate the key with a custom reducer:

```python
from typing import Annotated
import operator

class GraphState(TypedDict):
    # Instead of overwriting, this key accumulates values with operator.add
    retrieved_docs: Annotated[List[Document], operator.add]
```

This is not used in this project (overwrite is correct for all our keys), but
it becomes essential when you have multiple nodes writing to the same key
and want to merge rather than replace.

### How `add_conditional_edges` works internally

```python
g.add_conditional_edges(
    "classify_query",
    route_after_classify,
    {"query_rewriter": "query_rewriter", "generator": "generator"},
)
```

LangGraph stores `route_after_classify` as a **conditional channel**. After
`classify_query` runs, LangGraph calls `route_after_classify(state)` and uses
the returned string to look up the next node in the mapping dict. The mapping
is just a dict literal — the string keys are what your router returns, the
string values are node names registered with `add_node`.

If you omit the mapping dict, LangGraph uses the router's return value directly
as the node name. This works but gives you no documentation of valid return values.

### The `END` sentinel

`END` is just a special string constant defined as `"__end__"` in LangGraph's
source. When a node's outgoing edge points to `END`, LangGraph stops execution
after that node and returns the accumulated state.

```python
from langgraph.graph import END
print(END)   # "__end__"
```

### Graph compilation validates the full DAG

`compile()` performs a topological sort of all nodes and edges. If the graph
has a cycle (node A → node B → node A), compilation raises an error. LangGraph
graphs must be **DAGs** (directed acyclic graphs) by default.

The exception: if you explicitly use LangGraph's **cycle** support by compiling
with `checkpointer` and using `interrupt_before` / `interrupt_after` — but that
is an advanced pattern for agentic loops.

---

## 16. Debugging Techniques

### Technique 1 — Print the graph as a Mermaid diagram

```python
# Run this once to verify your graph structure
from app.graph.graph import rag_graph
print(rag_graph.get_graph().draw_mermaid())
```

Output looks like:
```
graph TD;
    __start__([__start__]):::first
    load_memory([load_memory])
    classify_query([classify_query])
    ...
    __end__([__end__]):::last
    __start__ --> load_memory;
    load_memory --> classify_query;
    classify_query -.-> query_rewriter;
    classify_query -.-> generator;
```

Paste this into [mermaid.live](https://mermaid.live) to see a visual graph.
Dashed arrows (`-.->`) are conditional edges.

---

### Technique 2 — Trace every node with `astream`

Instead of `ainvoke`, use `astream` to see the state delta after each node:

```python
async for chunk in rag_graph.astream(initial_state):
    node_name = list(chunk.keys())[0]
    state_delta = chunk[node_name]
    print(f"\n{'='*40}")
    print(f"Node: {node_name}")
    for key, val in state_delta.items():
        preview = str(val)[:120] + "..." if len(str(val)) > 120 else str(val)
        print(f"  {key}: {preview}")
```

This prints exactly what each node returned, making it trivial to see which
node produced unexpected output.

---

### Technique 3 — Test nodes in complete isolation

Every node is just a Python async function. Test them without the graph:

```python
# test_nodes.py
import asyncio
from app.graph.nodes.retrieval import rrf_merger
from langchain_core.documents import Document

async def test_rrf():
    state = {
        "rewritten_query": "liability clauses",
        "dense_docs": [
            Document(page_content="doc A about liability", metadata={"source": "a.pdf"}),
            Document(page_content="doc B about payment",  metadata={"source": "b.pdf"}),
        ],
        "sparse_docs": [
            Document(page_content="doc C about clauses",  metadata={"source": "c.pdf"}),
            Document(page_content="doc A about liability", metadata={"source": "a.pdf"}),
        ],
    }
    result = await rrf_merger(state)
    print("RRF merged docs:")
    for doc in result["retrieved_docs"]:
        print(" -", doc.page_content[:60])

asyncio.run(test_rrf())
```

Running nodes in isolation is the fastest way to debug a specific behaviour
without waiting for the full 10-node pipeline to execute.

---

### Technique 4 — LangSmith tracing (best for production debugging)

Set these environment variables and every graph run is automatically traced:

```bash
LANGSMITH_API_KEY=your_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=rag-chatbot-dev
```

In the LangSmith UI you get:
- A visual timeline of every node
- Inputs and outputs for each node (expandable JSON)
- LLM call details: prompt, response, token counts, latency
- Error stack traces with full context
- The ability to replay any run

This is the single most powerful debugging tool for LangGraph applications.
Sign up at [smith.langchain.com](https://smith.langchain.com) — the free tier
covers thousands of traces per month.

---

### Technique 5 — Add a logging node

Insert a debug node anywhere in the graph without changing logic:

```python
async def debug_node(state: GraphState) -> dict:
    print(f"\n[DEBUG] After reranking:")
    print(f"  Query: {state.get('rewritten_query')}")
    print(f"  Docs ({len(state.get('reranked_docs', []))} total):")
    for i, doc in enumerate(state.get("reranked_docs", [])[:2]):
        print(f"    [{i}] {doc.page_content[:80]}...")
    return {}  # no state changes — pure side effect

# In graph.py:
g.add_node("debug", debug_node)
g.add_edge("reranker",      "debug")
g.add_edge("debug",         "corrective_rag")
# Remove the old edge: g.add_edge("reranker", "corrective_rag")
```

Because it returns `{}`, it passes through state unchanged. Remove it before
deploying to production.

---

## 17. LangGraph Patterns You'll Use Next

Once you've fully understood this project, these are the natural next patterns.

### Pattern: Human-in-the-Loop

Pause the graph mid-execution, wait for a human to approve or modify the state,
then resume. The canonical use case: before the generator runs, show the user
the retrieved docs and ask "are these the right sources?"

```python
from langgraph.checkpoint.memory import MemorySaver

graph = build_graph()
checkpointer = MemorySaver()
compiled = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["generator"],   # pause here
)

# First run — stops before generator
config = {"configurable": {"thread_id": "session_abc"}}
state = await compiled.ainvoke(initial_state, config=config)

# Human reviews state["reranked_docs"] here...

# Resume — picks up from where it stopped
final_state = await compiled.ainvoke(None, config=config)
```

### Pattern: Agentic Loop (ReAct)

A loop where the graph can call tools, observe results, and decide to call more
tools before generating a final answer. LangGraph supports cycles explicitly when
compiled with a checkpointer:

```python
def should_continue(state: GraphState) -> str:
    if state.get("tool_calls"):
        return "tools"     # loop back — more tool calls needed
    return "generator"     # done — generate final answer

g.add_conditional_edges("llm", should_continue, {
    "tools":     "tool_executor",
    "generator": "generator",
})
g.add_edge("tool_executor", "llm")   # cycle: tool → llm → tool → ...
```

### Pattern: Multi-Agent

Multiple compiled sub-graphs, each with their own state, coordinated by a
supervisor graph. One graph handles retrieval, another handles code execution,
another handles web browsing. The supervisor routes tasks to the right agent.

```python
retrieval_agent = build_retrieval_graph().compile()
code_agent      = build_code_graph().compile()

def supervisor_router(state):
    if "write code" in state["query"]:
        return "code_agent"
    return "retrieval_agent"

supervisor = StateGraph(SupervisorState)
supervisor.add_node("retrieval_agent", retrieval_agent)
supervisor.add_node("code_agent",      code_agent)
supervisor.add_conditional_edges("router", supervisor_router, {...})
```

### Pattern: Map-Reduce

Fan out to N dynamic nodes (one per document, per chunk, per item in a list),
run them all in parallel, then reduce the results:

```python
from langgraph.constants import Send

def map_documents(state: GraphState) -> List[Send]:
    # LangGraph's Send API: dynamically dispatch to a node for each item
    return [
        Send("grade_document", {"query": state["query"], "doc": doc})
        for doc in state["retrieved_docs"]
    ]

g.add_conditional_edges("reranker", map_documents, ["grade_document"])
g.add_edge("grade_document", "reduce_grades")
```

The `Send` API is LangGraph's way of dynamically creating edges at runtime —
essential for map-reduce patterns where the fan-out width is not known at
compile time.

---

## 18. How This Project Maps to the LangGraph Documentation

Use this as a cross-reference when reading the official docs at
[langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph).

| Official doc section | Where to see it in this project |
|---|---|
| "Define the graph state" | `graph/state.py` — `GraphState` TypedDict |
| "Define graph nodes" | `graph/nodes/*.py` — all node functions |
| "Build the graph" | `graph/graph.py` — `build_graph()` |
| "Compile the graph" | `graph/graph.py` — `g.compile()` at the bottom |
| "Conditional edges" | `graph/graph.py` + `nodes/query.py` — `route_after_classify` |
| "Fan-out / fan-in" | `graph/graph.py` — dual edges from `query_rewriter` |
| "Streaming" | `nodes/generator.py` + `api/routes.py` — SSE streaming |
| "Async support" | All nodes — every node is `async def` |
| "Human-in-the-loop" | Exercise 7 — checkpointer + `interrupt_before` |
| "Sub-graphs" | Described in Section 17, not implemented here |
| "Send API (map-reduce)" | Described in Section 17, not implemented here |

---

## 19. Quick Reference — LangGraph API Cheatsheet

```python
# ── Create a graph ────────────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END
g = StateGraph(YourState)

# ── Register nodes ────────────────────────────────────────────────────────────
g.add_node("node_name", node_function)       # function: (state) -> dict

# ── Set entry point ───────────────────────────────────────────────────────────
g.set_entry_point("first_node")

# ── Add edges ─────────────────────────────────────────────────────────────────
g.add_edge("from_node", "to_node")           # unconditional
g.add_edge("last_node", END)                 # terminal edge

g.add_conditional_edges(
    "source_node",
    router_fn,                               # (state) -> str
    {"return_val": "target_node", ...},      # mapping (optional)
)

# ── Compile ───────────────────────────────────────────────────────────────────
graph = g.compile()
graph = g.compile(checkpointer=MemorySaver())   # with persistence

# ── Invoke ────────────────────────────────────────────────────────────────────
result    = graph.invoke(state)                  # sync, returns final state
result    = await graph.ainvoke(state)           # async
config    = {"configurable": {"thread_id": "x"}}
result    = await graph.ainvoke(state, config)   # with thread (needs checkpointer)

# ── Stream ────────────────────────────────────────────────────────────────────
# Yields {node_name: state_delta} after each node
async for chunk in graph.astream(state):
    node_name = list(chunk.keys())[0]
    delta     = chunk[node_name]

# Yields granular events including LLM tokens
async for event in graph.astream_events(state, version="v2"):
    if event["event"] == "on_chat_model_stream":
        token = event["data"]["chunk"].content

# ── Inspect ───────────────────────────────────────────────────────────────────
print(graph.get_graph().draw_mermaid())          # Mermaid diagram
graph.get_graph().draw_png("graph.png")          # PNG (needs graphviz)

# ── State access (with checkpointer) ──────────────────────────────────────────
snapshot = graph.get_state(config)               # current state
history  = list(graph.get_state_history(config)) # all past states

# ── Human-in-the-loop ─────────────────────────────────────────────────────────
graph = g.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["node_name"],   # pause before this node
    interrupt_after=["node_name"],    # pause after this node
)
# Resume after human review:
await graph.ainvoke(None, config)    # None = use saved state

# ── Update state mid-run (human override) ─────────────────────────────────────
graph.update_state(config, {"query": "corrected query"})

# ── Dynamic fan-out with Send ─────────────────────────────────────────────────
from langgraph.constants import Send

def fan_out(state) -> List[Send]:
    return [Send("worker_node", {"item": x}) for x in state["items"]]

g.add_conditional_edges("splitter", fan_out, ["worker_node"])
```

---

## 20. What To Build Next

Now that you understand this codebase, here are concrete projects that each
add one significant new LangGraph concept:

**Project 2 — Research Agent**
Build a graph that searches the web, reads URLs, takes notes, and produces
a structured research report. Introduces: agentic loops, tool calling, dynamic
fan-out with `Send`, `astream_events` for real-time progress.

**Project 3 — Code Review Bot**
A multi-agent graph: one sub-graph reviews code style, one checks for bugs,
one suggests tests. A supervisor routes each file to the right agent and
aggregates results. Introduces: sub-graphs, supervisor patterns, parallel agents.

**Project 4 — Customer Support with Escalation**
A graph that handles customer messages, tries to resolve with RAG, escalates
to human if confidence is low. Uses `interrupt_before` to pause for human
review, and `update_state` to inject the human's response. Introduces:
human-in-the-loop, confidence scoring, escalation routing.

**Project 5 — Structured Data Extraction**
A graph that reads a PDF, extracts structured fields (dates, parties, amounts),
validates them against a schema, and retries extraction on validation failure.
Introduces: cycles/loops in LangGraph, structured output, retry logic.

---

*The graph is compiled. Start building.*
