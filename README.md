# AI Research Agent

A local-first AI research agent: ask a question, it plans searches, calls
tools through its **own custom MCP server**, and writes a cited markdown
brief. Runs with a local Ollama model or any OpenAI-compatible chat API.

Why this project exists:

- **Agents** are the most in-demand AI engineering work right now — hiring
  for agentic AI roles is up sharply year over year.
- **MCP** (Model Context Protocol) is how agents get tools: this repo builds
  a real MCP server instead of just talking about one.
- **Evals** are how agents are judged: a golden set of 10 questions and a
  scorer ship in the repo, and they run offline with no API key.

## Architecture

```
question
   |
   v
agent/cli.py  -->  ResearchAgent (plan -> tool -> observe -> answer)
   |                    |                 |
   |              LLM backends:     MCPToolSession (stdio)
   |              ollama / openai   |
   |              / stub            v
   |                      mcp_server/server.py  (FastMCP)
   |                         |  web_search  |  fetch_page
   |                         |  save_note   |  summarize_text
   v
output/<brief>.md   (+ guardrails: allowlist, write approval, citations)
```

## Quickstart

Python 3.10+.

```bash
git clone https://github.com/huzaifa-musharaf/ai-research-agent.git
cd ai-research-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Option A — local model with Ollama (no API key)

```bash
ollama pull qwen3:4b
ollama serve   # in another terminal
python -m agent.cli "What is the Model Context Protocol?" --auto
```

On a small GPU (e.g. 4 GB VRAM) the first call loads the model into VRAM
and each reply can take a few minutes — that is normal, not a hang. The
Ollama timeout defaults to 600 seconds per chat call; change it with
`OLLAMA_TIMEOUT` (seconds). The full live eval runs 10 questions, so give
it time; it now prints progress per question and keeps going if one
question fails.

### Option B — OpenAI-compatible API

```bash
export OPENAI_API_KEY="sk-..."
python -m agent.cli "What is the Model Context Protocol?" --auto --provider openai
# Any compatible endpoint works: export OPENAI_BASE_URL to point elsewhere.
```

### Option C — demo with no model at all

```bash
python -m agent.cli "What is the Model Context Protocol?" --auto --provider stub
```

`--auto` skips the interactive write-approval prompt; files can only ever
land in `output/`. Without `--auto`, the agent asks before writing each file.

## Tools (the custom MCP server)

| Tool | What it does |
| --- | --- |
| `web_search` | Searches DuckDuckGo (no API key), returns title / URL / snippet. |
| `fetch_page` | Fetches a URL, returns cleaned visible text. |
| `save_note` | Writes a markdown brief into `output/` only. |
| `summarize_text` | Extractive summary, works fully offline. |

Nothing in this repo sends email, posts to any service, or runs shell
commands. The agent loop is capped at 8 tool steps and a 180-second budget
per run.

## Tests and evals

```bash
pip install -r requirements-dev.txt
pytest -q
python -m evals.run            # offline, stub model + canned sources
python -m evals.run --live --provider ollama --model qwen3:4b
```

The eval harness scores each of the 10 golden questions on facts found,
citations present and steps used. Stub mode measures the agent loop, the
tools and the guardrails — not a live model's knowledge. Live scores need
a real model; see "Verified so far" below.

## Honest limits — what was verified, what was not

Verified on this machine (Python 3.12, 1 Dec 2026):

- `pytest`: 31 tests pass, no API key, no network (HTTP is mocked).
- MCP smoke test: the real server starts over stdio, lists all four tools,
  and `summarize_text` answers through the MCP client.
- Eval harness (stub mode, offline): 37/40 expected facts found (92%),
  10/10 runs with citations, 10/10 fully successful.
- CLI end-to-end with `--provider stub`: runs the full loop and writes a
  cited brief (see `examples/sample-brief.md`).
- The `web_search` tool was verified live against DuckDuckGo once during
  development (HTTP 200, real results parsed).

Not yet verified — needs a live model:

- No run with a real LLM (Ollama or OpenAI-compatible) has been done yet,
  so no live-model eval score exists. Run
  `python -m evals.run --live --provider ollama` once Ollama is serving
  `qwen3:4b` and compare with the stub baseline above.
- Live search results vary, so live-run briefs will differ from the sample.
  DuckDuckGo also sometimes serves a bot-check page instead of results
  (observed 1 Dec 2026, intermittent and query-dependent); `web_search`
  retries once and then reports the failure rather than silently returning
  nothing, and the run is marked failed.

## Licence

MIT — see `LICENSE`.
