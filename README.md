# sthir-sim — Claude Code ⇄ Manus AI ⇄ Parallel ⇄ open-weights models

This repo is set up so Claude Code can work alongside other AI systems:

- **Claude Code** stays your local/interactive coding agent (edits code, runs tests, manages git).
- **Manus AI** is reachable *from inside Claude Code* as a tool, so long-running or browser-heavy
  work (web research, JS-rendered scraping, report/PDF generation) can be offloaded to Manus
  while you keep coding.
- **Parallel** provides web search and deep research built for agents — sourced, cited, and
  schema-shaped answers rather than a page of links.
- **Open-weights models** — currently NVIDIA Nemotron and Thinking Machines' Inkling — are
  reachable the same way, for bulk text work or for inference that has to run on your own
  hardware.

The bridge in every case is the **Model Context Protocol (MCP)**: this repo ships a `.mcp.json`
that registers Manus and Parallel (their own hosted servers) plus one small model server per
open-weights model, all sharing [`tools/openmodel_mcp.py`](tools/openmodel_mcp.py).

## Division of labor

| Work | Who does it |
| --- | --- |
| Editing code, running tests, git, refactors | Claude Code |
| Quick factual lookup while coding | Claude Code's built-in `WebSearch` |
| Accurate sourced web research, structured extraction, deep research reports | Parallel |
| Long autonomous jobs with a sandbox, browsing, slide/PDF deliverables | Manus (via `create_task`) |
| Bulk/repetitive text generation, on-prem inference | Nemotron or Inkling (via `generate`) |
| Fine-tuning a model on your own simulation data | Inkling (via Tinker — outside this repo) |

---

# Manus AI

## 1. Get a Manus API key

1. Log in at [manus.im](https://manus.im) and open the **Dashboard → API** section.
2. Create an API key.
3. Export it in your shell (add to `~/.bashrc` / `~/.zshrc`):

   ```bash
   export MANUS_MCP_API_KEY="your-manus-api-key"
   ```

   The key is **never** committed — `.mcp.json` reads it from the environment.

## 2. Enable the MCP server in Claude Code

The project-scoped config is already in [`.mcp.json`](.mcp.json). When you open this repo with
Claude Code, it will prompt you once to approve the `manus-mcp` server (requires Node.js 18+;
it runs via `npx manus-mcp`).

Alternatively, register it user-wide (available in every project) with one command:

```bash
claude mcp add manus-mcp -s user -e MANUS_MCP_API_KEY="your-api-key" -- npx manus-mcp
```

Verify with `/mcp` inside Claude Code — you should see `manus-mcp` connected, exposing tools
such as `create_task` and webhook management.

## 3. Use them together

Example prompts to Claude Code once connected:

- *"Create a Manus task to research recent papers on stochastic thermodynamics simulators and summarize the top 5; meanwhile, scaffold the Python package here."*
- *"Offload to Manus: scrape the JS-rendered results table from <url> and save it as CSV; then write the loader for that CSV in this repo."*

Manus tasks run asynchronously in Manus's cloud sandbox. You can register a webhook (via the
MCP server's webhook tools) to get notified when a task finishes, or poll the task from the
Manus dashboard/API.

## The reverse direction: Manus working on this repo

Manus also has its own GitHub connector. If you want Manus to open PRs or read this repository
directly, connect GitHub inside the Manus app (Settings → Connectors) and point it at
`neesheallimatiel/sthir-sim`. Claude Code can then review/iterate on whatever Manus pushes.

---

# Parallel

## What it is

[Parallel](https://parallel.ai) (Parallel Web Systems, founded by former Twitter CEO Parag
Agrawal) builds web search and research APIs designed for agents rather than people. Its index
was built for LLM consumption from the start, and results come back with citations, supporting
excerpts, per-field reasoning, and calibrated confidence scores.

Unlike the other integrations here, **Parallel ships its own hosted MCP servers**, so there is no
code in this repo for it — just two entries in `.mcp.json`:

| Server | URL | What it's for |
| --- | --- | --- |
| `parallel-search` | `https://search.parallel.ai/mcp` | Real-time search and page extraction |
| `parallel-task` | `https://task-mcp.parallel.ai/mcp` | Deep research and dataset enrichment |

The Task MCP exposes four tools (including `createDeepResearch`) and runs work **asynchronously**
— you keep using Claude Code while a research task runs in the background, which is unusual for
MCP and is the main reason to prefer it over a blocking search call for anything substantial.

## Setup

Get an API key from [platform.parallel.ai](https://platform.parallel.ai). Both servers are
already registered in [`.mcp.json`](.mcp.json) as remote HTTP servers. On first use run `/mcp`
inside Claude Code and authenticate — the servers support OAuth, so Claude Code walks you through
it in the browser and no key needs to touch this repo.

> **Unverified:** Parallel also accepts a plain `PARALLEL_API_KEY` bearer token, which is what
> you'd want in CI or any headless environment where the OAuth flow can't run. The exact header
> spelling isn't reproduced here because their docs weren't reachable from the machine this was
> set up on — check [the MCP quickstart](https://docs.parallel.ai/integrations/mcp/quickstart)
> and add it under `headers` in `.mcp.json` if you need it.

## Parallel vs. Manus vs. built-in WebSearch

These overlap, and it's worth being blunt about where.

**Claude Code already has `WebSearch` and `WebFetch` built in.** For "what's the signature of this
API" they're fine and Parallel adds nothing. Reach for Parallel when accuracy and provenance
matter — a literature scan you'll cite, or a claim you need to defend — because citations,
excerpts, and confidence scores are the product, not a page of links.

**Manus is an agent; Parallel is infrastructure.** Manus has a sandbox and a browser, so it can
log in somewhere, run a script, and hand you a finished PDF. Parallel returns data. If the output
is a deliverable, that's Manus. If the output feeds your own pipeline or a schema you defined,
that's Parallel — and it's the better fit for turning a pile of papers into a structured table.

## Example prompts

- *"Use Parallel search to find the last three years of papers on stochastic thermodynamics simulators, then give me title, authors, method, and benchmark system as a table with citations."*
- *"Kick off a Parallel deep research task on numerical integrators for overdamped Langevin dynamics and their stability limits; keep scaffolding the package while it runs."*

---

# Open-weights models (Nemotron, Inkling)

## What they are, and what they are not

Both are **open-weights chat models**, and the same two caveats apply to each:

**Neither can replace Claude inside Claude Code.** Claude Code runs on Claude models; there is no
supported way to point the agent loop at a third-party endpoint. These are models you *call*, not
alternative drivers for this workflow.

**Neither is an agent like Manus.** Manus gives you an autonomous worker with its own cloud
sandbox and browser — you hand it a task and it goes away and does it. These give you tokens from
a chat-completions endpoint: nothing browses, nothing persists between calls, there is no task
queue. The useful question is "which model do I call for this subtask", not "which agent do I
delegate to".

What they add is the third slot Claude Code and Manus don't cover: **cheap, open, self-hostable
inference** for bulk work, second opinions from a different model family, and anything that must
stay on hardware you control.

| | Nemotron 3 (NVIDIA) | Inkling (Thinking Machines) |
| --- | --- | --- |
| Sizes | Nano 30B/3B active, Super 120B/12B, Ultra 550B/55B | Inkling 975B/41B active, Inkling-Small 276B/12B |
| Architecture | Hybrid Mamba-Transformer MoE | Transformer MoE |
| License | NVIDIA Open Model License | Apache 2.0 |
| Context | Up to 1M | Up to 1M (OpenRouter serves 524K) |
| Inputs | Text; Omni variant adds vision/audio | Text, images, audio |
| First-party API | Yes — build.nvidia.com | **No** — third-party providers only |
| Reasoning control | `off` / `low` / `full` via chat template | 7-level `reasoning_effort` |

The headline difference is strategic. NVIDIA ships Nemotron to sell inference on NVIDIA hardware,
so there is a first-party endpoint. Thinking Machines ships Inkling as a **base for
customization** — the pitch is fine-tuning it on your data via their Tinker platform, not serving
it — so there is no first-party pay-per-token chat endpoint at all. You get it from Hugging Face
weights or from OpenRouter, Together AI, Fireworks, Modal, Databricks, or Baseten.

That matters for a simulation repo: Inkling is the one you'd fine-tune on your own trajectories
or papers, and Nemotron is the one with the frictionless hosted endpoint.

## Setup

Export whichever keys you plan to use:

```bash
export NVIDIA_API_KEY="nvapi-..."        # from build.nvidia.com  -> nemotron
export OPENROUTER_API_KEY="sk-or-..."    # from openrouter.ai/keys -> inkling
```

Both servers are already registered in [`.mcp.json`](.mcp.json). They need only Python 3 — no pip
installs, no Node — and Claude Code will prompt once to approve each. Verify with `/mcp`; you
should see `nemotron` and `inkling`, each exposing `generate` and `list_models`.

A server whose key is unset simply fails its first call with a 401; it won't break the others.

## Model ids

| Server | Default `MODEL_ID` | Alternatives |
| --- | --- | --- |
| `nemotron` | `nvidia/nemotron-3-super-120b-a12b` | `nvidia/nemotron-3-nano-30b-a3b`, `nvidia/nemotron-3-ultra-550b-a55b` |
| `inkling` | `thinkingmachines/inkling` | `thinkingmachines/inkling-small` |

Override per call with the `model` argument, or per server via `NEMOTRON_MODEL` / `INKLING_MODEL`.

## Controlling reasoning

Both models expose controllable reasoning depth, but through **different request formats** —
Nemotron through `chat_template_kwargs` in its chat template, Inkling through a 7-level
`reasoning_effort` scalar. The server hides that difference: you always pass a `reasoning`
argument on one scale, and it renders into whichever dialect the endpoint expects.

```
none  minimal  low  medium  high  xhigh  max
```

`off` and `full` are accepted as aliases for `none` and `high`. The default is `high`. On the
Nemotron dialect the scale collapses to the three settings that model actually has: `none` and
`minimal` disable thinking, `low` uses low-effort thinking, and everything above uses full
thinking with an optional `reasoning_budget` cap.

Use `none` for mechanical work (reformatting, extraction) where thinking tokens are pure cost,
`low` for bulk work, and the top of the scale for genuinely hard reasoning.

## Running locally instead

Because the server speaks plain OpenAI-compatible HTTP, pointing it at your own hardware is a
config change with no code edits:

```bash
# self-hosted NIM container, vLLM, SGLang, or Ollama
export NEMOTRON_BASE_URL="http://localhost:8000/v1"
export NEMOTRON_MODEL="nvidia/nemotron-3-nano-30b-a3b"
```

The API key is optional when the endpoint is local. This is the configuration that matters for
simulation work under an NDA or on an air-gapped cluster: Claude Code keeps driving, and the bulk
token work happens on a machine you control. Inkling's Apache 2.0 license makes it the more
permissive of the two to redistribute in that setup.

## Adding another open-weights model

Copy a block in `.mcp.json`, change `MODEL_BASE_URL`, `MODEL_ID`, and the key. Set
`MODEL_REASONING` to `effort` if the endpoint takes a `reasoning_effort` scalar (most do) or
`nemotron` for Nemotron's chat-template style. No code changes needed.

## Known limitations

- **Text in, text out.** Inkling accepts images and audio and Nemotron has an Omni variant, but
  `generate` only sends a text message and returns text. Multimodal input would need
  content-part arrays.
- **No streaming.** Calls block until the full completion arrives; `MODEL_TIMEOUT` (default 300s)
  bounds them. Deep reasoning on a large model can approach that.
- **No conversation state.** Each call is independent. Pass context in the prompt.

## Example prompts

- *"Use the nemotron server's generate with reasoning=none to write one-line docstring summaries for every function in src/, then apply them."*
- *"Ask Inkling to independently derive the fluctuation-theorem check for this integrator at reasoning=max, then compare its derivation to mine and flag disagreements."*

## References

- Manus API docs: https://manus.im/docs/integrations/manus-api
- Claude Code MCP docs: https://code.claude.com/docs/en/mcp
- Manus MCP server: https://github.com/nanameru/Manus-MCP
- Parallel API overview: https://docs.parallel.ai/getting-started/overview
- Parallel MCP quickstart: https://docs.parallel.ai/integrations/mcp/quickstart
- Parallel Task MCP: https://docs.parallel.ai/integrations/mcp/task-mcp
- Nemotron catalog and API keys: https://build.nvidia.com
- NVIDIA NIM reasoning-model docs: https://docs.nvidia.com/nim/large-language-models/latest/reasoning-model.html
- Inkling announcement: https://thinkingmachines.ai/news/introducing-inkling/
- Inkling-Small announcement: https://thinkingmachines.ai/news/inkling-small/
- Inkling on OpenRouter: https://openrouter.ai/thinkingmachines/inkling
