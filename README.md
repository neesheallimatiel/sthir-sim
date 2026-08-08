# sthir-sim — Claude Code ⇄ Manus AI ⇄ NVIDIA Nemotron

This repo is set up so Claude Code can work alongside other AI systems:

- **Claude Code** stays your local/interactive coding agent (edits code, runs tests, manages git).
- **Manus AI** is reachable *from inside Claude Code* as a tool, so long-running or browser-heavy
  work (web research, JS-rendered scraping, report/PDF generation) can be offloaded to Manus
  while you keep coding.
- **NVIDIA Nemotron** is reachable the same way, as a raw open-weights model you can call for
  bulk text work — or self-host on your own GPU when data can't leave the machine.

The bridge in both cases is the **Model Context Protocol (MCP)**: this repo ships a `.mcp.json`
that registers a Manus MCP server (calling the official Manus API) and a small Nemotron MCP
server (in [`tools/nemotron_mcp.py`](tools/nemotron_mcp.py)).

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

Typical division of labor in a Claude Code session:

| Work | Who does it |
| --- | --- |
| Editing code, running tests, git, refactors | Claude Code |
| Long autonomous research, live web browsing, slide/PDF deliverables | Manus (via `create_task`) |
| Bulk/repetitive text generation, offline or on-prem inference | Nemotron (via `nemotron_generate`) |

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

# NVIDIA Nemotron

## What Nemotron actually is (and isn't)

Nemotron is NVIDIA's family of **open-weights** models, currently the Nemotron 3 generation:
Nano (~30B total / 3B active), Super (120B total / 12B active) and Ultra (550B total / 55B
active), all hybrid Mamba-Transformer Mixture-of-Experts designs, published under the permissive
**NVIDIA Open Model License** with weights and training data on Hugging Face.

Two things follow, and they shape how it fits here:

**It is not a replacement for Claude inside Claude Code.** Claude Code runs on Claude models;
there is no supported way to point the agent loop at a Nemotron endpoint. So Nemotron is not an
alternative *driver* for this workflow — it's a model you call.

**It is not an agent like Manus either.** Manus gives you an autonomous worker with its own cloud
sandbox and browser; you hand it a task and it goes away and does it. Nemotron gives you tokens
from a chat-completions endpoint. Nothing runs a browser, nothing persists between calls, and
there is no task queue. Comparing it to Manus is a category error — the useful comparison is
"which model do I call for this subtask", not "which agent do I delegate to".

Where it earns its place is the third slot: **cheap, open, self-hostable inference.** Bulk work
across many files, synthetic data generation, a second opinion from a different model family, or
anything that must run on your own hardware because the data can't leave it.

## Setup

Get a key from [build.nvidia.com](https://build.nvidia.com) and export it:

```bash
export NVIDIA_API_KEY="nvapi-..."
```

The `nemotron` server is already registered in [`.mcp.json`](.mcp.json). It needs only Python 3
— no pip installs, no Node — and Claude Code will prompt once to approve it. Verify with `/mcp`;
you should see `nemotron` exposing `nemotron_generate` and `nemotron_list_models`.

To register it user-wide instead:

```bash
claude mcp add nemotron -s user -e NVIDIA_API_KEY="nvapi-..." -- python3 /path/to/sthir-sim/tools/nemotron_mcp.py
```

## Choosing a model

| Model id | Shape | Good for |
| --- | --- | --- |
| `nvidia/nemotron-3-nano-30b-a3b` | 30B total, 3B active | Fast local inference; fits a single GPU |
| `nvidia/nemotron-3-super-120b-a12b` | 120B total, 12B active | Default here — the balance point |
| `nvidia/nemotron-3-ultra-550b-a55b` | 550B total, 55B active | Hardest reasoning tasks |

Override per call with the `model` argument, or globally via `NEMOTRON_MODEL`.

## Controlling reasoning

Nemotron 3 is a controllable-reasoning model: the same model and endpoint serve all modes, and
only the request body changes. The `reasoning` argument maps to that:

- `off` — no chain of thought. Use for mechanical work (reformatting, extraction) where thinking
  tokens are pure cost.
- `low` — brief chain of thought. The usual default for bulk work.
- `full` — unrestricted thinking, optionally capped with `reasoning_budget`.

## Running it locally instead

Because the server speaks plain OpenAI-compatible HTTP, pointing it at your own hardware is a
one-line change — no code edits:

```bash
# self-hosted NIM container, vLLM, or Ollama
export NEMOTRON_BASE_URL="http://localhost:8000/v1"
export NEMOTRON_MODEL="nvidia/nemotron-3-nano-30b-a3b"
```

`NVIDIA_API_KEY` is optional when the endpoint is local. This is the configuration that matters
for simulation work under an NDA or on an air-gapped cluster: Claude Code keeps driving, and the
bulk token work happens on a machine you control.

## Example prompts

- *"Use nemotron_generate with reasoning=off to write one-line docstring summaries for every function in src/, then apply them."*
- *"Ask Nemotron to independently derive the fluctuation-theorem check for this integrator, then compare its derivation to mine and flag disagreements."*

## References

- Manus API docs: https://manus.im/docs/integrations/manus-api
- Claude Code MCP docs: https://code.claude.com/docs/en/mcp
- Manus MCP server: https://github.com/nanameru/Manus-MCP
- Nemotron model catalog and API keys: https://build.nvidia.com
- NVIDIA NIM reasoning-model docs: https://docs.nvidia.com/nim/large-language-models/latest/reasoning-model.html
- Nemotron developer hub: https://github.com/NVIDIA-NeMo/Nemotron
