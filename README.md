# sthir-sim — Claude Code ⇄ Manus AI integration

This repo is set up so Claude Code and Manus AI can work together:

- **Claude Code** stays your local/interactive coding agent (edits code, runs tests, manages git).
- **Manus AI** is reachable *from inside Claude Code* as a tool, so long-running or browser-heavy
  work (web research, JS-rendered scraping, report/PDF generation) can be offloaded to Manus
  while you keep coding.

The bridge is the **Model Context Protocol (MCP)**: this repo ships a `.mcp.json` that registers
a Manus MCP server, which calls the official Manus API.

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

## References

- Manus API docs: https://manus.im/docs/integrations/manus-api
- Claude Code MCP docs: https://code.claude.com/docs/en/mcp
- Manus MCP server: https://github.com/nanameru/Manus-MCP
