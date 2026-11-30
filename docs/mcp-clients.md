# Using this server from any MCP client

Same drill as the other HEP-KE servers - see
[the library site](https://hep-ke.github.io/hep-mcp-servers/#connect) for
per-app configs, tunnels and hosting options. Only the name and port differ
here, plus one prerequisite: run `uv run python scripts/setup_prymordial.py`
once before the first launch.

## The two facts every config needs

1. **stdio launch command**: `/ABS/PATH/TO/bbn-mcp-server/run_server.sh`
   (it `cd`s into the repo and runs `python -m mcp_server` with this server's
   own `.venv`, created by `uv sync`).
2. **HTTP endpoint**: run `./run_server.sh --transport streamable-http
   --port 8006` in a terminal; clients connect to `http://127.0.0.1:8006/mcp`.
   8006 is the default from `[tool.mcp-server].port` (it was 8003 before the
   HEP-KE standard; pass `--port 8003` if an existing deployment needs it).

## Claude Code

A project config (`.mcp.json`) is checked into this repo: `cd` here and run
`claude`. Or add it yourself:

```bash
claude mcp add bbn -- /ABS/PATH/TO/bbn-mcp-server/run_server.sh
claude mcp add --transport http bbn http://127.0.0.1:8006/mcp  # server already running
```

## Claude desktop app / Codex / Cursor

```json
{
  "mcpServers": {
    "bbn": {
      "command": "/ABS/PATH/TO/bbn-mcp-server/run_server.sh",
      "args": ["--transport", "stdio"]
    }
  }
}
```

## Port convention across the HEP-KE servers

8000 starter, 8001 spectra, 8002 gaia, 8003 cosmic, 8004 desc,
8005 lattice, **8006 bbn**, 8007 sterile-nu-bbn, 8008 inelastic-dm,
8010-8014 data servers.

Distinct ports are mandatory (each server clears its own port on startup).
Every server has its own `.venv`, so the shared package names (`tools`,
`mcp_server`) never collide.

For serving beyond localhost (`MCP_PUBLIC=1`, tunnels, persistent hosting,
`MCP_OUTPUT_ROOT`/`MCP_ARTIFACT_URL`), see `mcp_server/README.md` - the
wrapper is identical across servers.
