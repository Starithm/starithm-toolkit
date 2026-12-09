# Contributing

Thank you for helping. This toolkit grows through the analyses researchers actually use.

## Adding a tool

1. **Function:** put it in a module under `src/starithm_toolkit/`. It takes and returns plain data (an astropy Table
   from `load_photometry`, numbers, dicts). Its docstring gives the exact equations, the units, and the paper it
   implements.
2. **MCP tool:** expose it in `mcp_server.py` with `@mcp.tool(name="...")`. The tool's docstring is what the AI
   assistant reads, so say what each argument means and in what unit.
3. **Tests:** add them under `tests/` against values you can check: a published number, a synthetic curve with a
   known answer, or another package.
4. **Credit:** add yourself and the paper to the tool's docstring and to `CREDITS.md`.

## Rules

- **Sources stay attached.** A row's `source` (e.g. "GCN 45825") must survive your tool, so results can be cited.
- **No hidden network calls.** A tool that contacts an outside service says so in its docstring, makes as few
  requests as possible, and never loops over thousands of objects.
- **Dependencies:** check the licence first. They must be compatible with BSD-3-Clause; no AGPL or
  non-commercial licences.
- **Run the tests:** `pip install -e '.[dev]' && pytest`.

Open an issue first for anything large.
