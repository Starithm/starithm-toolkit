# starithm-toolkit

<!-- mcp-name: ai.starithm/toolkit -->

Open-source analysis tools for transient light curves, with a **local MCP server** so an AI assistant can use them.
Runs on your machine. No sign-in, and nothing is sent to Starithm.

It works with any photometry: your own files, a paper's table, survey light curves. It also works with the
[Starithm MCP](https://starithm.ai/blog/posts/starithm-mcp-server), which serves values read from GCN Circulars,
each with its source and quote. The two split the work:

| | Starithm MCP (server, signed in) | starithm-toolkit (local, open source) |
|---|---|---|
| Does | the data: events, values from GCN Circulars with their quotes, light curves, positions | the analysis: fits, Galactic extinction, unit conversions, plots |
| Where | starithm.ai | your machine |

## Install

```bash
pip install starithm-toolkit          # Python package + the `starithm-toolkit-mcp` command
```

### As an MCP server

Add it to your MCP client, for example Claude Desktop's `claude_desktop_config.json`:

```json
{ "mcpServers": { "starithm-toolkit": { "command": "starithm-toolkit-mcp" } } }
```

Then ask your assistant, for example:

> Get GRB 261007A's optical values from Starithm, correct them for Galactic extinction, fit the decay and plot it.

The assistant passes the Starithm MCP's rows to this toolkit's tools.

| Tool | What it does |
|---|---|
| `load_photometry` | Reads photometry from a file path (CSV / ECSV / JSON), Starithm MCP output (`get_event_values`, `get_light_curve`) or a list of rows into one table: time after T0, band, magnitude or flux, error, limit, system, telescope, **source**. |
| `convert` | Converts AB magnitudes to and from mJy, and Vega to and from AB (Blanton & Roweis 2007 offsets). |
| `correct_extinction` | Corrects for Milky Way dust: m − A_band, where A_band = R_band × E(B−V)_SFD (Schlafly & Finkbeiner 2011, R_V = 3.1). E(B−V) is given, or looked up once from IRSA DUST. |
| `fit_decay` | Fits F ∝ t^−α, or a broken power law, with **emcee** posteriors. Returns medians with 16th / 84th percentiles, χ², the points used with their sources, and any upper limits the fit conflicts with. |
| `plot_light_curve` | Plots magnitude against log time after T0, with limits as open triangles and the fit. Writes a PNG or PDF. |

### In Python

```python
from starithm_toolkit import load_photometry, correct, fit_decay, plot_light_curve

t = load_photometry("my_photometry.csv")        # columns: t (s after T0), band, mag, mag_err, limit, system, telescope, source
t = correct(t, ebv_sfd=0.0206)
f = fit_decay(t, model="auto")
plot_light_curve(t, "lc.pdf", fit=f)
print(f["fit"])
```

## Methods

- **Fits:** each band has its own normalisation and all bands share α. A break is kept only when BIC, with χ²
  scaled by χ²/dof, prefers it by more than 6. Upper limits are not fitted; each one is checked against the fit.
  Details are in the `starithm_toolkit.fit` docstring.
- **Times:** all times are seconds after the event's T0. To compare with a decay index quoted in a circular, fit the
  same time window (`t_min_s` / `t_max_s`). Circulars usually quote one telescope over a short stretch.

## Contributing

Contributions are welcome, especially analysis tools you use in your own papers: k-corrections, afterglow models,
host offsets. See [CONTRIBUTING.md](CONTRIBUTING.md). Every contributed tool carries its author and the paper it
implements.

## Licence

BSD-3-Clause. Built by [Starithm](https://starithm.ai).
