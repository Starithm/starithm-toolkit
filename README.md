# starithm-toolkit

<!-- mcp-name: ai.starithm/toolkit -->

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25035040.svg)](https://doi.org/10.5281/zenodo.25035040)

Open-source analysis tools for transient light curves, with a **local MCP server** so an AI assistant can use them.
Runs on your machine. No sign-in, and nothing is sent to Starithm.

It works with any photometry: your own files, a paper's table, survey light curves. It also works with the
[Starithm MCP](https://starithm.ai/blog/posts/starithm-mcp-server), which serves values read from GCN Circulars,
each with its source and quote. The two split the work:

| | Starithm MCP (server, signed in) | starithm-toolkit (local, open source) |
|---|---|---|
| Does | the data: events, values from GCN Circulars with their quotes, light curves, positions | the analysis: decay and afterglow fits, extinction, rest frame and k-corrections, host offsets, your FITS frames, plots |
| Where | starithm.ai | your machine |

## Install

```bash
pip install starithm-toolkit              # Python package + the `starithm-toolkit-mcp` command
pip install 'starithm-toolkit[all]'       # also afterglow models (afterglowpy) and supernova templates (sncosmo)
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
| `load_photometry` | Reads photometry from a file path (CSV / ECSV / JSON), a table saved in the workspace, Starithm MCP output (`get_event_values`, `get_light_curve`) or a list of rows into one table: time after T0, band, magnitude or flux, error, limit, system, telescope, **source**. `t0_mjd` turns MJDs into times after T0. |
| `convert` | Converts AB magnitudes to and from mJy, and Vega to and from AB (Blanton & Roweis 2007 offsets). |
| `correct_extinction` | Corrects for Milky Way dust: m − A_band, where A_band = R_band × E(B−V)_SFD (Schlafly & Finkbeiner 2011, R_V = 3.1). E(B−V) is given, or looked up once from IRSA DUST. |
| `fit_decay` | Fits F ∝ t^−α, or a broken power law, with **emcee** posteriors. Returns medians with 16th / 84th percentiles, χ², the points used with their sources, and any upper limits the fit conflicts with. |
| `fit_afterglow` | Fits a physical forward-shock model with **afterglowpy** (Ryan et al. 2020): E0, θ_c, n0, p, ε_e, ε_B, θ_obs, top-hat or Gaussian jet. Fits optical, X-ray (as flux density) and radio together, which is what separates E0, n0, ε_e and ε_B; `bin_dex` merges a dense X-ray light curve in log time, `t_min_s` / `t_max_s` leave out early flares, `host_extinction` adds host-galaxy dust (SMC, Pei 1992). Best fit in seconds; emcee posteriors on request (top-hat, ~1 min). *Extra: `[afterglow]`.* |
| `rest_frame` | Absolute magnitudes, rest-frame times and L_ν for a power-law spectrum (K = −2.5 (1 − β) log10(1 + z), Hogg et al. 2002). |
| `k_correction` | Template k-corrections for supernovae and other spectral templates with **sncosmo** (Hsiao, SALT2, Nugent…). *Extra: `[sn]`; sncosmo downloads a template once and caches it.* |
| `distance` | Luminosity and angular-diameter distance, distance modulus, kpc per arcsec (Planck18). |
| `host_offset` | Offset from a candidate host: arcsec, position angle, kpc, host-normalised, and the chance-coincidence probability P_cc (Berger 2010). |
| `index_fits` / `find_fits` | Indexes the headers of your FITS images (read-only, headers only), then finds frames covering a position (WCS footprint), in a time range, filter or object. |
| `save_table` / `list_workspace` | Keeps tables in a local workspace (`$STARITHM_WORKSPACE`, default `~/starithm-workspace`) with a note and their sources, to use later by name. Plots go to its `plots/` folder. |
| `plot_light_curve` | Plots a light curve with a fit. `y="magnitude"`: magnitude against log time, limits as open triangles, a decay or afterglow fit, colours by filter family. `y="flux_density"`: mJy against days on log-log axes, every band from radio to X-ray spread apart with the factors in the legend (×2, /4, as afterglow papers do), and the afterglow model drawn at every band's frequency. Writes a PNG or PDF. |
| `plot_sed` | Spectra: flux density against frequency at chosen times, the afterglow model from radio to X-ray with the data taken near each time. Shows where the synchrotron breaks sit. |
| `plot_styles` | Journal figure formats the plot tools take as `style=`: MNRAS, A&A, AAS, Nature (single or double column), or your own `\the\columnwidth`. Sets width, serif / sans-serif font at 7–8 pt, inward ticks on all sides, a colour-blind-safe palette and 300 dpi; save as .pdf for vector output. |
| `xray_to_flux_density` | Turns integrated X-ray fluxes (e.g. Swift-XRT 0.3–10 keV, erg cm⁻² s⁻¹) into flux densities in mJy at one energy, for a power-law spectrum of photon index Γ that you give (and say where it came from). |
| `ztf_photometry` | ZTF light curve of a supernova, TDE or other transient from the ALeRCE broker (no account): alert detections, 5σ non-detection limits and, for objects from about 2023, ZTF forced photometry. Fetched from your machine, paced 3 s apart. |
| `atlas_forced_photometry` | ATLAS forced photometry at a position (whole sky, 2015 on) on **your own** ATLAS account: submits the job, waits, parses it into detections (S/N ≥ 3) and 3σ or 5σ upper limits, mid-exposure MJDs, the job id on every row. |
| `review_study` / `review_status` | Opens a local page to check every value a study used, next to its paper, and reads back the verdicts. See [Review a study](#review-a-study-before-trusting-it). |

### Your data with the Circulars

Give `data` a list of sources and they are plotted and fitted together, each point keeping where it came from:

> Plot my LT photometry (`lt_grb.csv`) of GRB 261007A with everything the Circulars report, flux density, MNRAS
> single column, with residuals and one symbol per telescope.

```python
data = [{"data": "lt_grb.csv", "label": "LT/IO:O", "own": True},   # your data: drawn filled, "this work"
        starithm_values]                                            # the Starithm MCP's get_event_values answer
```

To use only some of the data, say so ("only r and i", "leave out GCN 45835"): the plot and fit tools take a `select`
option (`{"bands": ["r", "i"], "exclude_sources": ["GCN 45835"]}`, also by time), and the caption records it.

**Interactive figures:** `html=True` (or a path ending in `.html`) writes a self-contained HTML file with checkboxes
for every filter, every source (each GCN Circular, your own files) and "this work", hover details for each point, and
the model following its filter. It works offline. *Extra: `[interactive]` (Plotly, MIT).*

The figure draws your points filled and the Circulars' open (one symbol per telescope and Circular with
`markers="source"`), shades the fit's 16–84 % posterior band, adds an observed − model panel with `residuals=True`,
and labels bands at the curve ends with `labels="edge"`. The tool's answer includes a draft caption to edit. Your
file is read on your machine and never sent anywhere.

### Survey light curves of supernovae and TDEs

For a supernova or TDE sample, fetch each object's survey photometry yourself, keeping its provenance:

> Get SN 2026gzf's ZTF light curve and its ATLAS forced photometry from 30 days before discovery, plot both.

- **ZTF via ALeRCE** (`ztf_photometry`, `starithm_toolkit.survey_photometry.ztf_photometry`): give the ZTF name (TNS
  and the Starithm MCP list it). No account. Credit ALeRCE (Förster et al. 2021, AJ 161, 242) and ZTF (Bellm et al.
  2019, PASP 131, 018002).
- **ATLAS forced photometry** (`atlas_forced_photometry`, `AtlasClient`): needs your own free account at
  [fallingstar-data.com/forcedphot](https://fallingstar-data.com/forcedphot/). Put the token in a local file and
  keep it private; never paste it into a chat:

  ```ini
  # ~/.config/starithm-toolkit/credentials.ini   (chmod 600; or set STARITHM_TOOLKIT_CONFIG to another path)
  [atlas]
  token = <your token, from the API page of the ATLAS server>
  # or: username = ... / password = ...
  ```

  The server is a volunteer-run queue: a job takes minutes. If it is not done within `max_wait_s`, the tool returns
  `task_url`; call it again with that to collect the result instead of submitting a new job. Keep the window to the
  transient (e.g. `mjd_min` 30 days before discovery, `mjd_max` a year after). Credit Tonry et al. 2018 (PASP 130,
  064505), Smith et al. 2020 (PASP 132, 085002) and Shingles et al. 2021 (TNS AstroNote 2021-7).

How the values are read: MJDs are **mid-exposure** (both services give the start of a 30 s exposure; +15 s). ATLAS:
a detection when uJy/duJy ≥ 3 (m = 23.9 − 2.5 log10 uJy), otherwise a 3σ (or `limit_sigma=5`) upper limit; rows with a
tphot error code are dropped and counted. ZTF alerts flagged dubious by ALeRCE are dropped; ZTF forced points below
S/N 3 become limits. Each answer has a `provenance` block (service, object or job id, rules, credit), and every row's
`source` names the service, so plots and fits keep it apart from your own data.

Politeness is built in: requests to a host go one at a time, at least 3 s apart; a 429 waits for Retry-After; a 403
or a challenge page stops all requests to that host for the session, with no retry.

### Review a study before trusting it

When your assistant runs a study with the Starithm MCP and this toolkit and writes a paper, check every value it used
before you trust the result. The assistant keeps a `values.json` beside the paper while it works, then calls
`review_study`; you get a local link (127.0.0.1 only):

- **left:** the paper PDF; **right:** one card per value, grouped by where the paper uses it (Figure 2, Table 1,
  Section 3), with its unit, band, time, event, and source: the GCN Circular or arXiv paper with the quote, the value
  marked in it, and a link (`gcn.nasa.gov/circulars/<n>`, `arxiv.org/abs/<id>`), or the model or file it came from;
- **click a card** and the value is found and highlighted in the PDF (on the page given in `values.json` first);
- **approve / wrong / unsure**, the right value when it is wrong, and a note. Keys: `j`/`k` move, `1` `2` `3` set the
  verdict, `0` clears it, `n` note, `f` next match in the PDF. Progress ("58 of 72 checked, 2 wrong") and filters
  (unchecked, wrong, unsure; by source).

Verdicts are saved at once to `review.json` next to `values.json`. `review_status` gives the assistant the wrong and
unsure values with your corrections and notes; it fixes the data, reruns, rebuilds the paper and `values.json`, and
asks you to look again. A value that changed since you checked it shows as changed and counts as unchecked.

Without an assistant: `python -m starithm_toolkit.review paper.pdf values.json`.

**For assistants:** while doing a study, write `values.json`, one entry per value the paper uses (measurements,
limits, redshifts, model numbers, assumptions), and call `review_study` before you call the study final. Keep ids
stable across reruns: verdicts are kept by id.

```json
{"study": {"title": "Kilonova limits from GCN Circulars"},
 "values": [
  {"id": "grb211106a-R-2.92d", "label": "VLT/FORS2 R limit", "value": 26.2, "unit": "Vega mag", "band": "R",
   "time": "2.92 d after T0", "event": "GRB 211106A", "quantity": "magnitude", "kind": "upper_limit",
   "source": {"type": "starithm", "circular": 31070, "quote": "down to R > 26.2 (Vega, preliminary calibration)"},
   "used_in": [{"where": "Table 1", "page": 4}, {"where": "Figure 1", "page": 3}]},
  {"id": "grb211106a-z-ferro", "label": "host photo-z", "value": 0.64, "event": "GRB 211106A", "kind": "measurement",
   "source": {"type": "paper", "arxiv": "2309.03000", "quote": "..."}, "used_in": ["Table 1"]},
  {"id": "h0", "label": "Hubble constant", "value": 67.7, "unit": "km/s/Mpc", "kind": "assumption",
   "source": {"type": "model", "name": "flat LCDM, Planck18"}, "used_in": ["Section 2"]}]}
```

| Field | |
|---|---|
| `id` | required; unique, stable across reruns |
| `value` | required; number or string (`"0.39–0.41"`); `error` optional (number or `[minus, plus]`) |
| `label`, `unit`, `band`, `time`, `event`, `quantity`, `notes` | text, all optional |
| `kind` | `detection`, `upper_limit`, `lower_limit`, `measurement`, `derived`, `parameter`, `assumption`, `other` |
| `source` | required: `type` = `starithm` (needs `circular`), `paper` (needs `arxiv`, `doi` or `url`), `model`, `file` or `other`; plus `quote` (verbatim), `url`, `name`, `file` |
| `used_in` | list of `{"where": "Table 1", "page": 4}` (page optional) or plain strings |
| `paper_text` | the value as printed, if it differs (`"26.2"` for 26.21); used to find it in the PDF |

The full JSON Schema is [`src/starithm_toolkit/review/values.schema.json`](src/starithm_toolkit/review/values.schema.json);
the checks run in Python with no extra dependencies and list every problem at once. The page uses a bundled copy of
PDF.js and makes no outside requests; the server serves only the paper, the values and its own files.

### In Python

```python
from starithm_toolkit import load_photometry, correct, fit_decay, plot_light_curve

t = load_photometry("my_photometry.csv")        # columns: t (s after T0), band, mag, mag_err, limit, system, telescope, source
t = correct(t, ebv_sfd=0.0206)
f = fit_decay(t, model="auto")
plot_light_curve(t, "lc.pdf", fit=f)
print(f["fit"])

from starithm_toolkit.afterglow import fit_afterglow   # pip install 'starithm-toolkit[afterglow]'
a = fit_afterglow(t, z=2.101)                          # best fit; posterior=True for emcee intervals
plot_light_curve(t, "afterglow.png", fit=a)
```

## Methods

- **Fits:** each band has its own normalisation and all bands share α. A break is kept only when BIC, with χ²
  scaled by χ²/dof, prefers it by more than 6. Upper limits are not fitted; each one is checked against the fit.
  Details are in the `starithm_toolkit.fit` docstring.
- **Afterglow models:** afterglowpy's forward shock with `SimpleSpec` (no synchrotron self-absorption, reverse shock
  or energy injection). θ_obs = 0 and ε_e = 0.1 are fixed by default (`fixed={}` frees them). Optical data alone
  constrain combinations of E0, n0, ε_e and ε_B, not each one; adding X-ray and radio separates them. Host dust is
  optional: a free A_B in the host frame with the SMC law of Pei (1992). The Lyman-α forest is not modelled: at high
  redshift, leave out bands blueward of Lyman-α.
- **Flux densities:** magnitudes as AB F_ν at the band's pivot frequency; integrated X-ray fluxes as F_ν at one energy
  for a power-law spectrum, F_ν(E0) = F · E0^−β / ∫E^−β dE · h with β = Γ − 1. The photon index is an assumption:
  every converted table records it and where it came from. In a joint fit, `bin_dex` bins dense bands in log time
  and keeps each bin's error floor.
- **Figure styles:** MNRAS widths from `mnras.cls` (244 pt column, 508 pt text). A&A (88 / 170 mm), AAS (88 / 185 mm)
  and Nature (89 / 183 mm) from their authors' guidance; for an exact fit pass `{"width_pt": <\the\columnwidth>}`.
  Colours: Okabe & Ito (2008). Files carry "starithm-toolkit <version>" in their metadata, never on the figure.
- **Rest frame and distances:** Planck18 (astropy), the same as the Starithm MCP.
- **Times:** all times are seconds after the event's T0. To compare with a decay index quoted in a circular, fit the
  same time window (`t_min_s` / `t_max_s`). Circulars usually quote one telescope over a short stretch.

## How to cite

Cite the toolkit with the metadata in [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button gives BibTeX
and APA), and the packages each tool builds on: [CREDITS.md](CREDITS.md) lists them with their papers (afterglowpy,
sncosmo, emcee, astropy, …). DOI for all versions: [10.5281/zenodo.25035040](https://doi.org/10.5281/zenodo.25035040) (v0.2.1: 10.5281/zenodo.25035041);
Zenodo gives each release its own DOI.

## Contributing

Contributions are welcome, especially analysis tools you use in your own papers: other afterglow codes, kilonova
models, photometric calibration, population and coincidence statistics. See [CONTRIBUTING.md](CONTRIBUTING.md). Every contributed tool carries its author and the paper it
implements.

## Licence

BSD-3-Clause. Built by [Starithm](https://starithm.ai).
