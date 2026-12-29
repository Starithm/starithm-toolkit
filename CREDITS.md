# Credits

- Starithm: the toolkit (photometry loading, conversions, Galactic extinction, emcee decay fits, rest frame,
  host offsets, FITS indexing, workspace, plots, MCP server).

Built on, with thanks:
- **afterglowpy**, Geoffrey Ryan et al. (Ryan et al. 2020, ApJ 896, 166), MIT licence: the afterglow models.
- **PDF.js** (pdfjs-dist 6.5.438, Mozilla, Apache-2.0): the paper viewer of the review screen, bundled unmodified
  in `review/static/vendor/pdfjs/` with its LICENSE (legacy `pdf.min.mjs` and `pdf.worker.min.mjs` only); the
  text-layer CSS is adapted from its `pdf_viewer.css`.
- **Plotly** (MIT licence): interactive HTML figures (optional extra `[interactive]`).
- **Colour-blind-safe palette:** Okabe & Ito (2008), Color Universal Design.
- **Host extinction:** the SMC curve of Pei (1992, ApJ 395, 130), implemented from the paper's fit formula.
- **sncosmo**, Kyle Barbary and the SNCosmo developers, BSD-3-Clause: spectral templates and bandpasses.
- **emcee**, Foreman-Mackey et al. 2013, MIT licence: posterior sampling.
- **astropy** (BSD-3-Clause): tables, FITS, WCS, cosmology. **NumPy**, **SciPy**, **Matplotlib**.

Data services the survey-photometry tools fetch from (on the user's machine; cite them when you use their data):
- **ALeRCE** broker ZTF API (Förster et al. 2021, AJ 161, 242) and the **Zwicky Transient Facility** (Bellm et al.
  2019, PASP 131, 018002).
- **ATLAS forced photometry server** (Tonry et al. 2018, PASP 130, 064505; Smith et al. 2020, PASP 132, 085002;
  Shingles et al. 2021, TNS AstroNote 2021-7), on the user's own account.
