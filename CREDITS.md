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
