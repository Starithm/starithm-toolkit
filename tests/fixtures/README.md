# Test fixtures (no network in tests)

- `alerce_ZTF19aapreis_lightcurve.json`: ALeRCE `/ztf/v1/objects/ZTF19aapreis/lightcurve` (AT 2019dsg), fetched
  2026-12-29, detection fields trimmed to the ones the parser reads; one detection duplicated with `dubious: true`
  to test the cut.
- `alerce_ZTF25abkwytp_forced_photometry.json`: ALeRCE `/v2/lightcurve/forced-photometry/ZTF25abkwytp` (SN 2025vaw),
  fetched 2026-12-29, `extra_fields` trimmed.
- `atlas_forced_sample.txt`: **synthetic** rows in the column layout of the ATLAS forced-photometry output
  description (https://fallingstar-data.com/forcedphot/resultdesc/: `###MJD m dm uJy duJy F err chi/N RA Dec x y maj
  min phi apfit mag5sig PA_DEG Sky Obs`; the page shows no sample file). Rows: two o-band and one c-band detections,
  a low-S/N point, a negative flux, a tphot error (err=3) and duJy=0 (both dropped).
