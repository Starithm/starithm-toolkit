"""starithm-toolkit: open-source analysis tools for transient light curves, and a local MCP server.

    from starithm_toolkit import load_photometry, fit_decay, plot_light_curve, correct, a_band
"""
__version__ = "0.1.0"

from .convert import ab_to_vega, band_key, mag_to_mjy, mjy_to_mag, vega_to_ab  # noqa: F401
from .dust import a_band, correct, irsa_ebv  # noqa: F401
from .fit import fit_decay  # noqa: F401
from .photometry import load_photometry, to_rows  # noqa: F401
from .plot import plot_light_curve  # noqa: F401
