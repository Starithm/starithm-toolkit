"""starithm-toolkit: open-source analysis tools for transient light curves, and a local MCP server.

    from starithm_toolkit import load_photometry, fit_decay, plot_light_curve, correct, rest_frame, host_offset
    from starithm_toolkit.afterglow import fit_afterglow      # pip install 'starithm-toolkit[afterglow]'
    from starithm_toolkit.fits_index import index_fits, find_fits
"""
__version__ = "0.3.1"

from .convert import ab_to_vega, band_frequency, band_key, flux_to_mjy, mag_to_mjy, mjy_to_mag, vega_to_ab  # noqa: F401
from .dust import a_band, correct, irsa_ebv  # noqa: F401
from .fit import fit_decay  # noqa: F401
from .host import galaxy_density, host_offset  # noqa: F401
from .photometry import load_photometry, to_rows  # noqa: F401
from .plot import plot_light_curve  # noqa: F401
from .restframe import distance, k_correction_template, k_powerlaw, rest_frame  # noqa: F401
from .workspace import list_workspace, save_table, workspace_dir  # noqa: F401
