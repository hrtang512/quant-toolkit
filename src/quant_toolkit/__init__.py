"""quant_toolkit: small, tested implementations of common quantitative methods."""

from . import divergence, linalg, montecarlo, optimize, options, volatility

__version__ = "0.1.0"

__all__ = ["divergence", "linalg", "montecarlo", "optimize", "options", "volatility", "__version__"]
