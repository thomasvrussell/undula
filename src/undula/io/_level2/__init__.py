"""The pieces of `undula.io.level2`.

``exposure`` (reading an exposure, its masks and its noise), ``placement``
(placing it on the tile), ``stamps`` (reading and preparing PSF stamps),
``transfers`` (the PSF grids, the WCS calibration and the transfer builders)
and ``products`` (units and the product files).  `undula.io.level2`
re-exports every public name and the private helpers listed in level2.py; the
others are reached as `undula.io.level2.<piece>.<name>`.  This package imports
nothing itself.
"""
