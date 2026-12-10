"""Sphinx configuration for the JMODE documentation."""

from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "JMODE"
author = "Du Nguyen and Panos Parpas"

extensions = ["myst_parser", "sphinx.ext.autodoc", "sphinx.ext.mathjax"]
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3
autodoc_member_order = "bysource"
exclude_patterns = ["_build"]

html_theme = "alabaster"
