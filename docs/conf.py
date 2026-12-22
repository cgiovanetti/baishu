"""Sphinx configuration for the baishu documentation."""

import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)

with open(os.path.join(ROOT, "baishu", "version.py")) as f:
    release = re.search(r'__version__ = "(.*)"', f.read()).group(1)
version = release

project = "baishu"
author = "Cara Giovanetti"
copyright = "2026, " + author

# The driver runs when it is imported (it reads PA_CONFIG and its other settings at module level), so autodoc cannot
# import it: its page shows its module docstring, read from the source.
with open(os.path.join(ROOT, "baishu", "profile_prod.py")) as f:
    _driver_doc = ast.get_docstring(ast.parse(f.read()))
os.makedirs(os.path.join(HERE, "generated"), exist_ok=True)
with open(os.path.join(HERE, "generated", "profile_prod_docstring.txt"), "w") as f:
    f.write(_driver_doc + "\n")

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

autosummary_generate = True
autodoc_default_options = {"members": True, "member-order": "bysource"}
autodoc_typehints = "description"
# the optional extras ([planck], [candl]), imported at module level by the likelihoods that use them
autodoc_mock_imports = ["clipy", "candl"]
napoleon_google_docstring = False
napoleon_numpy_docstring = True

myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 2

html_theme = "furo"
html_title = f"baishu {release}"
