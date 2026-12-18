# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

"""Color Palette
Primary (Sky Blue)
    #00AEEF
    Bright sky blue for branding focus
Accent 1
    #0077B6
    Deeper blue for headers/navs
Accent 2
    #90E0EF
    Soft sky tint for backgrounds
Background
    #F4FAFD
    Very light blue-white background
Text (Dark)
    #023047
    Almost black with blue undertone
Text (Light)
    #FFFFFF
    For light-on-dark components
Link
    #219EBC
    Soft blue for hyperlinks

"""

import os
import sys
from pathlib import Path

import sphinx_autosummary_accessors

sys.path.insert(0, os.path.abspath("../../src"))
sys.path.insert(0, os.path.abspath("./_extensions"))

DOCS_VERSION = os.environ.get("DOCS_VERSION", "experimental")
DOCS_BASE_URL = "https://exfab.github.io/PhenoTypic"
VERSION_MATCH = "dev" if DOCS_VERSION == "experimental" else DOCS_VERSION

# Register ipython2 as an alias for ipython3 to suppress warnings in old notebooks
from pygments.lexers import get_lexer_by_name

try:
    # Try to register ipython2 as ipython3
    from sphinx.highlighting import lexers

    lexers["ipython2"] = get_lexer_by_name("ipython3")
except Exception:
    # If that fails, just use python3
    pass

project = "PhenoTypic"
copyright = "2025, ExFAB BioFoundry"
author = "Alexander Nguyen"

# Variables
github_url = "https://github.com/exfab/PhenoTypic"

# Logo/brand assets live in phenotypic/_assets/logos (single source of truth).
# Resolve the version AND the logo paths from the installed package. Absolute
# paths are intentional: pydata_sphinx_theme's copy_logo_images joins srcdir
# with the given path (an absolute path wins) and copies the file flat into the
# output _static/ dir, where the theme then references it by basename. So
# html_static_path stays ["_static"] and the logos need not live under docs/.
try:
    import phenotypic

    version = str(phenotypic.__version__)
    _PKG_LOGOS = Path(phenotypic.__file__).resolve().parent / "_assets" / "logos"
    LIGHT_LOGO_PATH = str(_PKG_LOGOS / "400x150" / "light_logo_exfab.svg")
    DARK_LOGO_PATH = str(_PKG_LOGOS / "400x150" / "gradient_logo_exfab.svg")
except ImportError:
    version = "0.1.0"  # Default version if PhenoTypic is not installed
    LIGHT_LOGO_PATH = ""  # package absent -> no logo (theme skips falsy paths)
    DARK_LOGO_PATH = ""
release = version

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autosummary",
    "sphinx.ext.coverage",
    "sphinx.ext.doctest",
    "sphinx.ext.ifconfig",
    "sphinx.ext.autosectionlabel",
    "nbsphinx",
    "sphinx_autosummary_accessors",
    "sphinx_design",
    "class_members",
    "measurements_ref",
    "sphinx_togglebutton",
    "myst_parser",
    "operation_members",
    "typehint_formatter",
]

autosummary_generate = True
# autosummary_imported_members = True

# Tell Sphinx that autosummary-generated pages are the canonical documentation
# This prevents duplicate object warnings and ensures cross-references point to
# the autosummary pages (with toctree) instead of automodule anchors (without toctree)
autosummary_ignore_module_all = False

autodoc_default_options = {
    "members"          : True,  # Document class members
    "undoc-members"    : True,  # Include undocumented members
    "private-members"  : False,  # Include private members (e.g., `_method`)
    "show-inheritance" : True,  # Show class inheritance in docs
    "inherited-members": True,  # Include inherited members
    # 'member-order'     : 'bysource',
}

autodoc_typehints = "both"
autodoc_typehints_format = "short"
autodoc_member_order = "groupwise"

# Map type abbreviations used in code to their full module paths
autodoc_type_aliases = {
    "pd.DataFrame": "pandas.DataFrame",
    "pd.Series"   : "pandas.Series",
    "np.ndarray"  : "numpy.ndarray",
    "plt.Axes"    : "matplotlib.axes.Axes",
    "plt.Figure"  : "matplotlib.figure.Figure",
}

templates_path = ["_templates", sphinx_autosummary_accessors.templates_path]

# Suppress specific warnings
suppress_warnings = [
    "toc.not_readable",  # Suppress warnings about documents not in toctree
    "autosectionlabel.*",  # Suppress duplicate label warnings
    "ref.class",  # Suppress unresolvable class reference warnings (external types)
]

# Exclude patterns - don't process these files/directories
exclude_patterns = [
    "_build",
    "**.ipynb_checkpoints",
    "**/auto_examples",
    "_legacy",
    "how_to/notebooks/growth_curves.ipynb",
    # Prose the Measurements Overview includes; not a page of its own.
    "measurements_ref/_*.md",
]

# nbsphinx configuration
nbsphinx_execute = "auto"
nbsphinx_allow_errors = False
nbsphinx_kernel_name = "python3"
nbsphinx_timeout = 1800

# Fix for deprecated ipython2 lexer in Jupyter notebooks
# Map ipython2 to python3 for syntax highlighting
highlight_language = "python3"
pygments_style = "sphinx"

# myst_nb configuration
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "substitution",
    "tasklist",
]
myst_nb_output_stderr = "remove"

# Disable strict HTML5 assertion for broken references
html5_writer = True

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# Themes: 'sphinxawesome_theme', 'furo', 'pydata_sphinx_theme'
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_css_files = [
    "custom.css",
    "sidebar-resize.css",
    "measurements-table.css",
]
# Loaded in <head> without defer on purpose: it applies a stored sidebar width
# before the body renders, then installs the drag handles on DOMContentLoaded.
html_js_files = [
    "sidebar-resize.js",
    # The Measurements tables' search, filters and drawer; inert on other pages.
    ("measurements-table.js", {"defer": "defer"}),
]

if html_theme == "pydata_sphinx_theme":
    html_title = "PhenoTypic"
    html_logo = LIGHT_LOGO_PATH or None
    html_theme_options = {
        "logo"                       : {
            "alt_text"   : "PhenoTypic",
            "link"       : "index",
            "image_light": LIGHT_LOGO_PATH,
            "image_dark" : DARK_LOGO_PATH,
        },
        "icon_links"                 : [
            {
                "name": "GitHub",
                "url" : github_url,
                "icon": "fa-brands fa-github",
            }
        ],
        "use_edit_page_button"       : False,
        "show_toc_level"             : 3,
        "navigation_with_keys"       : True,
        "show_prev_next"             : False,
        "navbar_end"                 : ["version-switcher", "theme-switcher",
                                        "navbar-icon-links"],
        "switcher"                   : {
            "json_url"     : f"{DOCS_BASE_URL}/versions.json",
            "version_match": VERSION_MATCH,
        },
        "check_switcher"             : False,
        "show_version_warning_banner": True,
    }
    html_baseurl = f"{DOCS_BASE_URL}/{DOCS_VERSION}/"

# Napoleon Settings
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = False
napoleon_use_param = True
napoleon_use_rtype = True

# Type aliases for cleaner documentation
python_type_aliases = {
    "matplotlib.axes._axes.Axes": "matplotlib.axes.Axes",
    "matplotlib.figure.Figure"  : "matplotlib.figure.Figure",
    # Common abbreviations
    "np.ndarray"                : "numpy.ndarray",
    "pd.DataFrame"              : "pandas.DataFrame",
    "pd.Series"                 : "pandas.Series",
    "plt.Axes"                  : "matplotlib.axes.Axes",
    "plt.Figure"                : "matplotlib.figure.Figure",
    # Type hint aliases
    "optional"                  : "typing.Optional",
    "Optional"                  : "typing.Optional",
}

intersphinx_mapping = {
    "python"    : ("https://docs.python.org/3", None),
    "numpy"     : ("https://numpy.org/doc/stable/", None),
    "pandas"    : ("https://pandas.pydata.org/docs/", None),
    "scipy"     : ("https://docs.scipy.org/doc/scipy/", None),
    "sklearn"   : ("https://scikit-learn.org/stable/", None),
    "skimage"   : ("https://scikit-image.org/docs/stable/", None),
    "h5py"      : ("https://docs.h5py.org/en/stable/", None),
    "plotly"    : ("https://plotly.com/python-api-reference/", None),
    "colour"    : ("https://colour.readthedocs.io/en/latest/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}

# Nitpicky mode to check for broken cross-references (disabled due to too many warnings)
# We'll suppress reference warnings for types that don't have proper intersphinx mappings
nitpicky = False
nitpick_ignore = [
    # Type hints
    ("py:class", "optional"),
    ("py:class", "Optional"),
    # Common abbreviations that may not resolve via intersphinx
    ("py:class", "pd.DataFrame"),
    ("py:class", "pd.Series"),
    ("py:class", "np.ndarray"),
    ("py:class", "plt.Axes"),
    ("py:class", "plt.Figure"),
    # H5py internal classes
    ("py:class", "h5py._hl.group.Group"),
    ("py:class", "h5py._hl.files.File"),
    # Other external types
    ("py:class", "ipywidgets.Widget"),
    ("py:class", "Path"),
]


# Auto-generate downloadables documentation
def generate_downloadables_rst(app):
    import ast
    import os
    import re
    import json

    # Get directories relative to conf.py
    source_dir = os.path.abspath(os.path.dirname(__file__))
    downloadables_dir = os.path.join(source_dir, "_downloads")
    output_file = os.path.join(source_dir, "downloads.rst")

    # Check if directory exists
    if not os.path.exists(downloadables_dir):
        print(
                f"Warning: {downloadables_dir} does not exist. Skipping downloadables generation."
        )
        return

    content = []
    content.append("Downloads")
    content.append("=========")
    content.append("")
    content.append(
            "This page contains downloadable scripts, notebooks, and utilities for PhenoTypic."
    )
    content.append("")
    content.append(".. grid:: 1 1 2 2")
    content.append("    :gutter: 3")
    content.append("")

    def extract_bash_description(filepath):
        """Extract title and description from bash script comments."""
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                lines = f.readlines()
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            return None, None

        title = None
        description_lines = []

        # Look for comment blocks (skip shebang and empty lines)
        in_comment_block = False
        for i, line in enumerate(lines):
            stripped = line.strip()

            # Skip shebang and empty lines at start
            if i == 0 and stripped.startswith("#!"):
                continue
            if not stripped:
                continue

            # Check if it's a comment line
            if stripped.startswith("#"):
                # Skip separator lines (===, ---, etc.)
                comment_content = stripped[1:].strip()
                if not comment_content or re.match(r"^[=\-]+$", comment_content):
                    continue

                # Extract title from first meaningful comment
                if title is None and comment_content:
                    # Check if it looks like a title (short, no period, capitalized)
                    if len(comment_content) < 100 and not comment_content.endswith("."):
                        title = comment_content
                    else:
                        description_lines.append(comment_content)
                else:
                    # Collect description lines
                    if comment_content:
                        description_lines.append(comment_content)
                        # Stop at first empty line after collecting some content
                        if len(description_lines) >= 2:
                            # Check if next non-empty line is not a comment
                            for j in range(i + 1, min(i + 3, len(lines))):
                                next_stripped = lines[j].strip()
                                if next_stripped and not next_stripped.startswith("#"):
                                    break
                            else:
                                continue
                            break

        description = " ".join(description_lines) if description_lines else None
        return title, description

    def extract_notebook_metadata(filepath):
        """Extract title and short description from a Jupyter notebook.

        Tries to use the first markdown cell with a heading as the title and the
        rest of that cell (first paragraph) as a short description.
        """

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                nb = json.load(f)
        except Exception as e:
            print(f"Error reading notebook {filepath}: {e}")
            return None, None

        cells = nb.get("cells", [])

        for cell in cells:
            if cell.get("cell_type") != "markdown":
                continue

            source = cell.get("source", [])
            if isinstance(source, str):
                lines = source.splitlines()
            else:
                # `source` is typically a list of lines
                lines = []
                for line in source:
                    lines.extend(str(line).splitlines())

            if not lines:
                continue

            # Look for a heading line
            title = None
            for idx, line in enumerate(lines):
                stripped = line.strip()
                if stripped.startswith("#"):
                    heading = stripped.lstrip("#").strip()
                    if heading:
                        title = heading
                        title_line_index = idx
                        break

            if title is None:
                continue

            # Build a short description from the remaining lines in the same cell
            desc_lines = []
            for line in lines[title_line_index + 1:]:
                stripped = line.strip()
                if not stripped:
                    if desc_lines:
                        break
                    continue
                desc_lines.append(stripped)

            description = " ".join(desc_lines) if desc_lines else None
            return title, description

        return None, None

    for filename in sorted(os.listdir(downloadables_dir)):
        if not (filename.endswith(".py") or filename.endswith(".sh")):
            continue

        filepath = os.path.join(downloadables_dir, filename)

        title = filename
        description = "No description available."

        if filename.endswith(".py"):
            # Handle Python files
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read())
                    docstring = ast.get_docstring(tree)
            except Exception as e:
                print(f"Error parsing {filename}: {e}")
                docstring = None

            if docstring:
                lines = docstring.strip().split("\n")
                # Try to extract a title from the first line or ReST header
                first_line = lines[0].strip()

                # Check for Title underline style
                # Title
                # =====
                if (
                        len(lines) > 1
                        and len(lines[1].strip()) >= len(first_line)
                        and set(lines[1].strip()) == {"="}
                ):
                    title = first_line
                    # Description starts after the header
                    desc_lines_raw = lines[2:]
                else:
                    # Just use filename as title if no clear header
                    # Or use the first line if it looks like a title
                    desc_lines_raw = lines

                # Extract description (first paragraph)
                desc_lines = []
                started = False
                for line in desc_lines_raw:
                    stripped = line.strip()
                    if not started:
                        if stripped:
                            started = True
                            desc_lines.append(stripped)
                    else:
                        if not stripped:
                            # Empty line indicates end of paragraph
                            break
                        desc_lines.append(stripped)

                if desc_lines:
                    description = " ".join(desc_lines)

        elif filename.endswith(".sh"):
            # Handle bash files
            bash_title, bash_description = extract_bash_description(filepath)
            if bash_title:
                title = bash_title
            if bash_description:
                description = bash_description

        # Add card
        content.append(f"    .. grid-item-card:: {title}")
        content.append("        :shadow: md")
        content.append("")
        content.append(f"        {description}")
        content.append("")
        content.append("        +++")
        content.append(f"        :download:`Download script <_downloads/{filename}>`")
        content.append("")

    # Collect Jupyter notebooks from examples and tutorials so they can also be
    # offered as downloads on this page.
    notebook_dirs = [
        os.path.join(source_dir, "tutorials", "notebooks"),
        os.path.join(source_dir, "how_to", "notebooks"),
        os.path.join(source_dir, "extending", "notebooks"),
    ]

    # Insert a separate grid for notebooks if we find any
    notebook_entries = []
    for nb_dir in notebook_dirs:
        if not os.path.isdir(nb_dir):
            continue

        rel_dir = os.path.relpath(nb_dir, source_dir)
        for filename in sorted(os.listdir(nb_dir)):
            if not filename.endswith(".ipynb"):
                continue
            notebook_entries.append((rel_dir, filename))

    if notebook_entries:
        content.append("")
        content.append("Downloadable Notebooks")
        content.append("======================")
        content.append("")
        content.append(".. grid:: 1 1 2 2")
        content.append("    :gutter: 3")
        content.append("")

        for rel_dir, filename in notebook_entries:
            nb_path = os.path.join(source_dir, rel_dir, filename)

            nb_title, nb_description = extract_notebook_metadata(nb_path)
            if not nb_title:
                nb_title = os.path.splitext(filename)[0]
            if not nb_description:
                nb_description = "No description available."

            rel_path = os.path.join(rel_dir, filename).replace(os.sep, "/")

            content.append(f"    .. grid-item-card:: {nb_title}")
            content.append("        :shadow: md")
            content.append("")
            content.append(f"        {nb_description}")
            content.append("")
            content.append("        +++")
            content.append(f"        :download:`Download notebook <{rel_path}>`")
            content.append("")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(content))
    print(f"Generated {output_file}")


def _prune_generated_api_stubs(api_dir: str) -> int:
    """Delete autosummary-generated ``.rst`` stubs from *api_dir*.

    ``docs/source/api_reference/api/`` is fully autosummary-generated and
    gitignored. autosummary regenerates stubs for currently-referenced
    members but never deletes stubs for modules that were renamed or
    removed (e.g. the ``tools_`` -> ``sdk_`` rename). Those orphans then
    abort the next build with ``ModuleNotFoundError: No module named
    'phenotypic.tools_'`` before any page renders. Wiping the stubs before
    generation makes the build robust to renames; the cost is a full
    regeneration each build.

    Returns the number of stubs removed.
    """
    import glob
    import os

    removed = 0
    for path in glob.glob(os.path.join(api_dir, "*.rst")):
        os.remove(path)
        removed += 1
    return removed


def prune_stale_api_stubs(app, config):
    """``config-inited`` hook: clear stale autosummary stubs before generation.

    Runs at ``config-inited`` so it precedes autosummary's own stub
    generation (connected at ``builder-inited``).
    """
    import os

    api_dir = os.path.join(
        os.path.abspath(os.path.dirname(__file__)), "api_reference", "api"
    )
    removed = _prune_generated_api_stubs(api_dir)
    if removed:
        print(f"[conf] pruned {removed} stale autosummary stub(s) in {api_dir}")


def setup(app):
    app.connect("config-inited", prune_stale_api_stubs)
    app.connect("builder-inited", generate_downloadables_rst)
