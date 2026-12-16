The tutorial to build documentation using Sphinx can be found following: https://github.com/sfarrens/ecole-euclid-2023?tab=readme-ov-file

The commands used are the following. The example package documented here is [`mycosmo`](mycosmo/),
and the result is online at https://tomlaclavere.github.io/Tools/.

# Build Documentation
Install Sphinx and the extensions used here with `pip install -r requirements.txt`.

In the main branch, generate your documentation using Sphinx :

```bash
sphinx-quickstart docs/
sphinx-apidoc -Mfeo docs/source module_path
```

Then, you have to modify the two files created by *sphinx-quickstart* : *index.rst* and *conf.py*.
The file *index.rst* is used to build the "home page" of your documentation. It can be highly customizable but I didn't dig into the details. A low cost modification is to add :
```rst
Software name
=======================

.. toctree::
   :caption: Summary
   :maxdepth: 1
   :glob:

   modules

Index & tables :
===================

* :ref:`genindex`     - General index
* :ref:`modindex`     - General module index
* :ref:`search`       - Full-text search
```
The *conf.py* file is used to customize your documentation, by adding sphinx extensions, themes, parameters for the HTML output, etc... Also, do not forget to add the path of your repository at the beginning of the file, so that sphinx can read and import the correct Python module. For example :
```python
import os
import sys

sys.path.insert(0, os.path.abspath("../module_path"))
```
For your general configuration, you have plenty of options. This is the one of [`docs/source/conf.py`](docs/source/conf.py) :
```python
extensions = [
    "sphinx.ext.autodoc",      # documentation from the docstrings
    "sphinx.ext.intersphinx",  # links to the documentation of other projects (Python, NumPy)
    "sphinx.ext.napoleon",     # NumPy / Google style docstrings
    "sphinx.ext.viewcode",     # links to the highlighted source code
    "myst_parser",             # Markdown pages
    "numpydoc",                # NumPy style docstrings
]

intersphinx_mapping = {
    "python": ("http://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
```
And the HTML theme (install it with `pip install sphinx_rtd_theme`) :
```python
html_theme = "sphinx_rtd_theme"
html_theme_options = {          # optional, options of sphinx_rtd_theme
    "collapse_navigation": False,
    "navigation_depth": 4,
}
html_static_path = ["_static"]  # folder for custom CSS / images, create it if you use it
```

If you want to verify your documentation, you can build and see it with :

```bash
sphinx-build docs/source docs/build
firefox docs/build/index.html
```

# Configure gh-pages

The next step is to build and configure a gh-pages branch, which will contain the built HTML pages.

## Build gh-pages

You can build this specific branch following (optional: the deployment action below also creates it
at its first run) :

```bash
git checkout --orphan gh-pages
git reset --hard
echo "gh-pages branch for GitHub Pages" > README.md
git add README.md
git commit -m "Initialize gh-pages branch"
git push origin gh-pages
```

## Activate GitHub pages

To activate this functionality in your GitHub repository, you have to go into settings and click on Pages. In the "Build and Deployment" section, select "Deploy from a branch" in Source, and select the gh-pages in the Branch section.
Validate by clicking on save.

# Add GitHub Actions Workflow

Come back into your main branch and create the yaml file to configure the Continuous Deployment in the following path :

```bash
.github/workflows/cd.yml
```

The one of this repository is [`.github/workflows/cd.yml`](../.github/workflows/cd.yml): at each push on
main, it installs Sphinx, runs `sphinx-apidoc` and `sphinx-build`, and pushes the HTML to the gh-pages
branch. You can use the same lines but do not forget to modify the different paths written.

# Deployment

After committing and pushing any change in the main branch, you will see in the Actions section the execution of the different commands we wrote. Please feel free to check if everything works as expected.
If everything runs well, you can find your documentation following the https address :

```bash
https://<username>.github.io/<repository_name>/
```

# Tests

The example package has its own tests:

```bash
cd sphinx_documentation && python -m pytest mycosmo/tests
```
