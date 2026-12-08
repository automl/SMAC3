import os
import re

import setuptools

from smac import (
    author,
    author_email,
    description,
    maintainer,
    maintainer_email,
    package_name,
    project_urls,
    url,
)

HERE = os.path.dirname(os.path.realpath(__file__))


def read_file(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8") as fh:
        return fh.read()


def read_version() -> str:
    pyproject = read_file(os.path.join(HERE, "pyproject.toml"))
    match = re.search(r'^version = "(.+)"', pyproject, re.MULTILINE)
    if match is None:
        raise RuntimeError("No version found in pyproject.toml")
    return match.group(1)


extras_require = {
    "pyrfr": [
        "pyrfr>=0.9.0",
    ],
    "mosmac": [
        "pymoo"
    ],
    "hpi": [
        "hypershap>=0.0.6"
    ],
    "wandb": [
        "wandb>=0.24.0",
    ],
    "dev": [
        "setuptools",
        "types-setuptools",
        # Test
        "pytest>=4.6",
        "pytest-cov",
        "pytest-xdist",
        "pytest-timeout",
        # Docs
        "automl-sphinx-theme>=0.2",
        # Others
        "mypy",
        "isort",
        "black",
        "pydocstyle",
        "flake8",
        "pre-commit",
        "pylint",
        "properdocs",
        "mkdocs-material",
        "mkdocs-autorefs",
        "mkdocs-gen-files",
        "mkdocs-literate-nav",
        "mkdocs-glightbox",
        "mkdocs-glossary-plugin",
        "mkdocstrings[python]",
        "pymdown-extensions<12.2",
        "markdown-exec[ansi]",
        "mike>=2.2.0",
        "pillow",
        "cairosvg",
        "black",                # This allows mkdocstrings to format signatures in the docs
    ],
}

setuptools.setup(
    name=package_name,
    author=author,
    author_email=author_email,
    maintainer=maintainer,
    maintainer_email=maintainer_email,
    description=description,
    long_description=read_file(os.path.join(HERE, "README.md")),
    long_description_content_type="text/markdown",
    license="BSD 3-Clause License",
    url=url,
    project_urls=project_urls,
    version=read_version(),
    packages=setuptools.find_packages(exclude=["tests"]),
    include_package_data=True,
    python_requires=">=3.10",
    install_requires=[
        "numpy",
        "scipy>=1.9.2",
        "psutil",
        "pynisher>=1.0.0",
        "ConfigSpace>=1.0.0",
        "joblib",
        "scikit-learn>=1.6.1",
        "dask[distributed]",
        "dask_jobqueue>=0.8.2",
        "emcee>=3.0.0",
        "regex",
        "pyyaml",
    ],
    extras_require=extras_require,
    test_suite="pytest",
    platforms=["Linux"],
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Natural Language :: English",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
