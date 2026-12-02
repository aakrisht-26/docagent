"""
DocAgent setup.py — package metadata and install configuration.

Install in development mode:
    pip install -e .

Note: this packages the library only (agents, core, skills, utils). The
Streamlit UI is not a package and there is no console-script entry point.
Start the app with:

    streamlit run ui/app.py

A `docagent` console script pointing at `ui.app:main` used to be declared here.
It could never work: `ui` is excluded from `packages`, so a non-editable
install produced a command that raised ModuleNotFoundError, and even with `ui`
packaged, `main()` cannot serve anything without the Streamlit runtime — it
would run the script in bare mode and exit.
"""

import re

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

# requirements.txt is a pip requirements file, so besides requirement
# specifiers it holds comment lines and a pip option (--extra-index-url, for
# the CPU-only torch wheel on Linux). install_requires accepts specifiers
# only. Strip comments the way pip does (a "#" at the start of a line or after
# whitespace, so an inline comment is handled too) and skip option lines,
# which start with "-".
_COMMENT = re.compile(r"(^|\s+)#.*$")

with open("requirements.txt", encoding="utf-8") as f:
    install_requires = []
    for line in f:
        line = _COMMENT.sub("", line).strip()
        if line and not line.startswith("-"):
            install_requires.append(line)

setup(
    name="docagent",
    version="1.0.0",
    author="Aakrisht Yadav",
    description=(
        "Document analysis with Groq-hosted models: summaries, key fields and "
        "chat with citations over PDFs, spreadsheets, audio and YouTube videos"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tests*", "ui*"]),
    python_requires=">=3.11,<3.13",
    install_requires=install_requires,
    classifiers=[
        "Development Status :: 4 - Beta",
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
