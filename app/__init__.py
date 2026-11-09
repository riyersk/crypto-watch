"""crypto-watch: market regime classification service."""

import os

__version__ = "0.1.0"  # the package's own version; releases are named by APP_VERSION

RELEASE_ENV = "APP_VERSION"
COMMIT_ENV = "APP_COMMIT"


def release() -> str:
    """The release this code was built as (e.g. v1.3.0), set in the image at build time."""
    return os.environ.get(RELEASE_ENV) or __version__


def commit() -> str:
    """The git commit this code was built from, set in the image at build time."""
    return os.environ.get(COMMIT_ENV) or "unknown"
