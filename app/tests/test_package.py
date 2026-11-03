import re

import app


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", app.__version__)
