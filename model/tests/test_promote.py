from model import promote
from model.tests.test_tracking import tracking_uri, trained  # noqa: F401 (fixtures)
from model.tests.test_validate import NAME, aliases, registry  # noqa: F401 (fixtures)


def test_promotes_the_staging_version(registry):  # noqa: F811
    registry.set_registered_model_alias(NAME, "staging", "2")
    registry.set_registered_model_alias(NAME, "production", "1")

    assert promote.promote(registry) == ("1", "2")

    assert aliases(registry) == {"staging": "2", "production": "2"}
    assert "promoted_to_production_at" in registry.get_model_version(NAME, "2").tags


def test_rolls_back_to_a_given_version(registry):  # noqa: F811
    registry.set_registered_model_alias(NAME, "production", "2")

    assert promote.promote(registry, "1") == ("2", "1")
    assert aliases(registry)["production"] == "1"


def test_main_reports_and_explains_rollback(registry, capsys):  # noqa: F811
    registry.set_registered_model_alias(NAME, "staging", "2")
    registry.set_registered_model_alias(NAME, "production", "1")

    assert promote.main([]) == 0

    out = capsys.readouterr().out
    assert "version 1 -> version 2" in out
    assert "--version 1" in out


def test_nothing_to_promote_is_an_error(registry, capsys):  # noqa: F811
    assert promote.main([]) == 1

    assert "no staging alias" in capsys.readouterr().err
