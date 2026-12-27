"""Promoting an HPO study's best trial to a run (R5.6 slice). Pure — no DB."""

from studio_api.hpo.promote import TRANSFERABLE_KEYS, picked_worst_trial, promotable_config


class TestPromotableConfig:
    def test_keeps_keys_that_exist_on_runconfig(self) -> None:
        assert promotable_config({"lr": 0.01, "epochs": 12}) == {"lr": 0.01, "epochs": 12}

    def test_drops_architecture_specific_keys_with_no_runconfig_equivalent(self) -> None:
        # hidden_dim belongs to HPO's internal stand-in MLP, not an
        # arbitrary real model — must never be silently applied to one.
        assert promotable_config({"lr": 0.01, "hidden_dim": 64}) == {"lr": 0.01}

    def test_empty_params_is_empty(self) -> None:
        assert promotable_config({}) == {}

    def test_all_unknown_keys_drops_to_empty_without_erroring(self) -> None:
        assert promotable_config({"hidden_dim": 64, "num_layers": 3}) == {}

    def test_every_transferable_key_is_actually_a_runconfig_field(self) -> None:
        from studio_api.runs.router import RunConfig

        fields = RunConfig.model_fields
        for key in TRANSFERABLE_KEYS:
            assert key in fields, f"{key!r} is listed as transferable but RunConfig lacks it"


def test_only_legacy_minimize_studies_are_flagged_as_having_picked_the_worst() -> None:
    # Before the fix a "minimize" study minimized validation *accuracy*.
    assert picked_worst_trial({"metric": "val_accuracy", "direction": "minimize"})
    assert not picked_worst_trial({"metric": "val_loss", "direction": "minimize"})
    assert not picked_worst_trial({"metric": "val_accuracy", "direction": "maximize"})
    assert not picked_worst_trial({})
