from pathlib import Path

import hydra
import pytest
from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig


def test_train_config(cfg_train: DictConfig) -> None:
    """Tests the training configuration provided by the `cfg_train` pytest fixture.

    :param cfg_train: A DictConfig containing a valid training configuration.
    """
    assert cfg_train
    assert cfg_train.data
    assert cfg_train.model
    assert cfg_train.trainer

    HydraConfig().set_config(cfg_train)

    hydra.utils.instantiate(cfg_train.data)
    hydra.utils.instantiate(cfg_train.model)
    hydra.utils.instantiate(cfg_train.trainer)


def test_default_data_config_uses_eurosat() -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[])

    assert cfg.data._target_ == "src.data.datamodule.EuroSATOptimizedDataModule"


def test_only_one_data_config_is_available() -> None:
    data_dir = Path(__file__).parents[1] / "configs" / "data"
    assert sorted(path.name for path in data_dir.glob("*.yaml")) == ["eurosat.yaml"]


def test_eval_config(cfg_eval: DictConfig) -> None:
    """Tests the evaluation configuration provided by the `cfg_eval` pytest fixture.

    :param cfg_eval: A DictConfig containing a valid evaluation configuration.
    """
    assert cfg_eval
    assert cfg_eval.data
    assert cfg_eval.model
    assert cfg_eval.trainer

    HydraConfig().set_config(cfg_eval)

    hydra.utils.instantiate(cfg_eval.data)
    hydra.utils.instantiate(cfg_eval.model)
    hydra.utils.instantiate(cfg_eval.trainer)


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["model=hf_vit_film_classification"],
        ["experiment=ref_github_vit"],
        ["experiment=ref_github_vit_3ep"],
        ["experiment=ref_github_vit_ijepa"],
        ["debug=hf_vit"],
    ],
)
def test_model_configs_do_not_set_max_epochs(overrides) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=overrides)

    assert "max_epochs" not in cfg.model


@pytest.mark.parametrize(
    "experiment,image_mode,image_size",
    [
        ("ijepa_unscaled", "unscaled", 64),
        ("ijepa_rescaled", "rescaled", 224),
    ],
)
def test_ijepa_image_mode_configs(experiment: str, image_mode: str, image_size: int) -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={experiment}"])

    assert cfg.data.image_mode == image_mode
    assert cfg.model.model_id == "google/vit-base-patch16-224"
    assert cfg.model.pretrained is True
    assert cfg.model.image_size == image_size
    assert cfg.model.patch_size == 16
    assert cfg.model.interpolate_pos_encoding is True


def test_modal_config_groups_are_composed() -> None:
    with initialize(version_base="1.3", config_path="../configs"):
        cfg = compose(config_name="train.yaml", overrides=["callbacks=modal", "trainer=modal"])

    assert cfg.callbacks.streaming_progress_bar._target_ == ("src.utils.progbar.StreamingProgress")
    assert cfg.callbacks.get("rich_progress_bar") is None
    assert cfg.trainer._target_ == "lightning.pytorch.trainer.Trainer"
    assert cfg.trainer.enable_progress_bar is False
