import importlib
import shutil
from copy import deepcopy
from unittest.mock import patch

import pytest
import xarray as xr
import zarr

import mllam_data_prep.config as mdp_config
from mllam_data_prep.create_dataset import create_dataset_zarr

create_dataset_module = importlib.import_module("mllam_data_prep.create_dataset")


@pytest.fixture
def mock_config():
    return mdp_config.Config(
        schema_version="v0.6.0",
        dataset_version="v1.0.0",
        inputs={},
        output=mdp_config.Output(variables={}),
    )


@pytest.fixture
def mock_zarr_path(tmp_path):
    return tmp_path / "test.zarr"


def test_handle_existing_dataset_always_overwrite(mock_config, mock_zarr_path):
    config_path = mock_zarr_path.parent / "config.yaml"
    mock_config.to_yaml_file(config_path)
    ds = xr.Dataset(
        attrs={"mdp_version": "v0.6.0", "creation_config": mock_config.to_yaml()}
    )
    ds.to_zarr(str(mock_zarr_path))
    fn_rmtree = shutil.rmtree
    with patch("shutil.rmtree") as mock_rmtree:
        # ensure that the rmtree function is called, otherwise xarray won't be
        # able to write to the zarr path
        mock_rmtree.side_effect = fn_rmtree
        create_dataset_zarr(
            fp_config=config_path, fp_zarr=str(mock_zarr_path), overwrite="always"
        )
        mock_rmtree.assert_called_once_with(mock_zarr_path)


def test_handle_existing_dataset_never_overwrite(mock_config, mock_zarr_path):
    config_path = mock_zarr_path.parent / "config.yaml"
    mock_config.to_yaml_file(config_path)
    ds = xr.Dataset(
        attrs={"mdp_version": "v0.6.0", "creation_config": mock_config.to_yaml()}
    )
    ds.to_zarr(str(mock_zarr_path))
    with patch("shutil.rmtree") as mock_rmtree:
        with pytest.raises(FileExistsError, match="There already exists a dataset at"):
            create_dataset_zarr(
                fp_config=config_path, fp_zarr=str(mock_zarr_path), overwrite="never"
            )
        mock_rmtree.assert_not_called()


def test_handle_existing_dataset_on_config_change_same_config(
    mock_config, mock_zarr_path
):
    """
    Test that when the existing dataset has the same config as the current config, the zarr dataset is not deleted.
    """
    config_path = mock_zarr_path.parent / "config.yaml"
    mock_config.to_yaml_file(config_path)
    ds = xr.Dataset(
        attrs={"mdp_version": "v0.6.0", "creation_config": mock_config.to_yaml()}
    )
    ds.to_zarr(str(mock_zarr_path))
    with patch("shutil.rmtree") as mock_rmtree:
        create_dataset_zarr(
            fp_config=config_path,
            fp_zarr=str(mock_zarr_path),
            overwrite="on_config_change",
        )
        mock_rmtree.assert_not_called()


def test_handle_existing_dataset_on_config_change_different_config(
    mock_config, mock_zarr_path
):
    """
    Test that when the existing dataset has a different config than the current config, the zarr dataset is deleted.
    """
    different_config = deepcopy(mock_config)
    different_config.dataset_version = "2.0.0"
    config_path = mock_zarr_path.parent / "config.yaml"
    mock_config.to_yaml_file(config_path)
    ds = xr.Dataset(
        attrs={"mdp_version": "0.6.0", "creation_config": different_config.to_yaml()}
    )
    ds.to_zarr(str(mock_zarr_path))
    fn_rmtree = shutil.rmtree
    with patch("shutil.rmtree") as mock_rmtree:
        # ensure that the rmtree function is called, otherwise xarray won't be
        # able to write to the zarr path
        mock_rmtree.side_effect = fn_rmtree
        create_dataset_zarr(
            fp_config=config_path,
            fp_zarr=str(mock_zarr_path),
            overwrite="on_config_change",
        )
        mock_rmtree.assert_called_once_with(mock_zarr_path)


@pytest.mark.parametrize("existing_zarr_format", [2, 3])
@pytest.mark.parametrize("requested_zarr_format", [2, 3])
def test_handle_existing_dataset_on_config_change_zarr_format(
    mock_config, mock_zarr_path, existing_zarr_format, requested_zarr_format
):
    """
    Test that with `overwrite="on_config_change"` and an unchanged config, the
    existing dataset is only recreated if the requested zarr format differs
    from the zarr format of the existing dataset.
    """
    config_path = mock_zarr_path.parent / "config.yaml"
    mock_config.to_yaml_file(config_path)
    ds = xr.Dataset(
        attrs={"mdp_version": "v0.6.0", "creation_config": mock_config.to_yaml()}
    )
    ds.to_zarr(str(mock_zarr_path), zarr_format=existing_zarr_format)
    fn_rmtree = shutil.rmtree
    with patch("shutil.rmtree") as mock_rmtree:
        mock_rmtree.side_effect = fn_rmtree
        create_dataset_zarr(
            fp_config=config_path,
            fp_zarr=str(mock_zarr_path),
            overwrite="on_config_change",
            zarr_format=requested_zarr_format,
        )
        if existing_zarr_format == requested_zarr_format:
            mock_rmtree.assert_not_called()
        else:
            mock_rmtree.assert_called_once_with(mock_zarr_path)

    written_zarr_format = zarr.open_group(
        str(mock_zarr_path), mode="r"
    ).metadata.zarr_format
    assert written_zarr_format == requested_zarr_format


def test_handle_existing_dataset_older_version(mock_config, mock_zarr_path):
    """
    Test that when the existing dataset was created with an older version of mllam-data-prep, an exception is raised.
    Since for older versions we do not have the creation_config attribute, we cannot compare the configs.
    """
    config_path = mock_zarr_path.parent / "config.yaml"
    mock_config.to_yaml_file(config_path)
    ds = xr.Dataset(attrs={"mdp_version": "0.5.0"})
    ds.to_zarr(str(mock_zarr_path))
    with pytest.raises(FileExistsError, match="older version of mllam-data-prep"):
        create_dataset_zarr(
            fp_config=config_path,
            fp_zarr=str(mock_zarr_path),
            overwrite="on_config_change",
        )


def test_create_dataset_zarr_passes_config_directory(
    mock_config, tmp_path, monkeypatch
):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    config_path = config_dir / "main.yaml"
    mock_config.output.domain_cropping = mdp_config.ConvexHullCropping(
        margin_width_degrees=1.0,
        interior_dataset_config_path="interior.yaml",
    )
    mock_config.to_yaml_file(config_path)

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    with (
        patch.object(
            create_dataset_module,
            "create_dataset",
            return_value=xr.Dataset(),
        ) as mock_create_dataset,
        patch.object(xr.Dataset, "to_zarr"),
    ):
        create_dataset_zarr(
            fp_config=config_path,
            fp_zarr=tmp_path / "output.zarr",
        )

    mock_create_dataset.assert_called_once()
    assert mock_create_dataset.call_args.kwargs["config_dir"] == config_dir.resolve()


def test_create_dataset_resolves_relative_interior_config_path(
    mock_config, tmp_path, monkeypatch
):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    interior_path = config_dir / "interior.yaml"

    mock_config.output.domain_cropping = mdp_config.ConvexHullCropping(
        margin_width_degrees=1.0,
        interior_dataset_config_path="interior.yaml",
    )

    monkeypatch.chdir(tmp_path)

    with patch.object(
        create_dataset_module.Config,
        "from_yaml_file",
        side_effect=RuntimeError("stop after path lookup"),
    ) as mock_load_config:
        with pytest.raises(RuntimeError, match="stop after path lookup"):
            create_dataset_module.create_dataset(
                config=mock_config,
                config_dir=config_dir,
            )

    mock_load_config.assert_called_once_with(file=interior_path.resolve())


def test_create_dataset_resolves_nested_interior_config_paths(
    mock_config, tmp_path, monkeypatch
):
    config_dir = tmp_path / "configs"
    level_one_dir = config_dir / "level1"
    level_two_dir = level_one_dir / "level2"

    level_two_dir.mkdir(parents=True)

    # The deepest config does not require further domain cropping.
    deepest_config = mdp_config.Config(
        schema_version="v0.6.0",
        dataset_version="v1.0.0",
        inputs={},
        output=mdp_config.Output(variables={}),
    )
    deepest_path = level_two_dir / "interior.yaml"
    deepest_config.to_yaml_file(deepest_path)

    # The level-one config references the deepest config.
    level_one_config = mdp_config.Config(
        schema_version="v0.6.0",
        dataset_version="v1.0.0",
        inputs={},
        output=mdp_config.Output(
            variables={},
            domain_cropping=mdp_config.ConvexHullCropping(
                margin_width_degrees=1.0,
                interior_dataset_config_path="level2/interior.yaml",
            ),
        ),
    )
    level_one_path = level_one_dir / "interior.yaml"
    level_one_config.to_yaml_file(level_one_path)

    # The top-level config references the level-one config.
    mock_config.output.domain_cropping = mdp_config.ConvexHullCropping(
        margin_width_degrees=1.0,
        interior_dataset_config_path="level1/interior.yaml",
    )
    parent_path = config_dir / "main.yaml"
    mock_config.to_yaml_file(parent_path)

    # Run from an unrelated directory to ensure paths are not CWD-relative.
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    with (
        patch.object(
            create_dataset_module,
            "load_input_dataset",
            return_value=xr.Dataset(),
        ),
        patch.object(
            create_dataset_module,
            "crop_with_convex_hull",
            side_effect=RuntimeError("stop after nested config resolution"),
        ),
    ):
        with pytest.raises(RuntimeError, match="stop after nested config resolution"):
            create_dataset_module.create_dataset(
                config=mdp_config.Config.from_yaml_file(parent_path),
                config_dir=parent_path.parent,
            )
