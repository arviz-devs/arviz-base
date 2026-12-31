# pylint: disable=wildcard-import,wrong-import-position,undefined-all-variable
"""Base ArviZ features and converters."""

import logging
from typing import Any

_log = logging.getLogger(__name__)

from arviz_base._version import __version__
from arviz_base.base import dict_to_dataset, generate_dims_coords, make_attrs, ndarray_to_dataarray
from arviz_base.citations import citations
from arviz_base.converters import convert_to_dataset, convert_to_datatree
from arviz_base.datasets import clear_data_home, get_data_home, list_datasets, load_arviz_data
from arviz_base.io_cmdstanpy import from_cmdstanpy
from arviz_base.io_dict import from_dict
from arviz_base.io_emcee import from_emcee
from arviz_base.io_pystan import from_pystan
from arviz_base.rcparams import rc_context, rcParams
from arviz_base.reorg import (
    extract,
    dataset_to_dataarray,
    dataset_to_dataframe,
    explode_dataset_dims,
    references_to_dataset,
)
from arviz_base.sel_utils import xarray_sel_iter, xarray_var_iter, xarray_to_ndarray
from arviz_base.transform import get_unconstrained_samples
from arviz_base import testing, labels


__all__ = [
    "__version__",
    # base
    "citations",
    "dict_to_dataset",
    "generate_dims_coords",
    "make_attrs",
    "ndarray_to_dataarray",
    # converters
    "convert_to_dataset",
    "convert_to_datatree",
    # datasets
    "clear_data_home",
    "get_data_home",
    "list_datasets",
    "load_arviz_data",
    # io modules
    "from_cmdstanpy",
    "from_dict",
    "from_emcee",
    "from_numpyro",
    "from_numpyro_svi",
    "NumPyroInferenceAdapter",
    "SVIAdapter",
    "MCMCAdapter",
    # labels submodule
    "labels",
    # rcparams
    "rc_context",
    "rcParams",
    # reorg
    "extract",
    "dataset_to_dataarray",
    "dataset_to_dataframe",
    "explode_dataset_dims",
    "references_to_dataset",
    # sel_utils
    "xarray_sel_iter",
    "xarray_var_iter",
    "xarray_to_ndarray",
    # testing submodule
    "testing",
    # transform
    "get_unconstrained_samples",
]

_NUMPYRO_EXPORTS = (
    "from_numpyro",
    "from_numpyro_svi",
    "NumPyroInferenceAdapter",
    "SVIAdapter",
    "MCMCAdapter",
)


def __getattr__(name: str) -> Any:
    """Lazily import optional NumPyro converters on attribute access."""
    if name in _NUMPYRO_EXPORTS:
        from arviz_base import io_numpyro

        val = getattr(io_numpyro, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include lazy exports in directory listings."""
    return sorted(set(__all__) | set(globals()))
