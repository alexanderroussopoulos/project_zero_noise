"""
Tests for noise at sampling time (zero-noise injections): a `GWSamplerContext`
with `sampling_noise` adds a fresh unit white-noise realisation to the whitened data
of every row it prepares, where training adds it.
"""

import copy

import numpy as np
import pytest
import torch

from dingo.core.inference.composer import ChainComposer
from dingo.core.inference.steps import DeltaFactor
from dingo.gw.inference.context import GWSamplerContext

_DOMAIN_SETTINGS = {
    "type": "FrequencyDomain",
    "f_min": 20.0,
    "f_max": 1024.0,
    "delta_f": 0.25,
}

_MODEL_METADATA = {
    "dataset_settings": {
        "domain": _DOMAIN_SETTINGS,
        "waveform_generator": {"approximant": "IMRPhenomD", "f_ref": 20.0},
    },
    "train_settings": {
        "data": {
            "detectors": ["H1", "L1"],
            "ref_time": 1126259462.4,
            "inference_parameters": ["chirp_mass"],
        }
    },
}

_N_BINS = int(_DOMAIN_SETTINGS["f_max"] / _DOMAIN_SETTINGS["delta_f"]) + 1


def _event_data():
    """A zero-noise event: a constant strain and a flat ASD in both detectors."""
    strain = np.full(_N_BINS, 1e-23 * (1 + 1j))
    asd = np.full(_N_BINS, 1e-23)
    return {
        "waveform": {"H1": strain.copy(), "L1": strain.copy()},
        "asds": {"H1": asd.copy(), "L1": asd.copy()},
    }


def _context(sampling_noise, metadata=_MODEL_METADATA, event_metadata=None):
    return GWSamplerContext.from_model_metadata(
        metadata,
        _event_data(),
        event_metadata=event_metadata,
        sampling_noise=sampling_noise,
    )


def test_each_row_gets_fresh_unit_white_noise():
    torch.manual_seed(0)
    clean = _context(False).prepared_data()  # (n_det, 3, n_bins)
    noisy_context = _context(True)
    rows = noisy_context.prepared_data(num_rows=50)
    assert rows.shape == (50, *clean.shape)
    residual = rows - clean
    # Strain channels (real, imag) carry unit white noise; the 1/ASD channel is
    # untouched.
    strain_noise = residual[:, :, :2].numpy()
    assert abs(strain_noise.mean()) < 0.01
    assert abs(strain_noise.std() - 1.0) < 0.01
    assert torch.equal(residual[:, :, 2], torch.zeros_like(residual[:, :, 2]))
    # Rows differ from one another, and a second call draws new noise (no cache).
    assert not torch.equal(rows[0], rows[1])
    assert not torch.equal(rows, noisy_context.prepared_data(num_rows=50))


def test_rows_follow_the_conditioning():
    rows = _context(True).prepared_data(conditioning={"x": torch.zeros(4)})
    assert rows.shape[0] == 4


def test_noise_requires_a_row_count():
    with pytest.raises(ValueError, match="num_rows"):
        _context(True).prepared_data()


def test_masked_bins_stay_zero_with_noise():
    metadata = copy.deepcopy(_MODEL_METADATA)
    metadata["train_settings"]["data"]["random_strain_cropping"] = {
        "cropping_probability": 0.5,
        "f_min_upper": 30.0,
    }
    ctx = _context(True, metadata, event_metadata={"minimum_frequency": 25.0})
    rows = ctx.prepared_data(num_rows=3)
    frequencies = ctx.domain.sample_frequencies[ctx.domain.min_idx :]
    strain = rows[:, :, :2].numpy()
    assert (strain[..., frequencies < 25.0] == 0).all()
    assert (strain[..., frequencies >= 25.0] != 0).all()


def test_chain_log_prob_refuses_a_noisy_context():
    # Each sample's density is that of its own (unstored) noise realisation.
    chain = ChainComposer([DeltaFactor({"a": 1.0})])
    with pytest.raises(NotImplementedError, match="noise"):
        chain.log_prob({"a": torch.ones(2)}, _context(True))
