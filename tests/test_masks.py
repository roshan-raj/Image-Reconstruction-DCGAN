import numpy as np
import pytest

from dcgan_inpaint.masks import MASK_TYPES, importance_weights, make_mask


@pytest.mark.parametrize("kind", MASK_TYPES)
def test_mask_shape_and_values(kind):
    m = make_mask(kind, rng=np.random.default_rng(0))
    assert m.shape == (28, 28, 1)
    assert set(np.unique(m)) <= {0.0, 1.0}
    assert 0 < m.mean() < 1  # some pixels known, some missing


def test_center_mask_covers_about_half():
    m = make_mask("center", fraction=0.5)
    assert abs((1 - m.mean()) - 0.5) < 0.05


def test_importance_weights_zero_in_hole_and_far_away():
    m = make_mask("center", fraction=0.25)
    w = importance_weights(m)
    assert w.shape == m.shape
    assert np.all(w[m == 0] == 0)  # missing pixels carry no weight
    assert w[0, 0, 0] == 0  # far corner: no missing neighbours
    assert w.max() > 0


def test_unknown_mask_raises():
    with pytest.raises(ValueError):
        make_mask("nope")
