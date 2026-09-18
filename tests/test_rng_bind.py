import numpy as np

from anesthetic.utils import as_generator, compress_weights


def test_as_generator_none_keeps_leftover_path():
    assert as_generator(None) is None


def test_compress_weights_rng_is_reproducible():
    w = np.array([0.1, 0.2, 0.3, 0.4])
    a = compress_weights(w, ncompress=2, rng=0)
    b = compress_weights(w, ncompress=2, rng=0)
    c = compress_weights(w, ncompress=2, rng=1)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
