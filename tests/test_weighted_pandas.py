from anesthetic.weighted_pandas import (WeightedDataFrame, WeightedSeries,
                                        read_csv)
from pandas import DataFrame, MultiIndex
import pandas.testing
from anesthetic.utils import neff
import pytest
from pytest import approx
import numpy as np
from numpy.testing import assert_array_equal, assert_allclose
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from pandas.plotting import scatter_matrix, bootstrap_plot
from pandas.plotting._matplotlib.misc import (
    scatter_matrix as orig_scatter_matrix
)
from packaging import version


@pytest.fixture(autouse=True)
def close_figures_on_teardown():
    yield
    plt.close("all")


@pytest.fixture
def series():
    np.random.seed(0)
    N = 100000
    data = np.random.rand(N)

    series = WeightedSeries(data)
    assert_array_equal(series.get_weights(), 1)
    assert not series.isweighted()
    assert_array_equal(series, data)

    series = WeightedSeries(data, weights=None)
    assert_array_equal(series.get_weights(), 1)
    assert not series.isweighted()
    assert_array_equal(series, data)

    weights = np.random.rand(N)
    series = WeightedSeries(data, weights=weights)
    assert series.isweighted()
    assert_array_equal(series, data)

    assert series.get_weights().shape == (N,)
    assert series.shape == (N,)
    assert isinstance(series.get_weights(), np.ndarray)
    assert_array_equal(series, data)
    assert_array_equal(series.get_weights(), weights)
    assert isinstance(series.to_frame(), WeightedDataFrame)
    assert_array_equal(series.to_frame().get_weights(), weights)
    assert_array_equal(series.index.get_level_values('weights'), weights)

    return series


@pytest.fixture
def frame():
    np.random.seed(0)
    N = 100000
    cols = ['A', 'B', 'C', 'D', 'E', 'F']
    m = len(cols)
    data = np.random.rand(N, m)

    frame = WeightedDataFrame(data, columns=cols)
    assert_array_equal(frame.get_weights(), 1)
    assert not frame.isweighted(0) and not frame.isweighted(1)
    assert_array_equal(frame, data)

    frame = WeightedDataFrame(data, weights=None, columns=cols)
    assert_array_equal(frame.get_weights(), 1)
    assert not frame.isweighted(0) and not frame.isweighted(1)
    assert_array_equal(frame, data)

    weights = np.random.rand(N)
    frame = WeightedDataFrame(data, weights=weights, columns=cols)
    assert frame.isweighted(0) and not frame.isweighted(1)
    assert frame.get_weights().shape == (N,)
    assert frame.shape == (N, m)
    assert isinstance(frame.get_weights(), np.ndarray)
    assert_array_equal(frame, data)
    assert_array_equal(frame.get_weights(), weights)
    assert_array_equal(frame.columns, cols)
    assert_array_equal(frame.index.get_level_values('weights'), weights)
    return frame


@pytest.fixture(params=["frame", "series"])
def samples(request, frame, series):
    return frame if request.param == "frame" else series


def test_WeightedDataFrame_key(frame):
    for key1 in frame.columns:
        assert_array_equal(frame.get_weights(), frame[key1].get_weights())
        for key2 in frame.columns:
            assert_array_equal(frame[key1].get_weights(),
                               frame[key2].get_weights())


def test_WeightedDataFrame_slice(frame):
    assert isinstance(frame['A'], WeightedSeries)
    assert isinstance(frame.iloc[0], WeightedSeries)
    assert not frame.iloc[0].isweighted()
    assert isinstance(frame[:10], WeightedDataFrame)
    assert frame[:10].isweighted()
    assert frame[:10].shape == (10, 6)
    assert frame[:10].get_weights().shape == (10,)
    assert frame[:10]._rand(0).shape == (10,)
    assert frame[:10]._rand(1).shape == (6,)


def test_WeightedDataFrame_mean(frame):
    mean = frame.mean()
    assert isinstance(mean, WeightedSeries)
    assert not mean.isweighted()
    assert_array_equal(mean.index, frame.columns)
    assert_allclose(mean, 0.5, atol=1e-2)

    mean = frame.mean(axis=1)
    assert isinstance(mean, WeightedSeries)
    assert_array_equal(mean, frame.T.mean())
    assert isinstance(frame.T.mean(), WeightedSeries)
    assert mean.isweighted()
    assert frame.T.mean().isweighted()
    assert_array_equal(mean.index, frame.index)
    assert_allclose(mean.mean(), 0.5, atol=1e-2)


def test_WeightedDataFrame_std(frame):
    std = frame.std()
    assert isinstance(std, WeightedSeries)
    assert not std.isweighted()
    assert_array_equal(std.index, frame.columns)
    assert_allclose(std, (1./12)**0.5, atol=1e-2)
    assert np.all(frame.std(ddof=0) != frame.std(ddof=1))

    std = frame.std(axis=1)
    assert isinstance(std, WeightedSeries)
    assert_array_equal(std, frame.T.std())
    assert isinstance(frame.T.std(), WeightedSeries)
    assert std.isweighted()
    assert frame.T.std().isweighted()
    assert_array_equal(std.index, frame.index)
    assert_allclose(std.mean(), (1./12)**0.5, atol=1e-1)


def test_WeightedDataFrame_cov(frame):
    cov = frame.cov()
    assert isinstance(cov, WeightedDataFrame)
    assert not cov.isweighted(0) and not cov.isweighted(1)
    assert_array_equal(cov.index, frame.columns)
    assert_array_equal(cov.columns, frame.columns)
    assert_allclose(cov, (1./12)*np.identity(6), atol=1e-2)

    cov = frame[:5].T.cov()
    assert isinstance(cov, WeightedDataFrame)
    assert cov.isweighted(0) and cov.isweighted(1)
    assert_array_equal(cov.index, frame[:5].index)
    assert_array_equal(cov.columns, frame[:5].index)


def test_WeightedDataFrame_corr(frame):
    corr = frame.corr()
    assert isinstance(corr, WeightedDataFrame)
    assert not corr.isweighted(0) and not corr.isweighted(1)
    assert_array_equal(corr.index, frame.columns)
    assert_array_equal(corr.columns, frame.columns)
    assert_allclose(corr, np.identity(6), atol=1.1e-2)

    corr = frame[:5].T.corr()
    assert isinstance(corr, WeightedDataFrame)
    assert corr.isweighted(0) and corr.isweighted(1)
    assert_array_equal(corr.index, frame[:5].index)
    assert_array_equal(corr.columns, frame[:5].index)


def test_WeightedDataFrame_corrwith(frame):
    correl = frame.corrwith(frame.A)
    assert isinstance(correl, WeightedSeries)
    assert not correl.isweighted()
    assert_array_equal(correl.index, frame.columns)
    assert_allclose(correl, frame.corr()['A'], rtol=1e-10, atol=1e-10)

    correl = frame.corrwith(frame[['A', 'B']])
    assert isinstance(correl, WeightedSeries)
    assert not correl.isweighted()
    assert_array_equal(correl.index, frame.columns)
    assert_allclose(correl['A'], 1, rtol=1e-12, atol=1e-12)
    assert_allclose(correl['B'], 1, rtol=1e-12, atol=1e-12)
    assert np.isnan(correl['C'])

    unweighted = DataFrame(frame).droplevel('weights')

    if version.parse(pandas.__version__) >= version.parse('3.0.0'):
        correl = frame.corrwith(unweighted.A)
        assert_allclose(correl['A'], 1, atol=1e-2)
        assert_allclose(correl['B'], 0, atol=1e-2)

        correl = frame.corrwith(unweighted[['A', 'B']])
        assert_allclose(correl['A'], 1, atol=1e-2)
        assert_allclose(correl['B'], 1, atol=1e-2)
        assert np.isnan(correl['C'])

        correl = unweighted.corrwith(frame[['A', 'B']])
        assert_allclose(correl['A'], 1, atol=1e-2)
        assert_allclose(correl['B'], 1, atol=1e-2)
        assert np.isnan(correl['C'])
    else:
        with pytest.raises(ValueError):
            frame.corrwith(unweighted.A)

        with pytest.raises(ValueError):
            frame.corrwith(unweighted[['A', 'B']])

        with pytest.raises(ValueError):
            unweighted.corrwith(frame[['A', 'B']])

    correl_1 = unweighted[:5].corrwith(unweighted[:4], axis=1)
    correl_2 = frame[:5].corrwith(frame[:4], axis=1)
    # Allow for difference due to ddof=0 vs ddof=1 approach
    assert_allclose(correl_1.values[:-1], correl_2.values[:-1], rtol=1e-12)
    assert np.isnan(correl_1.values[-1]) and np.isnan(correl_2.values[-1])
    assert correl_2.isweighted()

    correl_3 = frame[:5].T.corrwith(frame[:4].T)
    assert_array_equal(correl_2, correl_3)
    assert_array_equal(correl_2.index, correl_3.index)

    correl_4 = frame.T.corrwith(frame.T, axis=1)
    correl_5 = unweighted.T.corrwith(unweighted.T, axis=1)
    assert_allclose(correl_4, correl_5, rtol=1e-12)

    frame.set_weights(None, inplace=True)
    assert_allclose(frame.corrwith(frame), unweighted.corrwith(unweighted),
                    rtol=1e-12)


def test_WeightedDataFrame_median(frame):
    median = frame.median()
    assert isinstance(median, WeightedSeries)
    assert not median.isweighted()
    assert_array_equal(median.index, frame.columns)
    assert_allclose(median, 0.5, atol=1e-2)

    median = frame.median(axis=1)
    assert isinstance(median, WeightedSeries)
    assert_array_equal(median, frame.T.median())
    assert isinstance(frame.T.median(), WeightedSeries)
    assert median.isweighted()
    assert frame.T.median().isweighted()
    assert_array_equal(median.index, frame.index)
    assert_allclose(median.mean(), 0.5, atol=1e-2)


def test_WeightedDataFrame_sem(frame):
    sem = frame.sem()
    assert isinstance(sem, WeightedSeries)
    assert not sem.isweighted()
    assert_array_equal(sem.index, frame.columns)
    assert_allclose(sem, (1./12)**0.5/np.sqrt(frame.neff()), atol=1e-2)
    assert np.all(frame.sem(ddof=0) != frame.sem(ddof=1))

    sem = frame.sem(axis=1)
    assert isinstance(sem, WeightedSeries)
    assert_array_equal(sem, frame.T.sem())
    assert isinstance(frame.T.sem(), WeightedSeries)
    assert sem.isweighted()
    assert frame.T.sem().isweighted()
    assert_array_equal(sem.index, frame.index)


def test_WeightedDataFrame_kurtosis(frame):
    kurtosis = frame.kurtosis()
    assert isinstance(kurtosis, WeightedSeries)
    assert not kurtosis.isweighted()
    assert_array_equal(kurtosis.index, frame.columns)
    assert_allclose(kurtosis, -6/5, atol=1e-2)
    assert_array_equal(frame.kurtosis(), frame.kurt())

    kurtosis = frame.kurtosis(axis=1)
    assert isinstance(kurtosis, WeightedSeries)
    assert_array_equal(kurtosis, frame.T.kurtosis())
    assert isinstance(frame.T.kurtosis(), WeightedSeries)
    assert kurtosis.isweighted()
    assert frame.T.kurtosis().isweighted()
    assert_array_equal(kurtosis.index, frame.index)
    assert_array_equal(frame.kurtosis(axis=1), frame.kurt(axis=1))


def test_WeightedDataFrame_skew(frame):
    skew = frame.skew()
    assert isinstance(skew, WeightedSeries)
    assert not skew.isweighted()
    assert_array_equal(skew.index, frame.columns)
    assert_allclose(skew, 0., atol=2e-2)

    skew = frame.skew(axis=1)
    assert isinstance(skew, WeightedSeries)
    assert_array_equal(skew, frame.T.skew())
    assert isinstance(frame.T.skew(), WeightedSeries)
    assert skew.isweighted()
    assert frame.T.skew().isweighted()
    assert_array_equal(skew.index, frame.index)


def test_WeightedDataFrame_quantile(frame):
    quantile = frame.quantile()
    assert isinstance(quantile, WeightedSeries)
    assert not quantile.isweighted()
    assert_array_equal(quantile.index, frame.columns)
    assert_allclose(quantile, 0.5, atol=1e-2)

    quantile = frame.quantile(axis=1)
    assert isinstance(quantile, WeightedSeries)
    assert_array_equal(quantile, frame.T.quantile())
    assert quantile.isweighted()
    assert frame.T.quantile().isweighted()
    assert_array_equal(quantile.index, frame.index)
    assert_allclose(quantile.mean(), 0.5, atol=1e-2)

    qs = np.linspace(0, 1, 10)
    for q in qs:
        quantile = frame.quantile(q)
        assert isinstance(quantile, WeightedSeries)
        assert not quantile.isweighted()
        assert_array_equal(quantile.index, frame.columns)
        assert_allclose(quantile, q, atol=1e-2)

        quantile = frame.quantile(q, axis=1)
        assert isinstance(quantile, WeightedSeries)

        quantile = frame.quantile(q, axis=1)
        assert isinstance(quantile, WeightedSeries)
        assert_array_equal(quantile, frame.T.quantile(q))
        assert quantile.isweighted()
        assert frame.T.quantile(q).isweighted()
        assert_array_equal(quantile.index, frame.index)

    quantile = frame.quantile(qs)
    assert_allclose(quantile, np.transpose([qs]*6), atol=1e-2)
    assert_array_equal(quantile.index, qs)
    assert_array_equal(quantile.columns, frame.columns)
    quantile = frame.quantile(qs, axis=1)
    assert isinstance(quantile, WeightedDataFrame)
    assert_array_equal(quantile.index, qs)
    assert_array_equal(quantile.columns, frame.index)

    with pytest.raises(NotImplementedError):
        frame.quantile(numeric_only=False)
    with pytest.raises(NotImplementedError):
        frame.quantile(method='single')


def test_WeightedDataFrame_sample(frame):
    sample = frame.sample()
    assert isinstance(sample, WeightedDataFrame)
    assert_array_equal(sample.columns, frame.columns)
    assert sample.index.isin(frame.index)
    assert sample.isin(frame).all().all()

    samples = frame.sample(5)
    assert isinstance(samples, WeightedDataFrame)
    assert_array_equal(sample.columns, frame.columns)
    assert samples.index.isin(frame.index).all()
    assert samples.isin(frame).all().all()
    assert len(samples) == 5

    sample = frame.sample(axis=1)
    assert isinstance(sample, WeightedDataFrame)
    assert_array_equal(sample.index, frame.index)
    assert sample.columns.isin(frame.columns).all()
    assert sample.isin(frame).all().all()

    samples = frame.sample(5, axis=1)
    assert isinstance(samples, WeightedDataFrame)
    assert_array_equal(samples.index, frame.index)
    assert samples.columns.isin(frame.columns).all()
    assert samples.isin(frame).all().all()
    assert len(samples.columns) == 5

    frame.T.sample()
    frame.T.sample(5)
    frame.T.sample(axis=1)
    frame.T.sample(5, axis=1)


def test_WeightedDataFrame_neff(frame):
    N_eff = frame.neff()
    assert isinstance(N_eff, float)
    assert N_eff < len(frame)
    assert N_eff > len(frame) * np.exp(-0.25)

    N_eff = frame.neff(1)
    assert isinstance(N_eff, int)
    assert N_eff == len(frame.T)

    # beta kwarg
    for beta in [0.5, 1, 2, np.inf, '0.5', 'equal', 'entropy', 'kish']:
        assert frame.neff(beta=beta) == neff(frame.get_weights(), beta=beta)


@pytest.mark.parametrize('weighted', [False, True])
def test_weighted_compress(samples, weighted):
    # no compression if ncompress is False
    if weighted:
        no_comp = samples.compress(ncompress=False, weighted=True)
        assert no_comp.isweighted()
        assert_array_equal(no_comp, samples)
        assert_array_equal(no_comp.get_weights(), samples.get_weights())
    else:
        with pytest.raises(ValueError, match='Requesting no compression'):
            samples.compress(ncompress=False, weighted=False)

    equally = samples.compress(ncompress='equal', weighted=weighted)
    entropy = samples.compress(ncompress='entropy', weighted=weighted)
    small_i = samples.compress(ncompress=1000, weighted=weighted)  # small int
    large_i = samples.compress(ncompress=80000, weighted=weighted)  # large int
    small_f = samples.compress(ncompress=1e3, weighted=weighted)  # small float
    large_f = samples.compress(ncompress=8e4, weighted=weighted)  # large float

    if weighted:
        # weighted after compression
        assert equally.isweighted()
        assert entropy.isweighted()
        assert small_i.isweighted()
        assert large_i.isweighted()
        assert small_f.isweighted()
        assert large_f.isweighted()
        # uniform weights for small samples
        assert_allclose(equally.get_weights(), 1)
        assert_allclose(small_i.get_weights(), 1)
        assert_allclose(small_f.get_weights(), 1)
        # length tests
        assert entropy.get_weights().sum() == approx(samples.neff(), abs=200)
        assert small_i.get_weights().sum() == 1000  # exact for integers
        assert large_i.get_weights().sum() == 80000  # exact for integers
        assert small_f.get_weights().sum() == approx(1e3, abs=100)
        assert large_f.get_weights().sum() == approx(8e4, abs=200)
        assert len(np.unique(entropy.index)) == len(entropy) < len(samples)
        assert len(np.unique(large_i.index)) == len(large_i) < len(samples)
        assert len(np.unique(large_f.index)) == len(large_f) < len(samples)
    else:
        # unweighted after compression
        assert not equally.isweighted()
        assert not entropy.isweighted()
        assert not small_i.isweighted()
        assert not large_i.isweighted()
        assert not small_f.isweighted()
        assert not large_f.isweighted()
        # length tests
        assert len(entropy) == approx(samples.neff(), abs=200)
        assert len(small_i) == 1000  # exact for integers
        assert len(large_i) == 80000  # exact for integers
        assert len(small_f) == approx(1e3, abs=100)  # approximate for float
        assert len(large_f) == approx(8e4, abs=200)  # approximate for float
        assert len(np.unique(entropy.index)) < len(entropy) < len(samples)
        assert len(np.unique(large_i.index)) < len(large_i) < len(samples)
        assert len(np.unique(large_f.index)) < len(large_f) < len(samples)
    assert len(np.unique(equally.index)) == len(equally) < len(entropy)
    assert len(np.unique(small_i.index)) == len(small_i) < len(large_i)
    assert len(np.unique(small_f.index)) == len(small_f) < len(large_f)

    # ensure reproducibility
    assert_array_equal(samples.compress(weighted=weighted),
                       samples.compress(weighted=weighted))
    assert_array_equal(samples.compress(1000, weighted=weighted),
                       samples.compress(1000, weighted=weighted))
    assert_array_equal(samples.compress('equal', weighted=weighted),
                       samples.compress('equal', weighted=weighted))


@pytest.mark.parametrize('samples', [
    WeightedSeries([1, 2, 3], weights=[1, 2, 3]),
    WeightedDataFrame(dict(x=[1, 2, 3], y=[4, 5, 6]), weights=[1, 2, 3]),
])
def test_compress_frequency_weights(samples):
    unchanged = samples.compress(ncompress=False, weighted=True)
    assert unchanged.isweighted()
    assert_array_equal(unchanged, samples)
    assert_array_equal(unchanged.get_weights(), samples.get_weights())

    expanded = samples.compress(ncompress=False, weighted=False)
    expected = np.array([1, 2, 2, 3, 3, 3])
    assert not expanded.isweighted()
    assert len(expanded) == samples.get_weights().sum()
    if isinstance(expanded, DataFrame):
        assert_array_equal(expanded.x, expected)
    else:
        assert_array_equal(expanded, expected)


def test_compress_frequency_weights_axis():
    wdf = WeightedDataFrame([[1, 2, 3], [4, 5, 6]], columns=['a', 'b', 'c'])
    wdf = wdf.set_weights([1, 2, 3], axis=1)
    expanded = wdf.compress(ncompress=False, axis=1, weighted=False)

    assert not expanded.isweighted(axis=0)
    assert not expanded.isweighted(axis=1)
    assert expanded.shape == (2, wdf.get_weights(axis=1).sum())
    assert_array_equal(expanded, [[1, 2, 2, 3, 3, 3], [4, 5, 5, 6, 6, 6]])
    assert_array_equal(expanded.columns, ['a', 'b', 'b', 'c', 'c', 'c'])


def test_WeightedDataFrame_compress(frame):
    assert_array_equal(frame.T.compress().T, frame)
    assert_array_equal(frame.T.compress(axis=1).T, frame.compress())


@pytest.mark.parametrize('ncompress, expected', [(100, 100),
                                                 (1000, 1000),
                                                 (True, 1000),
                                                 (False, 1000),
                                                 ('equal', 1000)])
@pytest.mark.parametrize('weighted', [False, True])
def test_unweighted_compress(samples, ncompress, expected, weighted):
    """Test compression works for unweighted `WeightedDataFrames`."""
    # Create unweighted data
    np.random.seed(42)
    samples = samples[:1000].drop_weights()
    assert not samples.isweighted()

    # Test compression
    compressed = samples.compress(ncompress, weighted=weighted)
    assert compressed.isweighted() == weighted
    assert len(compressed) == expected
    if weighted:
        assert_array_equal(compressed.get_weights(), np.ones(len(compressed)))
    if isinstance(samples, DataFrame):
        assert list(compressed.columns) == list(samples.columns)
    else:
        assert compressed.name == samples.name


def test_WeightedDataFrame_nan(frame):
    frame.loc[0, 'A'] = np.nan
    assert ~frame.mean().isna().any()
    assert ~frame.mean(axis=1).isna().any()
    assert_array_equal(frame.mean(skipna=False).isna(), [True] + [False]*5)
    assert_array_equal(frame.mean(axis=1, skipna=False).isna()[0:6],
                       [True, False, False, False, False, False])

    assert ~frame.std().isna().any()
    assert ~frame.std(axis=1).isna().any()
    assert_array_equal(frame.std(skipna=False).isna(), [True] + [False]*5)
    assert_array_equal(frame.std(axis=1, skipna=False).isna()[0:6],
                       [True, False, False, False, False, False])

    frame.loc[2, 'B'] = np.nan
    assert ~frame.mean().isna().any()
    assert_array_equal(frame.mean(skipna=False).isna(),
                       [True, True] + [False]*4)
    assert_array_equal(frame.mean(axis=1, skipna=False).isna()[0:6],
                       [True, False, True, False, False, False])

    assert ~frame.std().isna().any()
    assert_array_equal(frame.std(skipna=False).isna(),
                       [True, True] + [False]*4)
    assert_array_equal(frame.std(axis=1, skipna=False).isna()[0:6],
                       [True, False, True, False, False, False])

    frame.loc[4, 'C'] = np.nan
    frame.loc[5, 'D'] = np.nan
    frame.loc[6, 'E'] = np.nan
    frame.loc[7, 'F'] = np.nan
    assert ~frame.mean().isna().any()
    assert frame.mean(skipna=False).isna().all()
    assert_array_equal(frame.mean(axis=1, skipna=False).isna()[0:6],
                       [True, False, True, False, True, True])

    assert ~frame.std().isna().any()
    assert frame.std(skipna=False).isna().all()
    assert_array_equal(frame.std(axis=1, skipna=False).isna()[0:6],
                       [True, False, True, False, True, True])

    assert_allclose(frame.mean(), 0.5, atol=1e-2)
    assert_allclose(frame.std(), (1./12)**0.5, atol=1e-2)
    assert_allclose(frame.cov(), (1./12)*np.identity(6), atol=1e-2)

    assert isinstance(frame.mean(), WeightedSeries)
    assert not frame.mean().isweighted()
    assert isinstance(frame.mean(axis=1), WeightedSeries)
    assert frame.mean(axis=1).isweighted()

    assert frame[:0].mean().isna().all()
    assert frame[:0].std().isna().all()
    assert frame[:0].median().isna().all()
    assert frame[:0].var().isna().all()
    assert frame[:0].cov().isna().all().all()
    assert frame[:0].corr().isna().all().all()
    assert frame[:0].kurt().isna().all()
    assert frame[:0].skew().isna().all()
    assert frame[:0].sem().isna().all()
    assert frame[:0].quantile().isna().all()


def test_WeightedSeries_mean(series):
    series[0] = np.nan
    series.var(skipna=False)
    mean = series.mean()
    assert isinstance(mean, float)
    assert_allclose(mean, 0.5, atol=1e-2)


def test_WeightedSeries_std(series):
    std = series.std()
    assert isinstance(std, float)
    assert_allclose(std, (1./12)**0.5, atol=1e-2)

    series[0] = np.nan
    assert ~np.isnan(series.std())
    assert np.isnan(series.std(skipna=False))


def test_WeightedSeries_cov(frame):
    assert_allclose(frame.A.cov(frame.A), 1./12, atol=1e-2)
    assert_allclose(frame.A.cov(frame.B), 0, atol=1e-2)

    frame.loc[0, 'A'] = np.nan
    assert_allclose(frame.A.cov(frame.A), 1./12, atol=1e-2)
    assert_allclose(frame.A.cov(frame.B), 0, atol=1e-2)


def test_WeightedSeries_corr(frame):
    assert_allclose(frame.A.corr(frame.A), 1., atol=1e-2)
    assert_allclose(frame.A.corr(frame.B), 0, atol=1e-2)
    D = frame.A + frame.B
    assert_allclose(frame.A.corr(D), 1/np.sqrt(2), atol=1e-2)

    unweighted = DataFrame(frame).droplevel('weights')

    if version.parse(pandas.__version__) >= version.parse('3.0.0'):
        assert_allclose(frame.A.corr(unweighted.A), 1, atol=1e-2)
        assert_allclose(frame.A.corr(unweighted.B), 0, atol=1e-2)
        assert_allclose(unweighted.A.corr(frame.B), 0, atol=1e-2)
    else:
        with pytest.raises(ValueError):
            frame.A.corr(unweighted.B)

        with pytest.raises(ValueError):
            unweighted.A.corr(frame.B)


def test_WeightedSeries_median(series):
    median = series.median()
    assert isinstance(median, float)
    assert_allclose(median, 0.5, atol=1e-2)


def test_WeightedSeries_sem(series):
    sem = series.sem()
    assert isinstance(sem, float)
    assert_allclose(sem, (1./12)**0.5/np.sqrt(series.neff()), atol=1e-2)


def test_WeightedSeries_kurtosis(series):
    kurtosis = series.kurtosis()
    assert isinstance(kurtosis, float)
    assert_allclose(kurtosis, -6/5, atol=1e-2)
    assert series.kurtosis() == series.kurt()

    series[0] = np.nan
    assert ~np.isnan(series.kurtosis())
    assert np.isnan(series.kurtosis(skipna=False))


def test_WeightedSeries_skew(series):
    skew = series.skew()
    assert isinstance(skew, float)
    assert_allclose(skew, 0., atol=1e-2)

    series[0] = np.nan
    assert ~np.isnan(series.skew())
    assert np.isnan(series.skew(skipna=False))


def test_WeightedSeries_quantile(series):

    quantile = series.quantile()
    assert isinstance(quantile, float)
    assert_allclose(quantile, 0.5, atol=1e-2)

    qs = np.linspace(0, 1, 10)
    for q in qs:
        quantile = series.quantile(q)
        assert isinstance(quantile, float)
        assert_allclose(quantile, q, atol=1e-2)

    assert_allclose(series.quantile(qs), qs, atol=1e-2)


def test_WeightedSeries_sample(series):
    sample = series.sample()
    assert isinstance(sample, WeightedSeries)
    samples = series.sample(5)
    assert isinstance(samples, WeightedSeries)
    assert len(samples) == 5


def test_WeightedSeries_neff(series):
    neff = series.neff()
    assert isinstance(neff, float)
    assert neff < len(series)
    assert neff > len(series) * np.exp(-0.25)


def test_WeightedSeries_nan(series):

    series[0] = np.nan

    assert ~np.isnan(series.mean())
    assert np.isnan(series.mean(skipna=False))
    assert ~np.isnan(series.std())
    assert np.isnan(series.std(skipna=False))
    assert ~np.isnan(series.var())
    assert np.isnan(series.var(skipna=False))

    assert_allclose(series.mean(), 0.5, atol=1e-2)
    assert_allclose(series.var(), 1./12, atol=1e-2)
    assert_allclose(series.std(), (1./12)**0.5, atol=1e-2)

    assert np.isnan(series[:0].mean())
    assert np.isnan(series[:0].std())
    assert np.isnan(series[:0].median())
    assert np.isnan(series[:0].var())
    assert np.isnan(series[:0].cov(series))
    assert np.isnan(series[:0].corr(series))
    assert np.isnan(series[:0].kurt())
    assert np.isnan(series[:0].skew())
    assert np.isnan(series[:0].sem())
    assert np.isnan(series[:0].quantile())


# =============================================================================
# Numerical Correctness Tests for NaN Handling
# =============================================================================

@pytest.mark.parametrize("data, weights, expected", [
    # Case 1: The original bug from Lukas's report
    ([1.0, 2.0, np.nan, 4.0], [0.1, 0.2, 0.3, 0.4], 3.0),
    # Case 2: NaN at beginning
    ([np.nan, 2.0, 3.0, 4.0], [0.1, 0.2, 0.3, 0.4], 29/9),
    # Case 3: NaN at end
    ([1.0, 2.0, 3.0, np.nan], [0.1, 0.2, 0.3, 0.4], 7/3),
    # Case 4: Multiple NaNs
    ([1.0, np.nan, 3.0, np.nan, 5.0], [0.1, 0.2, 0.3, 0.1, 0.3], 25/7),
    # Case 5: NaN with large weight (tests that weight is excluded)
    ([10.0, np.nan, 30.0], [1.0, 5.0, 2.0], 70/3),
    # Case 6: NaN with zero weight (should be same as excluding it)
    ([1.0, 2.0, np.nan], [0.5, 0.5, 0.0], 1.5),
])
def test_weighted_series_mean_nan_correctness(data, weights, expected):
    """Test that mean(skipna=True) returns numerically correct results."""
    result = WeightedSeries(data, weights=weights).mean(skipna=True)
    assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.parametrize("data, weights", [
    ([1.0, 2.0, np.nan, 4.0], [0.1, 0.2, 0.3, 0.4]),
    ([np.nan, 2.0, 3.0], [0.3, 0.3, 0.4]),
    ([1.0, np.nan], [0.6, 0.4]),
])
def test_weighted_series_mean_skipna_false_returns_nan(data, weights):
    """Test that mean(skipna=False) returns NaN when NaN present."""
    result = WeightedSeries(data, weights=weights).mean(skipna=False)
    assert np.isnan(result)


@pytest.mark.parametrize("data, weights, ddof, expected", [
    ([1.0, 2.0, np.nan, 4.0], [1, 1, 1, 3], 0, 1.6),
    ([1.0, 2.0, np.nan, 4.0], [1, 1, 1, 3], 1, 2.0),
    ([np.nan, 1.0, 2.0, 4.0], [1, 1, 1, 3], 0, 1.6),
    ([np.nan, 1.0, 2.0, 4.0], [1, 1, 1, 3], 1, 2.0),
    ([1.0, np.nan, 3.0, np.nan], [1, 1, 1, 1], 0, 1.0),
    ([1.0, np.nan, 3.0, np.nan], [1, 1, 1, 1], 1, 2.0),
    ([1.0, np.nan, 3.0, np.nan], [0.25, 0.25, 0.25, 0.25], 0, 1.0),
    ([1.0, np.nan, 3.0, np.nan], [0.25, 0.25, 0.25, 0.25], 1, 2.0),
])
def test_weighted_series_var_nan_correctness(data, weights, ddof, expected):
    """Test that var(skipna=True) returns numerically correct results."""
    result = WeightedSeries(data, weights=weights).var(skipna=True, ddof=ddof)
    assert_allclose(result, expected, rtol=1e-10)


@pytest.mark.parametrize("data, weights, ddof, expected", [
    ([1.0, 2.0, np.nan, 4.0], [1, 1, 1, 3], 0, np.sqrt(1.6)),
    ([1.0, 2.0, np.nan, 4.0], [1, 1, 1, 3], 1, np.sqrt(2.0)),
    ([np.nan, 1.0, 2.0, 4.0], [1, 1, 1, 3], 0, np.sqrt(1.6)),
    ([np.nan, 1.0, 2.0, 4.0], [1, 1, 1, 3], 1, np.sqrt(2.0)),
    ([1.0, np.nan, 3.0, np.nan], [1, 1, 1, 1], 0, 1.0),
    ([1.0, np.nan, 3.0, np.nan], [1, 1, 1, 1], 1, np.sqrt(2.0)),
    ([1.0, np.nan, 3.0, np.nan], [0.25, 0.25, 0.25, 0.25], 0, 1.0),
    ([1.0, np.nan, 3.0, np.nan], [0.25, 0.25, 0.25, 0.25], 1, np.sqrt(2.0)),
])
def test_weighted_series_std_nan_correctness(data, weights, ddof, expected):
    """Test that std(skipna=True) returns numerically correct results."""
    result = WeightedSeries(data, weights=weights).std(skipna=True, ddof=ddof)
    assert_allclose(result, expected, rtol=1e-10)


def test_weighted_series_all_nan_returns_nan():
    """Test that all statistical methods return NaN for all-NaN data."""
    data = [np.nan, np.nan, np.nan, np.nan, np.nan]
    weights = [0.3, 0.3, 0.4, 0.5, 0.1]
    series = WeightedSeries(data, weights=weights)

    assert np.isnan(series.mean(skipna=True))
    assert np.isnan(series.var(skipna=True, ddof=0))
    assert np.isnan(series.var(skipna=True, ddof=1))
    assert np.isnan(series.std(skipna=True))
    assert np.isnan(series.sem(skipna=True))
    assert np.isnan(series.skew(skipna=True))
    assert np.isnan(series.kurt(skipna=True))
    assert np.isnan(series.cov(series, ddof=0))
    assert np.isnan(series.cov(series, ddof=1))
    assert np.isnan(series.corr(series))


def test_weighted_series_equivalence_to_manual_filtering():
    """Test that skipna=True equals manual filtering of data and weights."""
    data = [1.0, np.nan, 3.0, np.nan, 5.0, 6.0]
    weights = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1]

    s = WeightedSeries(data, weights=weights)

    # Manual filtering approach
    mask = ~np.isnan(data)
    filtered_data = np.array(data)[mask]
    filtered_weights = np.array(weights)[mask]
    fs = WeightedSeries(filtered_data, weights=filtered_weights)

    # Results should be identical
    assert_allclose(s.mean(skipna=True), fs.mean(), rtol=1e-12)
    assert_allclose(s.var(skipna=True, ddof=0), fs.var(ddof=0), rtol=1e-12)
    assert_allclose(s.var(skipna=True, ddof=1), fs.var(ddof=1), rtol=1e-12)
    assert_allclose(s.std(skipna=True), fs.std(), rtol=1e-12)
    assert_allclose(s.sem(skipna=True), fs.sem(), rtol=1e-12)
    assert_allclose(s.skew(skipna=True), fs.skew(), rtol=1e-12)
    assert_allclose(s.kurt(skipna=True), fs.kurt(), rtol=1e-12)
    assert_allclose(s.cov(s, ddof=0), fs.cov(fs, ddof=0), rtol=1e-12)
    assert_allclose(s.cov(s, ddof=1), fs.cov(fs, ddof=1), rtol=1e-12)
    assert_allclose(s.corr(s), fs.corr(fs), rtol=1e-12)


def test_weighted_dataframe_nan_consistency():
    """Test that DataFrame.mean()[col] equals Series.mean() for same data."""
    data = [[1.0, np.nan, 3.0], [4.0, 5.0, np.nan]]
    weights = [0.4, 0.6]

    df = WeightedDataFrame(data, columns=['A', 'B', 'C'], weights=weights)
    df_result = df.mean(skipna=True)

    for col in ['A', 'B', 'C']:
        s = df[col]
        assert isinstance(s, WeightedSeries)
        series_result = s.mean(skipna=True)
        assert_allclose(df_result[col], series_result, rtol=1e-10)


def test_weighted_dataframe_mean_ground_truth():
    """Test DataFrame mean with ground truth values."""
    data = [[1.0, np.nan, 3.0],
            [4.0, 5.0, np.nan]]
    weights = [0.4, 0.6]
    expected_means = {'A': 2.8, 'B': 5.0, 'C': 3.0}

    df = WeightedDataFrame(data, columns=['A', 'B', 'C'], weights=weights)
    result = df.mean(skipna=True)

    for col, expected in expected_means.items():
        assert_allclose(result[col], expected, rtol=1e-10)


@pytest.fixture
def mcmc_df():
    np.random.seed(0)
    m, s = 0.5, 0.1

    def logL(x):
        return x, -((x-m)**2).sum(axis=-1)/2/s**2

    np.random.seed(0)
    x0, logL0 = logL(np.random.normal(m, s, 4))
    dat = []
    for _ in range(3000):
        dat.append(x0)
        x1, logL1 = logL(np.random.normal(x0, s/2))
        if np.log(np.random.rand()) < logL1 - logL0:
            x0, logL0 = x1, logL1

    return DataFrame(dat, columns=["x", "y", "z", "w"])


@pytest.fixture
def mcmc_wdf(mcmc_df):
    weights = mcmc_df.groupby(mcmc_df.columns.tolist(), sort=False).size()
    return WeightedDataFrame(mcmc_df.drop_duplicates(), weights=weights.values)


def test_mcmc_stats(mcmc_df, mcmc_wdf):
    df = mcmc_df
    wdf = mcmc_wdf
    assert_allclose(wdf.mean(), df.mean(), rtol=1e-12)
    assert_allclose(wdf.var(ddof=0), df.var(ddof=0), rtol=1e-12)
    assert_allclose(wdf.var(ddof=1), df.var(ddof=1), rtol=1e-12)
    assert_allclose(wdf.std(ddof=0), df.std(ddof=0), rtol=1e-12)
    assert_allclose(wdf.std(ddof=1), df.std(ddof=1), rtol=1e-12)
    assert_allclose(wdf.sem(ddof=0), df.sem(ddof=0), rtol=1e-12)
    assert_allclose(wdf.sem(ddof=1), df.sem(ddof=1), rtol=1e-12)
    assert_allclose(wdf.skew(), df.skew(), rtol=1e-12)
    assert_allclose(wdf.kurt(), df.kurt(), rtol=1e-12)
    assert_allclose(wdf.cov(ddof=0), df.cov(ddof=0), rtol=1e-12)
    assert_allclose(wdf.cov(ddof=1), df.cov(ddof=1), rtol=1e-12)
    assert_allclose(np.diag(wdf.cov(ddof=0)), wdf.var(ddof=0), rtol=1e-12)
    assert_allclose(np.diag(wdf.cov(ddof=1)), wdf.var(ddof=1), rtol=1e-12)
    assert_allclose(wdf.corr(), df.corr(), rtol=1e-12, atol=1e-12)
    assert_allclose(wdf.corrwith(wdf.x), df.corrwith(df.x),
                    rtol=1e-12, atol=1e-12)


def test_mcmc_series_stats(mcmc_df, mcmc_wdf):
    sx = mcmc_df.loc[:, 'x']
    sy = mcmc_df.loc[:, 'y']
    wsx = mcmc_wdf.loc[:, 'x']
    wsy = mcmc_wdf.loc[:, 'y']
    assert_allclose(wsx.mean(), sx.mean(), rtol=1e-12)
    assert_allclose(wsx.var(ddof=0), sx.var(ddof=0), rtol=1e-12)
    assert_allclose(wsx.var(ddof=1), sx.var(ddof=1), rtol=1e-12)
    assert_allclose(wsx.std(ddof=0), sx.std(ddof=0), rtol=1e-12)
    assert_allclose(wsx.std(ddof=1), sx.std(ddof=1), rtol=1e-12)
    assert_allclose(wsx.sem(ddof=0), sx.sem(ddof=0), rtol=1e-12)
    assert_allclose(wsx.sem(ddof=1), sx.sem(ddof=1), rtol=1e-12)
    assert_allclose(wsx.skew(), sx.skew(), rtol=1e-12)
    assert_allclose(wsx.kurt(), sx.kurt(), rtol=1e-12)
    assert_allclose(wsx.cov(wsy, ddof=0), sx.cov(sy, ddof=0), rtol=1e-12)
    assert_allclose(wsx.cov(wsy, ddof=1), sx.cov(sy, ddof=1), rtol=1e-12)
    assert_allclose(wsx.cov(wsx, ddof=0), sx.var(ddof=0), rtol=1e-12)
    assert_allclose(wsx.cov(wsx, ddof=1), sx.var(ddof=1), rtol=1e-12)
    assert_allclose(wsx.corr(wsy), sx.corr(sy), rtol=1e-12, atol=1e-12)


@pytest.fixture
def df_small():
    np.random.seed(42)
    ncol = 3
    ndat = 10
    dat = np.random.normal(loc=5, scale=1, size=(ndat, ncol))
    return DataFrame(dat, columns=["x", "y", "z"])


@pytest.fixture
def wdf_small(df_small):
    np.random.seed(42)
    w = np.random.rand(df_small.shape[0])
    return WeightedDataFrame(df_small.to_numpy(), weights=w,
                             columns=df_small.columns)


def test_WeightedDataFrame_hist(mcmc_df, mcmc_wdf):
    df_axes = mcmc_df.hist().flatten()
    wdf_axes = mcmc_wdf.hist().flatten()

    df_heights = [p.get_height() for ax in df_axes for p in ax.patches]
    wdf_heights = [p.get_height() for ax in wdf_axes for p in ax.patches]
    assert df_heights == wdf_heights

    df_widths = [p.get_width() for ax in df_axes for p in ax.patches]
    wdf_widths = [p.get_width() for ax in wdf_axes for p in ax.patches]
    assert df_widths == wdf_widths

    df_xys = [p.get_xy() for ax in df_axes for p in ax.patches]
    wdf_xys = [p.get_xy() for ax in wdf_axes for p in ax.patches]
    assert df_xys == wdf_xys

    df_axes = mcmc_df.plot.hist(subplots=True)
    wdf_axes = mcmc_wdf.plot.hist(subplots=True)

    df_heights = [p.get_height() for ax in df_axes for p in ax.patches]
    wdf_heights = [p.get_height() for ax in wdf_axes for p in ax.patches]
    assert df_heights == wdf_heights

    df_widths = [p.get_width() for ax in df_axes for p in ax.patches]
    wdf_widths = [p.get_width() for ax in wdf_axes for p in ax.patches]
    assert df_widths == wdf_widths

    df_xys = [p.get_xy() for ax in df_axes for p in ax.patches]
    wdf_xys = [p.get_xy() for ax in wdf_axes for p in ax.patches]
    assert df_xys == wdf_xys


def test_WeightedSeries_hist(mcmc_df, mcmc_wdf):

    fig, axes = plt.subplots(2)
    mcmc_df.x.hist(ax=axes[0])
    mcmc_wdf.x.hist(ax=axes[1])

    df_heights = [p.get_height() for p in axes[0].patches]
    wdf_heights = [p.get_height() for p in axes[1].patches]
    assert df_heights == wdf_heights

    df_widths = [p.get_width() for p in axes[0].patches]
    wdf_widths = [p.get_width() for p in axes[1].patches]
    assert df_widths == wdf_widths

    df_xys = [p.get_xy() for p in axes[0].patches]
    wdf_xys = [p.get_xy() for p in axes[1].patches]
    assert df_xys == wdf_xys

    fig, axes = plt.subplots(2)
    mcmc_df.x.plot.hist(ax=axes[0])
    mcmc_wdf.x.plot.hist(ax=axes[1])

    df_heights = [p.get_height() for p in axes[0].patches]
    wdf_heights = [p.get_height() for p in axes[1].patches]
    assert df_heights == wdf_heights

    df_widths = [p.get_width() for p in axes[0].patches]
    wdf_widths = [p.get_width() for p in axes[1].patches]
    assert df_widths == wdf_widths

    df_xys = [p.get_xy() for p in axes[0].patches]
    wdf_xys = [p.get_xy() for p in axes[1].patches]
    assert df_xys == wdf_xys


def test_KdePlot(mcmc_df, mcmc_wdf):
    bw_method = 0.3
    fig, axes = plt.subplots(2)
    mcmc_df.x.plot.kde(bw_method=bw_method, ax=axes[0])
    mcmc_wdf.x.plot.kde(bw_method=bw_method, ax=axes[1])
    df_line, wdf_line = axes[0].lines[0], axes[1].lines[0]
    assert (df_line.get_xdata() == wdf_line.get_xdata()).all()
    assert_allclose(df_line.get_ydata(),  wdf_line.get_ydata(), atol=1e-4)


def test_scatter_matrix(mcmc_df, mcmc_wdf):
    axes = scatter_matrix(mcmc_df)
    data = axes[0, 1].collections[0].get_offsets().data
    axes = orig_scatter_matrix(mcmc_df)
    orig_data = axes[0, 1].collections[0].get_offsets().data

    assert_allclose(data, orig_data)

    axes = scatter_matrix(mcmc_wdf)
    data = axes[0, 1].collections[0].get_offsets().data
    n = len(data)
    n_ = neff(mcmc_wdf.get_weights(), beta='equal')
    assert_allclose(n, n_, atol=np.sqrt(n))

    axes = orig_scatter_matrix(mcmc_wdf)
    orig_data = axes[0, 1].collections[0].get_offsets().data
    n = len(orig_data)
    assert n == len(mcmc_wdf)

    axes = scatter_matrix(mcmc_wdf, ncompress=50)
    n = len(axes[0, 1].collections[0].get_offsets().data)
    assert_allclose(n, 50, atol=np.sqrt(50))


def test_bootstrap_plot(mcmc_df, mcmc_wdf):
    bootstrap_plot(mcmc_wdf.x)
    bootstrap_plot(mcmc_wdf.x, ncompress=500)


def test_BoxPlot(mcmc_df, mcmc_wdf):
    mcmc_df.plot.box()
    mcmc_wdf.plot.box()

    fig, ax = plt.subplots()
    mcmc_df.boxplot(ax=ax)

    fig, ax = plt.subplots()
    mcmc_wdf.boxplot(ax=ax)

    fig, ax = plt.subplots()
    mcmc_df.x.plot.box(ax=ax)

    fig, ax = plt.subplots()
    mcmc_wdf.x.plot.box(ax=ax)

    mcmc_df.plot.box(subplots=True)
    mcmc_wdf.plot.box(subplots=True)

    mcmc_df['split'] = ''
    mcmc_df.loc[:len(mcmc_df)//2, 'split'] = 'A'
    mcmc_df.loc[len(mcmc_df)//2:, 'split'] = 'B'

    mcmc_wdf['split'] = ''
    mcmc_wdf.iloc[:len(mcmc_wdf)//2, -1] = 'A'
    mcmc_wdf.iloc[len(mcmc_wdf)//2:, -1] = 'B'

    mcmc_df.groupby('split').plot.box()
    mcmc_wdf.groupby('split').plot.box()

    for return_type in ['dict', 'both']:
        fig, ax = plt.subplots()
        mcmc_wdf.plot.box(return_type=return_type, ax=ax)
        fig, ax = plt.subplots()
        mcmc_wdf.boxplot(return_type=return_type, ax=ax)

    fig, ax = plt.subplots()
    mcmc_wdf.boxplot(xlabel='xlabel', ax=ax)
    fig, ax = plt.subplots()
    mcmc_wdf.boxplot(ylabel='ylabel', ax=ax)

    fig, ax = plt.subplots()
    if version.parse(matplotlib.__version__) >= version.parse('3.10.0'):
        mcmc_wdf.boxplot(orientation='horizontal', ax=ax)
    else:
        mcmc_wdf.boxplot(vert=False, ax=ax)

    fig, ax = plt.subplots()
    mcmc_wdf.boxplot(fontsize=30, ax=ax)


def test_ScatterPlot(mcmc_df, mcmc_wdf):
    mcmc_df.plot.scatter('x', 'y')
    ax = mcmc_wdf.plot.scatter('x', 'y')

    n = len(ax.collections[0].get_offsets().data)
    n_ = neff(mcmc_wdf.get_weights(), beta='equal')
    assert_allclose(n, n_, atol=np.sqrt(n))

    ax = mcmc_wdf.plot.scatter('x', 'y', ncompress=50)
    n = len(ax.collections[0].get_offsets().data)
    assert_allclose(n, 50, atol=np.sqrt(50))


def test_HexBinPlot(mcmc_df, mcmc_wdf):
    df_axes = mcmc_df.plot.hexbin('x', 'y', mincnt=1)
    wdf_axes = mcmc_wdf.plot.hexbin('x', 'y')

    df_data = df_axes.collections[0].get_offsets()
    wdf_data = wdf_axes.collections[0].get_offsets()
    assert_allclose(df_data, wdf_data)

    df_colors = df_axes.collections[0].get_facecolors()
    wdf_colors = wdf_axes.collections[0].get_facecolors()
    assert_allclose(df_colors, wdf_colors)

    plt.close("all")


def test_AreaPlot(mcmc_df, mcmc_wdf):
    fig, (ax1, ax2) = plt.subplots(1, 2)
    axes_df = mcmc_df.plot.area(ax=ax1)
    axes_wdf = mcmc_wdf.plot.area(ax=ax2)

    assert_allclose(axes_df.get_xlim(), axes_wdf.get_xlim(), rtol=1e-3)
    assert_allclose(axes_df.get_ylim(), axes_wdf.get_ylim(), rtol=1e-3)


def test_BarPlot(mcmc_df, mcmc_wdf):
    axes_bar = mcmc_wdf[5:10].plot.bar()
    axes_barh = mcmc_wdf[5:10].plot.barh()
    assert_array_equal(axes_bar.get_xticks(), axes_barh.get_yticks())
    assert_array_equal(axes_bar.get_yticks(), axes_barh.get_xticks())


def test_PiePlot(mcmc_df, mcmc_wdf):
    fig, ax = plt.subplots()
    mcmc_wdf[5:10].x.plot.pie(ax=ax)
    mcmc_wdf[5:10].plot.pie(subplots=True)


def test_LinePlot(mcmc_df, mcmc_wdf):
    fig, ax = plt.subplots()
    df_axes = mcmc_df.x.plot.line(ax=ax)
    assert_array_equal(mcmc_df.index, df_axes.lines[0].get_xdata())
    fig, ax = plt.subplots()
    wdf_axes = mcmc_wdf.x.plot.line(ax=ax)
    assert_array_equal(mcmc_wdf.index.droplevel('weights'),
                       wdf_axes.lines[0].get_xdata())
    wdf_axes = mcmc_wdf.plot.line()
    assert len(wdf_axes.lines) == len(mcmc_wdf.columns)


def test_multiindex(mcmc_wdf):
    np.random.seed(0)
    i1 = np.arange(len(mcmc_wdf.index))
    i2 = np.random.randint(0, len(mcmc_wdf.index), len(mcmc_wdf.index))
    i3 = np.random.randint(0, len(mcmc_wdf.index), len(mcmc_wdf.index))
    index = MultiIndex.from_arrays([i1, i2, i3], names=['A', 'B', 'C'])
    weights = mcmc_wdf.get_weights()
    wdf = WeightedDataFrame(mcmc_wdf.values, weights=weights, index=index)

    assert wdf.index.names == ['A', 'B', 'C', 'weights']
    assert_allclose(np.array([*wdf.index]).T, [i1, i2, i3, weights])

    assert wdf.reset_index().index.names == [None, 'weights']

    assert not np.array_equal(wdf.reset_index().columns, wdf.columns)
    assert_array_equal(wdf.reset_index(drop=True).columns, wdf.columns)

    new = wdf.copy()
    assert not np.array_equal(new.index, wdf.reset_index())
    new.reset_index(inplace=True)
    assert_array_equal(new.index, wdf.reset_index().index)

    wdf_ = wdf.reset_index(level='A')
    assert wdf_.index.names == ['B', 'C', 'weights']
    wdf_ = wdf.reset_index(level=['A', 'C'])
    assert wdf_.index.names == ['B', 'weights']

    assert_array_equal(wdf.get_weights(), weights)
    wdf_ = wdf.reorder_levels(['B', 'C', 'weights', 'A'])
    assert_array_equal(wdf_.get_weights(), weights)
    weights_ = np.random.rand(len(weights))
    assert_array_equal(wdf_.set_weights(weights_).get_weights(), weights_)

    wdf_ = wdf.droplevel('weights').set_weights(weights, level=2)
    assert wdf_.index.names == ['A', 'B', 'weights', 'C']
    assert_array_equal(wdf_.get_weights(), weights)

    wdf_ = wdf.set_weights(weights, level=2)
    assert wdf_.index.names == ['A', 'B', 'weights', 'C']
    assert_array_equal(wdf_.get_weights(), weights)


def test_weight_passing(mcmc_wdf):
    weights = mcmc_wdf.get_weights().copy()
    new_wdf = WeightedDataFrame(mcmc_wdf.copy(), weights=None)
    assert (new_wdf.get_weights() == mcmc_wdf.get_weights()).all()

    np.random.shuffle(weights)
    assert (mcmc_wdf.get_weights() != weights).any()

    new_wdf = WeightedDataFrame(mcmc_wdf.copy(), weights=weights)
    assert_array_equal(new_wdf.get_weights(), weights)


def test_set_weights(mcmc_wdf):
    weights_1 = mcmc_wdf.get_weights()
    weights_2 = np.random.rand(len(mcmc_wdf.index))

    assert_array_equal(mcmc_wdf.set_weights(weights_2).get_weights(),
                       weights_2)
    assert_array_equal(mcmc_wdf.get_weights(), weights_1)
    mcmc_wdf.set_weights(weights_2, inplace=True)
    assert_array_equal(mcmc_wdf.get_weights(), weights_2)

    assert mcmc_wdf.isweighted()
    assert not mcmc_wdf.set_weights(None).isweighted()
    assert_array_equal(mcmc_wdf.set_weights(None).get_weights(), 1)

    mcmc_wdf.set_weights(None, inplace=True)
    assert not mcmc_wdf.isweighted()
    assert mcmc_wdf.set_weights(None) is not mcmc_wdf

    mcmc_id = id(mcmc_wdf)
    mcmc_wdf.set_weights(None, inplace=True)
    assert id(mcmc_wdf) == mcmc_id
    assert not mcmc_wdf.isweighted()


def test_drop_weights(mcmc_wdf):
    assert mcmc_wdf.isweighted()
    noweights = mcmc_wdf.drop_weights()
    assert not noweights.isweighted()
    assert_array_equal(noweights, mcmc_wdf)
    pandas.testing.assert_frame_equal(noweights.drop_weights(), noweights)
    assert noweights.drop_weights() is not noweights


def test_blank_axis_labels(df_small, wdf_small):
    for df in df_small, wdf_small:
        assert df.plot.area().get_xlabel() == ""
        assert df.plot.bar().get_xlabel() == ""
        assert df.plot.barh().get_ylabel() == ""


def test_get_index(wdf_small):
    wdf_small.index = wdf_small.index.rename(('foo', 'weights'))
    assert wdf_small.plot.area().get_xlabel() == "foo"
    assert wdf_small.plot.bar().get_xlabel() == "foo"
    assert wdf_small.plot.barh().get_ylabel() == "foo"
    for plot in [wdf_small.plot.area, wdf_small.plot.bar, wdf_small.plot.barh]:
        assert plot(xlabel="my xlabel").get_xlabel() == "my xlabel"

    idx = wdf_small.index.to_frame().to_numpy().T
    wdf_small.index = MultiIndex.from_arrays([idx[0], idx[0], idx[1]],
                                             names=('foo', 'bar', 'weights'))
    assert wdf_small.plot.bar().get_xlabel() == "foo,bar"
    assert wdf_small.plot.barh().get_ylabel() == "foo,bar"
    wdf_small.index = MultiIndex.from_arrays([idx[0], idx[0], idx[1]],
                                             names=(None, None, 'weights'))
    assert wdf_small.plot.bar().get_xlabel() == ""
    assert wdf_small.plot.barh().get_ylabel() == ""


def test_style(mcmc_wdf):
    style_dict = dict(x='c', y='y', z='m', w='k')
    ax = mcmc_wdf.plot.kde(style=style_dict)
    assert all([line.get_color() == to_rgba(c)
                for line, c in zip(ax.get_lines(), ['c', 'y', 'm', 'k'])])

    with pytest.raises(TypeError):
        ax = mcmc_wdf.plot.hist_2d('x', 'y', style='c')
    with pytest.raises(TypeError):
        ax = mcmc_wdf.plot.kde_2d('x', 'y', style='c')
    with pytest.raises(TypeError):
        ax = mcmc_wdf.plot.scatter_2d('x', 'y', style='c')


def test_read_csv(tmp_path, mcmc_wdf):
    filename = tmp_path / 'mcmc_wdf.csv'

    mcmc_wdf.to_csv(filename)
    mcmc_wdf_ = read_csv(filename)
    pandas.testing.assert_frame_equal(mcmc_wdf, mcmc_wdf_)

    mcmc_wdf.set_weights(np.random.rand(mcmc_wdf.shape[1]),
                         axis=1, inplace=True)
    mcmc_wdf.to_csv(filename)
    mcmc_wdf_ = read_csv(filename)
    pandas.testing.assert_frame_equal(mcmc_wdf, mcmc_wdf_)

    mcmc_wdf = mcmc_wdf.drop_weights(axis=0)
    mcmc_wdf.to_csv(filename)
    mcmc_wdf_ = read_csv(filename)
    pandas.testing.assert_frame_equal(mcmc_wdf, mcmc_wdf_)

    mcmc_wdf = mcmc_wdf.drop_weights(axis=1)
    mcmc_wdf.to_csv(filename)
    mcmc_wdf_ = read_csv(filename)
    pandas.testing.assert_frame_equal(mcmc_wdf, mcmc_wdf_)


def test_quantile_ignores_nan():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(1000, 2))
    data[:300, 1] = np.nan
    df = WeightedDataFrame(data, columns=['A', 'B'], weights=rng.random(1000))
    valid = df[300:]

    assert_allclose(df.median()['B'], valid.median()['B'])
    assert_allclose(df.median()['A'], df.A.median())
    q = [0.1, 0.5, 0.9]
    assert_allclose(df.quantile(q)['B'], valid.quantile(q)['B'])
    assert_allclose(df.B.quantile(q), valid.B.quantile(q))
    assert np.isnan(WeightedSeries([np.nan]*2, weights=[1., 2.]).median())
    assert np.isnan(
        WeightedSeries([np.nan]*2, weights=[1., 2.]).quantile(q)
    ).all()
    assert WeightedSeries([1, np.nan], weights=[1., 2.]).median() == 1
    assert np.isnan(WeightedSeries([1, np.nan], weights=[0., 2.]).median())

    # unweighted series should agree with pandas
    series = pandas.Series(data[:, 1])
    assert_allclose(WeightedSeries(series).median(), series.median(),
                    atol=1e-2)

    np.random.seed(0)
    limits = df.B.credibility_interval()
    assert np.isfinite(limits).all()
    np.random.seed(0)
    assert_allclose(limits, valid.B.credibility_interval(), atol=0.3)


@pytest.mark.parametrize('shape', [(6, 6), (6, 4)])
@pytest.mark.parametrize('dtype', [int, float])
def test_statistics_axis_1(shape, dtype):
    """Statistics of a transposed frame match those of the frame itself."""
    rng = np.random.default_rng(0)
    weights = rng.integers(1, 10, shape[0]).astype(dtype)
    df = WeightedDataFrame(rng.normal(size=shape), weights=weights)
    for stat in ['mean', 'var', 'std', 'sem', 'skew', 'kurt', 'median']:
        assert_allclose(getattr(df.T, stat)(axis=1), getattr(df, stat)())
    assert_allclose(df.T.quantile([0.25, 0.75], axis=1),
                    df.quantile([0.25, 0.75]))
    assert_allclose(df.T.quantile(0.5, axis='columns'), df.quantile(0.5))


def test_corrwith_nan():
    rng = np.random.default_rng(0)
    left = WeightedDataFrame(rng.normal(size=(300, 2)), columns=['A', 'B'],
                             weights=rng.random(300))
    right = left + rng.normal(size=(300, 2))
    right.iloc[:150, 0] = np.nan
    corr = left.corrwith(right)
    assert_allclose(corr['A'], left[150:].corrwith(right[150:])['A'])
    assert_allclose(corr['B'], left.B.corr(right.B))
    assert_allclose(left.corrwith(left + 0 * right), 1)
    assert_allclose(left.T.corrwith(right.T, axis=1), corr)


def test_series_cov_partial_overlap():
    rng = np.random.default_rng(0)
    df = WeightedDataFrame(rng.normal(size=(100, 2)), columns=['A', 'B'],
                           weights=rng.random(100))
    assert_allclose(df.A.cov(df.B[30:]), df.A[30:].cov(df.B[30:]))
