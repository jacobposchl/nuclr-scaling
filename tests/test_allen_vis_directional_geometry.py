"""Numerical invariants of the directional cell-type analysis."""

import numpy as np

from src.artifacts.allen_vis_directional_geometry import (
    class_parameters, contrast_basis, projected_geometry, transport_scores, variance_components,
)


def test_orthogonal_expansion_preserves_projected_separation():
    x = np.array([[-3., -1., 0.], [-1., 1., 0.], [1., -1., 0.], [3., 1., 0.]])
    y = np.array(['A', 'A', 'B', 'B'])
    u = np.array([1., 0., 0.])
    before = projected_geometry(x, y, 'A', 'B', u, np.zeros(3))
    expanded = x.copy()
    expanded[:, 1] *= 100
    after = projected_geometry(expanded, y, 'A', 'B', u, np.zeros(3))
    assert before == after
    np.testing.assert_allclose(before['gap'], 4)
    np.testing.assert_allclose(before['pooled_sd'], 1)
    v1 = variance_components(x[y == 'A'], u[:, None])
    v2 = variance_components(expanded[y == 'A'], u[:, None])
    assert v2['total_variance'] > v1['total_variance']
    np.testing.assert_allclose(v2['parallel_variance'], v1['parallel_variance'])


def test_projection_origin_and_sign():
    x = np.array([[-3., 7.], [-1., 7.], [1., 7.], [3., 7.]])
    y = np.array(['A', 'A', 'B', 'B'])
    u = np.array([1., 0.])
    original = projected_geometry(x, y, 'A', 'B', u, np.zeros(2))
    shifted = projected_geometry(x + 9, y, 'A', 'B', u, np.full(2, 9))
    assert original == shifted
    flipped = projected_geometry(x, y, 'A', 'B', -u, np.zeros(2))
    assert flipped['standardized_gap'] == -original['standardized_gap']


def test_multiclass_span_ignores_common_weight_and_counts_rank():
    readout = dict(classes=np.array(['A', 'B', 'C']), coef=np.array([[1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]]), intercept=np.zeros(3))
    basis = contrast_basis(readout)
    assert basis.shape == (3, 2)
    shifted = dict(readout, coef=readout['coef'] + np.array([100., 30., 4.]))
    second = contrast_basis(shifted)
    np.testing.assert_allclose(basis @ basis.T, second @ second.T, atol=1e-12)
    binary = dict(classes=np.array(['A', 'B']), coef=np.array([[1., 2., 3.]]), intercept=np.array([4.]))
    weights, intercept = class_parameters(binary)
    np.testing.assert_array_equal(weights[0], 0)
    np.testing.assert_array_equal(weights[1], binary['coef'][0])
    np.testing.assert_array_equal(intercept, [0, 4])
    assert contrast_basis(binary).shape == (3, 1)


def test_transport_uses_each_animals_excluded_fold_head():
    anchor = dict(classes=np.array(['A', 'B']), folds=np.array([0, 0, 1, 1]),
                  fold_coef=np.array([[[1., 0.]], [[0., 2.]]]), fold_intercept=np.array([[3.], [5.]]))
    x = np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    expected = np.array([[0., 4.], [0., 6.], [0., 17.], [0., 21.]])
    np.testing.assert_array_equal(transport_scores(x, anchor), expected)
