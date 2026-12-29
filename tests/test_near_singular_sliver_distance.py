import itertools
import numpy as np
import pytest
from tensorbem.near_singular import triangle_distances_and_sizes

ASPECTS = (1., 1e-4, 1e-7, 1e-8, 1e-10)
SCALES = (.1, 1., 10.)
PERMS = tuple(itertools.permutations(range(3)))

def rotation():
    # Fixed proper orthogonal transform with no axis alignment.
    axis = np.array([1., 2., 3.]); axis /= np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = .731
    return np.eye(3) + np.sin(angle)*K + (1-np.cos(angle))*(K@K)

@pytest.mark.parametrize('aspect', ASPECTS)
def test_sliver_interior(aspect):
    for scale, perm, side in itertools.product(SCALES, PERMS, (-1, 1)):
        tri = scale*np.array([[0.,0.,0.],[1.,0.,0.],[1.,aspect,0.]])
        x = scale*np.array([.75,.25*aspect,side*.1*aspect])
        with np.errstate(all='raise'):
            d,h = triangle_distances_and_sizes(x, *tri[list(perm)][:,None,:])
        np.testing.assert_allclose(d, scale*.1*aspect, rtol=1e-8, atol=0)
        np.testing.assert_allclose(h, scale*np.hypot(1.,aspect), rtol=1e-14)

@pytest.mark.parametrize('aspect', ASPECTS)
def test_rotated_mixed_batch(aspect):
    R = rotation()
    for scale, side, footprint in itertools.product(SCALES, (-1,1), ('inside','edge','vertex','outside')):
        tri = np.array([[0.,0.,0.],[1.,0.,0.],[1.,aspect,0.]])
        if footprint == 'inside':
            xy, horizontal = (.75,.25*aspect), 0.
        elif footprint == 'edge':
            xy, horizontal = (.75,0.), 0.
        elif footprint == 'vertex':
            xy, horizontal = (1.,aspect), 0.
        else:
            xy, horizontal = (.75,-.2*aspect), .2*aspect
        x = scale*np.array([*xy,side*.1*aspect])@R.T
        # Include all windings and one far ordinary panel in a mixed batch.
        batch = np.stack([scale*tri[list(p)]@R.T for p in PERMS]+[scale*(np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])+[0.,0.,2.])@R.T])
        with np.errstate(all='raise'):
            d,h = triangle_distances_and_sizes(x,*batch.transpose(1,0,2))
        ref = scale*np.hypot(horizontal,.1*aspect)
        # Rotating coordinates introduces O(eps*scale) absolute roundoff;
        # use a scale-aware bound rather than impossible uniform relative accuracy.
        np.testing.assert_allclose(d[:6], ref, rtol=1e-8, atol=2e-14*scale)
        np.testing.assert_allclose(h[:6],scale*np.hypot(1.,aspect),rtol=1e-14)
        assert np.isfinite(d[6]) and d[6] > scale

def test_degenerate_rejected():
    with pytest.raises(ValueError, match='non-degenerate'):
        triangle_distances_and_sizes(np.array([0.,1.,0.]),np.array([[0.,0.,0.]]),np.array([[1.,0.,0.]]),np.array([[2.,0.,0.]]))

@pytest.mark.parametrize('aspect', (1e-4,1e-7,1e-8,1e-10))
def test_all_long_edges(aspect):
    R = rotation()
    for scale, side in itertools.product(SCALES, (-1,1)):
        tri = scale*np.array([[0.,0.,0.],[1.,0.,0.],[.5,aspect,0.]])@R.T
        x = scale*np.array([.5,.25*aspect,side*.1*aspect])@R.T
        batch = np.stack([tri[list(p)] for p in PERMS])
        with np.errstate(all='raise'):
            d,_ = triangle_distances_and_sizes(x,*batch.transpose(1,0,2))
        np.testing.assert_allclose(d,scale*.1*aspect,rtol=1e-8,atol=2e-14*scale)
