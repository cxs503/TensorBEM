import math
import numpy as np
import pytest
pytest.importorskip('torch')
from tensorbem.geometry3d import TriangleMesh, icosphere
from tensorbem.shape_gradient import added_mass_value
from tensorbem.shape_directional_ad import added_mass_directional


@pytest.mark.parametrize('mode',[0,1,2])
@pytest.mark.parametrize('subdiv',[0,1])
def test_matched_discrete_value_and_direction(subdiv,mode):
    base=icosphere(subdiv)
    mesh=TriangleMesh(base.vertices*np.array([1.6,1.,.7]),base.faces)
    d=np.random.default_rng(42).normal(size=mesh.vertices.shape)*.1
    ref=added_mass_value(mesh,dof=mode,quadrature_order=6)
    a,b,c=[added_mass_directional(mesh,d,dof=mode,backend=m,quadrature_order=6)
           for m in ('analytic','ad','fd')]
    for row in (a,b,c): assert abs(row[0]-ref)<1e-11*max(1.,abs(ref))
    assert abs(a[1]-b[1])<1e-11*max(1.,abs(a[1]))
    assert abs(a[1]-c[1])<1e-7*max(1.,abs(a[1]))


@pytest.mark.parametrize('backend',['analytic','ad','fd'])
def test_scaling_and_translation(backend):
    mesh=icosphere(0)
    a,g=added_mass_directional(mesh,mesh.vertices,backend=backend,quadrature_order=6)
    assert abs(g-3*a)<1e-7*abs(a)
    _,g=added_mass_directional(mesh,np.ones_like(mesh.vertices),backend=backend,quadrature_order=6)
    assert abs(g)<1e-8


def test_sphere_refinement():
    ref=2*math.pi/3
    errors=[]
    for s in (0,1,2):
        m=icosphere(s)
        a,g=added_mass_directional(m,m.vertices,quadrature_order=8,backend='analytic')
        errors.append(abs(a/ref-1))
        assert abs(g-3*a)<1e-10*abs(a)
    assert errors[2]<errors[1]<errors[0] and errors[2]<.05


def test_self_and_offdiagonal_blocking():
    mesh=icosphere(0);d=np.random.default_rng(7).normal(size=mesh.vertices.shape)*.1
    for mode in ('analytic','ad'):
        a=added_mass_directional(mesh,d,quadrature_order=6,block_rows=1,backend=mode)
        b=added_mass_directional(mesh,d,quadrature_order=6,block_rows=20,backend=mode)
        np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)


def test_no_ad_and_rejection(monkeypatch):
    import tensorbem.shape_directional_ad as mod
    def forbidden(*a,**kw): raise AssertionError('AD invoked')
    monkeypatch.setattr(mod,'jvp',forbidden)
    m=icosphere(0)
    for mode in ('analytic','fd'): added_mass_directional(m,m.vertices,backend=mode)
    with pytest.raises(ValueError,match='direction'): added_mass_directional(m,np.zeros((1,3)))
    with pytest.raises(ValueError,match='backend'): added_mass_directional(m,m.vertices,backend='bad')
    with pytest.raises(ValueError): added_mass_directional(m,-m.vertices,backend='fd',fd_step=1.)
