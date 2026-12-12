"""Numerical and state regressions for native ship sampling."""
import math

import numpy as np
import pytest

from tensorbem.ship_response import Sea, ShipResponse, wigley


def test_regular_state_and_panel_balance():
    s = ShipResponse(Sea(heading_deg=45), wigley(10, 3))
    initial = s.sample()
    with pytest.raises(RuntimeError):
        s.advance()
    s.resume()
    for i in range(31):
        a = s.sample()
        assert a["seq"] == i and a["timeS"] == i * .04
        assert len(a["elevationM"]) == len(s.xy)
        assert np.linalg.norm(a["quaternionWxyz"]) == pytest.approx(1.)
        m = s.vessel.mesh
        f = -np.asarray(a["pressurePa"])[:, None] * m.areas[:, None] * m.normals
        np.testing.assert_allclose(f.sum(axis=0), a["forceBodyN"], atol=1e-10)
        np.testing.assert_allclose(np.cross(m.centroids, f).sum(axis=0), a["momentBodyNm"], atol=1e-10)
        net = f[:, 2].sum() - a["translationM"][2] * s.vessel.restoring_n_m
        assert net == pytest.approx(s.vessel.mass_kg * a["accelerationWorldMS2"][2], abs=1e-10)
        s.advance()
    np.testing.assert_allclose(a["pressurePa"], initial["pressurePa"], atol=1e-10)
    assert s.diagnostics["power_balance_W"] < 1e-10
    s.pause()
    assert s.sample() == s.sample()
    s.reset()
    assert s.sample() == initial and s.paused
    scaled = ShipResponse(Sea(wave_bearing_deg=135, amplitude_m=.005), s.vessel)
    np.testing.assert_allclose(scaled.eta * 2, s.eta, atol=1e-11)
    np.testing.assert_allclose(scaled.pressure * 2, s.pressure, atol=1e-11)


def test_nk_steady_tracking_and_symmetry():
    s = ShipResponse(Sea(speed_m_s=1., amplitude_m=0., heading_deg=90))
    s.resume()
    s.advance()
    a = s.sample()
    np.testing.assert_allclose(a["translationM"], [0, .04, 0], atol=1e-12)
    assert len(a["pressurePa"]) == len(s.faces)
    assert abs(a["forceBodyN"][1]) < 1e-10
    assert s.diagnostics["symmetry_check_N"] < 1e-10
    assert s.diagnostics["residual"] < 1e-10


@pytest.mark.parametrize("sea", [Sea(speed_m_s=1), Sea(period_s=math.nan),
                                 Sea(amplitude_m=-1), Sea(dt_s=0), Sea(heading_deg=361)])
def test_unsupported_inputs(sea):
    with pytest.raises(ValueError):
        ShipResponse(sea)
