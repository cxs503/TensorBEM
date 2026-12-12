"""Linear ship experiments. Boundary solves on configuration, exact harmonic
or steady-state sampling afterwards. SI, x forward, y port, z up; exp(-i wt).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter

import numpy as np

from . import free_surface_solver3d as bem
from . import nk_panel3d as nk
from .geometry3d import WettedHullMesh
from .wigley_hydrostatics import wigley_wetted_hull_mesh


@dataclass(frozen=True)
class Vessel:
    name: str
    mesh: WettedHullMesh
    mass_kg: float
    restoring_n_m: float
    rho: float = 1025.
    gravity: float = 9.80665
    chief: bool = False


def wigley(sections=20, levels=6):
    mesh = wigley_wetted_hull_mesh(3., .3, .1875, n_sections=sections, n_levels=levels)
    return Vessel("Wigley", mesh, 76.875, 1025 * 9.80665 * mesh.waterplane_area, chief=True)


@dataclass(frozen=True)
class Sea:
    period_s: float = 1.2
    amplitude_m: float = .01
    wave_bearing_deg: float = 180.
    heading_deg: float = 0.
    speed_m_s: float = 0.
    dt_s: float = .04

    def validate(self):
        for value in asdict(self).values():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Expected finite SI parameters")
        if not (0.001 <= self.dt_s <= 0.1 and 0 <= self.speed_m_s <= 2):
            raise ValueError("Invalid step or speed")
        if not (0.6 <= self.period_s <= 20 and self.amplitude_m >= 0):
            raise ValueError("Invalid wave period or amplitude")
        if abs(self.heading_deg) > 360 or abs(self.wave_bearing_deg) > 360:
            raise ValueError("Angles must be within ±360 degrees")
        if self.speed_m_s and (self.amplitude_m or self.speed_m_s < .6):
            raise ValueError("Steady Wigley requires calm water and 0.6–2 m/s")


def _surface(vertices):
    # Two disconnected observation strips wholly outside the wetted body.
    x, y = vertices[:, 0], vertices[:, 1]
    length = np.ptp(x)
    strip = np.linspace(max(abs(y)) + .02 * length, .48 * length, 5)
    xs = np.linspace(x.min() - .45 * length, x.max() + .1 * length, 25)
    ys = np.r_[-strip[::-1], strip]
    xx, yy = np.meshgrid(xs, ys)
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    faces = []
    for row in range(len(ys) - 1):
        if row == len(strip) - 1:
            continue
        for col in range(len(xs) - 1):
            i = row * len(xs) + col
            j = i + len(xs)
            faces.extend([[i, i + 1, j], [i + 1, j + 1, j]])
    return xy, faces


class ShipResponse:
    """Evaluate a fresh native boundary solution and sample it at fixed times.

    The archive consumer acknowledges a sample before advancing. Reconfiguration
    creates a separate run with a new immutable geometry/parameter binding.
    """

    def __init__(self, sea=Sea(), vessel=None):
        started = perf_counter()
        sea.validate()
        self.sea = sea
        self.vessel = vessel if vessel is not None else wigley()
        if not all(math.isfinite(x) and x > 0 for x in (
                self.vessel.mass_kg, self.vessel.restoring_n_m, self.vessel.rho, self.vessel.gravity)):
            raise ValueError("Invalid mass, stiffness, density or gravity")
        self.yaw = math.radians(sea.heading_deg)
        self.direction = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.])
        if sea.speed_m_s:
            if vessel is not None:
                raise ValueError("Steady mode uses its own Wigley quadrilateral mesh")
            self._steady()
        else:
            self._regular()
        if not all(np.isfinite(a).all() for a in (self.pressure, self.loads, self.eta, self.heave)):
            raise ArithmeticError("Nonfinite response")
        self.setup_s = perf_counter() - started
        self.reset()

    def _regular(self):
        sea, ship = self.sea, self.vessel
        mesh = ship.mesh
        self.vertices, self.faces = mesh.vertices, mesh.faces
        self.xy, self.water_faces = _surface(self.vertices)
        w = self.omega = 2 * math.pi / sea.period_s
        k = w**2 / ship.gravity
        if k * sea.amplitude_m > .1 or sea.amplitude_m > -.25 * mesh.vertices[:, 2].min():
            raise ValueError("Outside small-wave envelope")
        beta = math.radians(sea.wave_bearing_deg - sea.heading_deg)
        ops = bem.assemble_free_surface_operators_3d(
            mesh, k, chief_points="auto" if ship.chief else None)
        params = dict(operators=ops, density=ship.rho, gravity=ship.gravity)
        rad = bem.solve_radiation_3d(mesh, k, modes=[2], **params)
        diff = bem.solve_diffraction_3d(mesh, k, wave_angle=beta, **params)
        a, b = float(rad.added_mass[0, 0]), float(rad.damping[0, 0])
        if b < 0:
            raise ArithmeticError("Negative radiation damping")
        impedance = ship.restoring_n_m - w**2 * (ship.mass_kg + a) - 1j * w * b
        rao = diff.excitation_force[2] / impedance
        self.heave = sea.amplitude_m * rao
        velocity = -1j * w * self.heave
        # Positive pressure is compressive. Loads are body-frame dynamic
        # pressure resultants about the input waterline origin, before restoring.
        radiation = velocity * rad.potentials[:, 0]
        self.pressure = 1j * w * ship.rho * (sea.amplitude_m * diff.total_potential + radiation)
        normals = bem.rigid_body_normals_3d(mesh)
        self.loads = -(mesh.areas * self.pressure) @ normals
        targets = np.column_stack([self.xy, np.zeros(len(self.xy))])
        single, double = bem._build_target_operators_3d(
            targets, mesh, k, self_interaction=False, rankine_order=5)
        incident, _ = bem.incident_airy_wave_3d(
            targets, k, amplitude=sea.amplitude_m, wave_angle=beta, gravity=ship.gravity)
        flux = sea.amplitude_m * diff.incident_normal_velocity - velocity * normals[:, 2]
        phi = incident + single @ flux + double @ (sea.amplitude_m * diff.scattered_potential + radiation)
        self.eta = 1j * w / ship.gravity * phi
        drive = sea.amplitude_m * diff.excitation_force[2]
        self.diagnostics = dict(method="linear-guided-heave", chief=ship.chief, A33_kg=a, B33_Ns_m=b,
            rao_m_m=float(abs(rao)), rao_phase_rad=float(np.angle(rao)),
            condition=float(ops.condition_number), residual=float(max(
                np.max(rad.relative_residual), np.max(diff.relative_residual))),
            balance_N=float(abs(self.loads[2] + (w**2 * ship.mass_kg - ship.restoring_n_m) * self.heave)),
            power_balance_W=float(abs(np.real(drive * velocity.conjugate()) - b * abs(velocity)**2) / 2))

    def _steady(self):
        ship = self.vessel
        speed = self.sea.speed_m_s
        mesh = nk.wigley_half_panels(3., .3, .1875, 12, 4)
        result = nk.solve_nk_panel(mesh, speed, rho=ship.rho, g=ship.gravity, L_ref=3.)
        mirror = np.array([1., -1., 1.])
        corners = np.concatenate([mesh.corners, mesh.corners * mirror])
        self.vertices = corners.reshape(-1, 3)
        self.faces = (4 * np.arange(len(corners))[:, None, None]
                      + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
        normals = np.vstack([mesh.normals, mesh.normals * mirror])
        centers = np.vstack([mesh.centroids, mesh.centroids * mirror])
        p = np.tile(ship.rho * speed * result.dphidx_hull, 2)
        self.pressure = np.repeat(p, 2)
        forces = -p[:, None] * normals * np.tile(mesh.areas, 2)[:, None]
        self.loads = np.r_[forces.sum(axis=0), np.cross(centers, forces).sum(axis=0)]
        self.xy, self.water_faces = _surface(self.vertices)
        self.eta = nk.free_surface_elevation(self.xy, mesh, result.sigma, speed, g=ship.gravity)
        self.heave = self.omega = 0.
        self.diagnostics = dict(method="steady-neumann-kelvin", condition=result.extra["condition_number"],
            residual=result.bc_residual, half_body_Fx_N=result.wave_resistance,
            symmetry_check_N=float(abs(self.loads[0] - 2 * result.wave_resistance)))

    def reset(self):
        self.seq = 0
        self.paused = True

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def advance(self):
        if self.paused:
            raise RuntimeError("Resume before advancing")
        self.seq += 1

    def describe(self):
        return dict(schema="tensorbem.ship-model/1", name=self.vessel.name, parameters=asdict(self.sea),
                    setupS=self.setup_s, diagnostics=self.diagnostics, surfaceXYm=self.xy.tolist(),
                    surfaceTriangles=self.water_faces, rhoKgM3=self.vessel.rho, gravityMS2=self.vessel.gravity,
                    massKg=self.vessel.mass_kg, stiffnessNm=self.vessel.restoring_n_m)

    def sample(self):
        """Current deterministic sample. Repeated reads never move the clock."""
        t = self.seq * self.sea.dt_s
        phase = np.exp(-1j * self.omega * t)
        displacement = float((self.heave * phase).real)
        speed = self.sea.speed_m_s * self.direction
        position = speed * t
        position[2] = displacement
        speed[2] = (-1j * self.omega * self.heave * phase).real
        loads = (self.loads * phase).real
        return dict(schema="tensorbem.ship-state/1", seq=self.seq, timeS=t, dtS=self.sea.dt_s,
                    translationM=position.tolist(),
                    quaternionWxyz=[math.cos(self.yaw / 2), 0., 0., math.sin(self.yaw / 2)],
                    velocityWorldMS=speed.tolist(), angularVelocityRadS=[0.] * 3,
                    accelerationWorldMS2=[0., 0., -self.omega**2 * displacement],
                    angularAccelerationRadS2=[0.] * 3, forceBodyN=loads[:3].tolist(),
                    momentBodyNm=loads[3:].tolist(), pressurePa=(self.pressure * phase).real.tolist(),
                    elevationM=(self.eta * phase).real.tolist())
