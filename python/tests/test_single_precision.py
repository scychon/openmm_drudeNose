import numpy as np
import openmm as mm
from openmm import unit
from drudetgnhplugin import DrudeTGNHIntegrator

system = mm.System()

system.addParticle(11.6)
system.addParticle(0.4)
system.addParticle(12.0)

drude = mm.DrudeForce()
drude.addParticle(
    1, 0, -1, -1, -1,
    -0.5, 0.001, 1.0, 1.0
)
system.addForce(drude)

bond = mm.HarmonicBondForce()
bond.addBond(0, 2, 0.15, 1000.0)
system.addForce(bond)

integrator = DrudeTGNHIntegrator(
    300.0, 1.0,
    1.0, 1.0,
    0.001, 5, 3,
    True, True
)

integrator.addTempGroup()

for i in range(system.getNumParticles()):
    integrator.addParticleTempGroup(0)

integrator.setMaxDrudeDistance(0.025)

platform = mm.Platform.getPlatformByName("CUDA")

print("Creating CUDA context...", flush=True)

context = mm.Context(
    system,
    integrator,
    platform,
    {"Precision": "single",
     "DeterministicForces": "true"}
)

print("CUDA context created", flush=True)

context.setPositions([
    mm.Vec3(0.000, 0.0, 0.0),
    mm.Vec3(0.001, 0.0, 0.0),
    mm.Vec3(0.150, 0.0, 0.0)
] * unit.nanometer)

context.setVelocitiesToTemperature(300, 12345)

# The original scaling-buffer bug caused near-total loss of kinetic energy.
# Use a broad lower bound rather than requiring a particular trajectory.
masses = np.array([
    system.getParticleMass(i).value_in_unit(unit.dalton)
    for i in range(system.getNumParticles())
])
initial_vel = context.getState(getVelocities=True).getVelocities(
    asNumpy=True
).value_in_unit(unit.nanometer / unit.picosecond)
initial_ke = 0.5 * np.sum(masses[:, None] * initial_vel**2)
assert np.isfinite(initial_ke) and initial_ke > 0

print("Starting integration...", flush=True)

for step in range(10):
    integrator.step(10)

    state = context.getState(
        getEnergy=True,
        getPositions=True,
        getVelocities=True
    )

    pe = state.getPotentialEnergy()
    ke = state.getKineticEnergy()
    assert np.isfinite(pe.value_in_unit(unit.kilojoule_per_mole))
    assert np.isfinite(ke.value_in_unit(unit.kilojoule_per_mole))

    pos = state.getPositions(asNumpy=True)
    vel = state.getVelocities(asNumpy=True)
    velocities = vel.value_in_unit(unit.nanometer / unit.picosecond)
    direct_ke = 0.5 * np.sum(masses[:, None] * velocities**2)
    assert direct_ke > 0.01 * initial_ke, (
        f"Unexpected kinetic energy collapse at step {(step+1)*10}: "
        f"{direct_ke} kJ/mol (initial: {initial_ke} kJ/mol)"
    )

    assert np.isfinite(
        pos.value_in_unit(unit.nanometer)
    ).all()

    assert np.isfinite(
        vel.value_in_unit(
            unit.nanometer / unit.picosecond
        )
    ).all()

    print(
        f"Step {(step+1)*10:4d}: "
        f"PE={pe}, KE={ke}",
        flush=True
    )

print("PASS: single-precision velocity scaling")
