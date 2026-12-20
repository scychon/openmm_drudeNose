import numpy as np
import openmm as mm
from openmm import unit
from drudetgnhplugin import DrudeTGNHIntegrator


def run(order):
    n = len(order)
    inverse = {old: new for new, old in enumerate(order)}

    masses = [11.6, 0.4, 12.0] * 2

    positions = np.array([
        [0.000, 0.0, 0.0],
        [0.001, 0.0, 0.0],
        [0.150, 0.0, 0.0],
        [1.000, 0.0, 0.0],
        [1.001, 0.0, 0.0],
        [1.150, 0.0, 0.0],
    ])

    velocities = np.array([
        [ 0.20, 0.10, 0.05],
        [ 0.21, 0.09, 0.05],
        [ 0.15, 0.12, 0.07],
        [-0.30, 0.20, 0.10],
        [-0.31, 0.21, 0.10],
        [-0.25, 0.15, 0.12],
    ])

    system = mm.System()

    for old in order:
        system.addParticle(masses[old])

    drude = mm.DrudeForce()
    bond = mm.HarmonicBondForce()

    for offset in (0, 3):
        drude.addParticle(
            inverse[offset+1],
            inverse[offset],
            -1, -1, -1,
            -0.5, 0.001, 1.0, 1.0
        )

        bond.addBond(
            inverse[offset],
            inverse[offset+2],
            0.15, 1000.0
        )

    system.addForce(drude)
    system.addForce(bond)

    integrator = DrudeTGNHIntegrator(
        300.0, 1.0,
        1.0, 1.0,
        0.001, 5, 3,
        True, True
    )

    integrator.addTempGroup()

    for i in range(n):
        integrator.addParticleTempGroup(0)

    integrator.setMaxDrudeDistance(0.025)

    context = mm.Context(
        system, integrator,
        mm.Platform.getPlatformByName("CUDA"),
        {
            "Precision": "double",
            "DeterministicForces": "true"
        }
    )

    context.setPositions(
        positions[order] * unit.nanometer
    )

    context.setVelocities(
        velocities[order] *
        unit.nanometer / unit.picosecond
    )

    restore = np.argsort(order)

    print("Input order:", order, flush=True)
    print("Molecules:", context.getMolecules(), flush=True)

    results = {}
    previous = 0

    for step in [0, 1, 2, 10, 100, 1000]:
        if step > previous:
            integrator.step(step - previous)

        state = context.getState(
            getPositions=True,
            getVelocities=True,
            getEnergy=True
        )

        pos = state.getPositions(
            asNumpy=True
        ).value_in_unit(unit.nanometer)[restore]

        vel = state.getVelocities(
            asNumpy=True
        ).value_in_unit(
            unit.nanometer / unit.picosecond
        )[restore]

        pe = state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )

        ke = state.getKineticEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )

        assert np.isfinite(pos).all()
        assert np.isfinite(vel).all()
        assert np.isfinite([pe, ke]).all()

        results[step] = (pos.copy(), vel.copy(), pe, ke)
        previous = step

    del context, integrator
    return results


contiguous = run([0, 1, 2, 3, 4, 5])
interleaved = run([0, 3, 1, 4, 2, 5])

print("\nParticle ordering comparison")
print("Step       Max dPos       Max dVel       dPE          dKE")

for step in contiguous:
    a = contiguous[step]
    b = interleaved[step]

    print(
        f"{step:4d}  "
        f"{np.max(np.abs(a[0]-b[0])):13.6e}  "
        f"{np.max(np.abs(a[1]-b[1])):13.6e}  "
        f"{abs(a[2]-b[2]):13.6e}  "
        f"{abs(a[3]-b[3]):13.6e}",
        flush=True
    )

    np.testing.assert_allclose(a[0], b[0], rtol=0, atol=1e-10,
                               err_msg=f"Position mismatch at step {step}")
    np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-10,
                               err_msg=f"Velocity mismatch at step {step}")
    np.testing.assert_allclose(a[2:], b[2:], rtol=0, atol=1e-10,
                               err_msg=f"Energy mismatch at step {step}")

print("PASS: particle ordering invariance")
