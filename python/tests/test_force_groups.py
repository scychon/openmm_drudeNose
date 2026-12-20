"""Test that force/energy queries do not change the next TgNH step.
Run in the isolated omm861_pr_test environment on a CUDA node.
"""
import numpy as np
import openmm as mm
from openmm import unit
from drudetgnhplugin import DrudeTGNHIntegrator


def run(query=None):
    system = mm.System()
    for mass in (11.6, 0.4, 12.0):
        system.addParticle(mass)
    drude = mm.DrudeForce()
    drude.addParticle(1, 0, -1, -1, -1, -0.5, 0.001, 1.0, 1.0)
    drude.setForceGroup(31)
    system.addForce(drude)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 2, 0.15, 1000.0)
    bond.setForceGroup(0)
    system.addForce(bond)
    integrator = DrudeTGNHIntegrator(300., 1., 1., 1., .001, 5, 3, True, True)
    integrator.addTempGroup()
    for i in range(3):
        integrator.addParticleTempGroup(0)
    integrator.setMaxDrudeDistance(.025)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName('CUDA'),
                         {'Precision': 'double', 'DeterministicForces': 'true'})
    context.setPositions(np.array([[0.,0.,0.],[.001,0.,0.],[.16,0.,0.]])*unit.nanometer)
    context.setVelocities(np.array([[.20,.10,.05],[.21,.09,.05],[.15,.12,.07]])*unit.nanometer/unit.picosecond)
    integrator.step(10)
    if query is not None:
        context.getState(**query)
    integrator.step(1)
    state = context.getState(getPositions=True, getVelocities=True)
    p = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).copy()
    v = state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer/unit.picosecond).copy()
    assert np.isfinite(p).all() and np.isfinite(v).all()
    del context, integrator
    return p, v


def main():
    reference = run()
    cases = [
        ('control_repeat', None),
        ('all_forces', {'getForces': True}),
        ('all_energy', {'getEnergy': True}),
        ('group_0_forces', {'getForces': True, 'groups': {0}}),
        ('group_31_forces', {'getForces': True, 'groups': {31}}),
        ('group_0_energy', {'getEnergy': True, 'groups': {0}}),
        ('group_31_energy', {'getEnergy': True, 'groups': {31}}),
    ]
    print('\nFORCE_REFRESH_RESULTS (absolute component differences)', flush=True)
    results = []
    for name, query in cases:
        p,v = run(query)
        dp = float(np.max(np.abs(p-reference[0])))
        dv = float(np.max(np.abs(v-reference[1])))
        results.append((name, dp, dv))
        print(f'FORCE_REFRESH {name:20s} dPos={dp:.16e} dVel={dv:.16e}', flush=True)
    print('\nLoaded OpenMM/TgNH libraries:', flush=True)
    with open('/proc/self/maps') as f:
        paths = {line.split()[-1] for line in f if 'libOpenMM' in line or 'DrudeTGNH' in line or '_drudetgnhplugin' in line}
    for p in sorted(paths):
        print(p)
    print('Diagnostic completed. Compare against control_repeat; this is not an automatic PASS.', flush=True)


if __name__ == '__main__':
    main()
