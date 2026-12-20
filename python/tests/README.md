# CUDA correctness regression tests

These standalone Python scripts require NumPy, OpenMM with CUDA and Drude
support, and the installed DrudeTGNH Python wrapper and CUDA plugin.
They use small, self-contained systems and require no external force field.

Run from the repository root in the environment containing the plugin:

```sh
python python/tests/test_kinetic_energy.py
python python/tests/test_single_precision.py
python python/tests/test_particle_ordering.py
python python/tests/test_force_groups.py
```

Run without Python's `-O` option. Each script prints PASS on success and
exits nonzero on an assertion failure or exception.

- `test_kinetic_energy.py`: reported versus direct full-step kinetic energy
  in double precision (absolute tolerance 1e-10 kJ/mol).
- `test_single_precision.py`: finite states and absence of the previously
  observed kinetic energy collapse (direct KE must remain above 1% of its
  initial value at each sampled step). This is a short regression test,
  not a thermal-equilibrium test.
- `test_particle_ordering.py`: equivalent contiguous and interleaved
  molecular indices, compared through 1000 steps in deterministic double
  precision (absolute tolerance 1e-10 in nm, nm/ps and kJ/mol).
- `test_force_groups.py`: invariance to force and energy queries, including
  force group 31 (absolute tolerance 1e-10 in nm and nm/ps).

These tests do not require pytest or CTest and do not test dynamic GPU
atom reordering directly.
