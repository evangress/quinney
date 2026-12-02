# Quinney

**An LLM supervisor for explicit finite element simulation of metal chip formation.**
2D orthogonal cutting of OFHC copper in [Kratos Multiphysics](https://github.com/KratosMultiphysics/Kratos),
thermo-mechanically coupled.

> **Status: early research.** Phase 0 (choosing the formulation) is done, and the
> material model and cutting cases run. The pause-and-restart loop, the diagnostics and
> the supervisor described below are designed but not built yet.

## The question

In a cutting simulation, a real shear band and a numerical mesh collapse look the same
at first: elements distort and get deleted. An expert tells them apart by weighing
several weak signals together:

- Is the high-strain region one coherent band, or scattered?
- Does the band lie along the theoretical shear plane?
- Does the temperature field show adiabatic heating along it?
- Does the cutting force oscillate at a rate that matches chip segmentation?
- Is deletion clustered along the band, or spread around?

No single threshold captures that judgment. Quinney tests how much of it a language
model can make when it has full access to the simulation's state and no time pressure.
It is an experiment to find what models can do, not a speed-up. The solver is stopped
on purpose so the supervisor has as long as it needs.

## How it will work

```
Kratos solver → trigger → checkpoint + telemetry dump → solver exits
                                                          ↓
                     supervisor (unbounded time, investigation tools)
                                                          ↓
            changed parameters → solver restarts from the checkpoint
```

- **The supervisor sees only files on disk.** Every decision can be replayed later,
  so stored episodes can be re-run against smaller models with no solver running.
- **The supervisor can be anything:** a hosted model, a local model, a rule-based
  baseline, or a person. They all use the same interface.
- **The rule baseline is permanent.** It is the control group. If rules beat the model
  on some diagnostics, that is a result.
- **Every action is checked.** Actions are validated against a schema and clamped to
  safe bounds. The time step never goes below the stability limit. Aborting with a
  diagnosis is always allowed.
- **Every action cites its evidence**, so a right call made for the wrong reason
  can be caught.
- **The model never computes the time step.** That is a closed-form formula evaluated
  every step. The model makes the judgment calls the formula cannot.

## What exists now

| Path | What it holds |
| --- | --- |
| `src/quinney/materials/` | Johnson-Cook plasticity and damage, and OFHC copper parameters |
| `src/quinney/kratos_adapter/` | Kratos processes for the cutting tool (driven at constant speed, which also measures the cutting force) and Johnson-Cook damage |
| `src/quinney/point_ledger.py` | Per-point damage and plastic strain carried between steps, keyed by point id |
| `bench/jc_compression/` | Smoke case: a copper block driven into a wall at 150 m/s |
| `bench/orthogonal_cutting/` | The orthogonal cutting case: build it, run it, and report the diagnostics its telemetry supports |
| `docs/formulation_spike.md` | Phase 0: why the material point method (MPM) was chosen |
| `docs/kratos_api_notes.md` | What the installed Kratos wheels actually expose |
| `fea-supervisor-spec-v2.md` | The full design: physics, diagnostics, action schema, phases |

The formulation is the material point method with Kratos'
`JohnsonCookThermalPlastic2DPlaneStrainLaw` and explicit central-difference time
stepping. Johnson-Cook exists only in Kratos' MPM application, and Johnson-Cook
damage does not exist in Kratos at all, so Quinney supplies the damage law itself.

## Phases

| Phase | What it delivers | State |
| --- | --- | --- |
| 0 | Formulation choice, documented | Done |
| 1 | Halt and restart with matching continuation; telemetry; replay skeleton | Next |
| 2 | Query interface, with a person acting as supervisor to seed episodes | Planned |
| 3 | Rule baseline and safety envelope; useful with no LLM connected | Planned |
| 4 | Agent supervisor with a strong model, compared with the baseline | Planned |
| 5 | Model ladder: the same episodes replayed on 32B, 14B and 7B models | Planned |

## Run it

Needs Python 3.14 and [uv](https://docs.astral.sh/uv/). Kratos 10.4.3 is installed
from PyPI, one application package at a time. It runs on the CPU; no GPU is needed.

```sh
uv sync
uv run pytest

uv run python bench/orthogonal_cutting/build_case.py
uv run python bench/orthogonal_cutting/run.py      # several minutes; writes telemetry.npz
uv run python bench/orthogonal_cutting/analyze.py
```

Kratos prints banners when it is imported, so search the output rather than reading
only the end.

## License

No license has been chosen yet.
