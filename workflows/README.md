# Workflows of the paper

| folder | what | data |
|---|---|---|
| `seaad/` | preprocessing, tests, training runs, disease-time validation, atlas, axis attribution, MERFISH tissue model | SEA-AD (public) |
| `rosmap/` | replication in two ROSMAP datasets, depth covariates, neuron subtypes, laminar onsets | ROSMAP (controlled) |
| `replication_benchmark/` | ProgVI disease time versus simple progression variables, replication in ROSMAP | both |

Each folder has `run_all.sh` (every step with the paper's settings) and `config.py` (paths from environment
variables). See `../docs/data.md` and `../docs/reproduce.md`.
