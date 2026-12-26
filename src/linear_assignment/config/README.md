# config

## Overview

YAML presets of `AssignmentSolverConfig`, one per solver in [algorithms/solvers/](../algorithms/solvers/README.md). No solver has tunable parameters, so each preset names only the method. Copy a preset into an application config to use it.

## Components

| Component | Description |
| --------- | ----------- |
| [`hungarian.yaml`](./hungarian.yaml) | `Hungarian`, the default |
| [`greedy.yaml`](./greedy.yaml) | `Greedy` |
| [`mutual_optimal.yaml`](./mutual_optimal.yaml) | `MutualOptimal` |

## Examples

```yaml
solver:
  method: Greedy
```

```python
from dictconfig_handler import DictConfigHandler

config = DictConfigHandler(cfg).build_dataclass(AssignmentSolverConfig, "solver")
solver = config.build_solver()
```
