# Copyright 2024 ByteDance and/or its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Featurize user-specified atom distance restraints for TFG inference."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from biotite.structure import AtomArray

from protenix.data.utils import get_atom_mask_by_name


def _resolve_atom_name(
    sequences: Sequence[Mapping[str, Any]], entity_id: int, atom: str | int
) -> str:
    """Resolve a CCD atom name or a SMILES/file atom-map identifier."""
    if isinstance(atom, bool) or not isinstance(atom, (str, int)):
        raise TypeError(f"atom must be a string name or integer atom map, got {atom!r}")
    if isinstance(atom, str):
        return atom

    if entity_id < 1 or entity_id > len(sequences):
        raise ValueError(f"entity {entity_id} is outside the sequences list")
    entity_dict = next(iter(sequences[entity_id - 1].values()))
    atom_map = entity_dict.get("atom_map_to_atom_name")
    if atom_map is None or atom not in atom_map:
        raise ValueError(f"atom map {atom} is not defined for entity {entity_id}")
    return str(atom_map[atom])


def _required_int(restraint: Mapping[str, Any], key: str, restraint_i: int) -> int:
    if key not in restraint:
        raise ValueError(f"tfg_distance[{restraint_i}] is missing '{key}'")
    value = restraint[key]
    if isinstance(value, bool):
        raise TypeError(f"tfg_distance[{restraint_i}].{key} must be an integer")
    try:
        value = int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"tfg_distance[{restraint_i}].{key} must be an integer"
        ) from exc
    if value < 1:
        raise ValueError(f"tfg_distance[{restraint_i}].{key} must be positive")
    return value


def _resolve_atom_index(
    atom_array: AtomArray,
    sequences: Sequence[Mapping[str, Any]],
    restraint: Mapping[str, Any],
    endpoint: int,
    restraint_i: int,
) -> int:
    entity_id = _required_int(restraint, f"entity{endpoint}", restraint_i)
    copy_id = _required_int(restraint, f"copy{endpoint}", restraint_i)
    position = _required_int(restraint, f"position{endpoint}", restraint_i)
    atom_key = f"atom{endpoint}"
    if atom_key not in restraint:
        raise ValueError(f"tfg_distance[{restraint_i}] is missing '{atom_key}'")
    atom_name = _resolve_atom_name(sequences, entity_id, restraint[atom_key])
    matches = np.flatnonzero(
        get_atom_mask_by_name(
            atom_array=atom_array,
            entity_id=entity_id,
            copy_id=copy_id,
            position=position,
            atom_name=atom_name,
        )
    )
    if matches.size != 1:
        raise ValueError(
            f"tfg_distance[{restraint_i}] endpoint {endpoint} resolved to "
            f"{matches.size} atoms (entity={entity_id}, copy={copy_id}, "
            f"position={position}, atom={atom_name!r}); expected exactly one"
        )
    return int(matches.item())


def featurize_tfg_distances(
    atom_array: AtomArray,
    sequences: Sequence[Mapping[str, Any]],
    constraint_param: Mapping[str, Any] | None,
) -> dict[str, torch.Tensor]:
    """Convert ``constraint.tfg_distance`` entries to global atom-index tensors."""
    raw_restraints = (
        [] if constraint_param is None else constraint_param.get("tfg_distance", [])
    )
    if not isinstance(raw_restraints, list):
        raise TypeError("constraint.tfg_distance must be a list")

    pairs: list[tuple[int, int]] = []
    lower_bounds: list[float] = []
    upper_bounds: list[float] = []
    for restraint_i, restraint in enumerate(raw_restraints):
        if not isinstance(restraint, Mapping):
            raise TypeError(f"tfg_distance[{restraint_i}] must be an object")

        if "max_distance" not in restraint:
            raise ValueError(
                f"tfg_distance[{restraint_i}] is missing 'max_distance'"
            )
        try:
            lower = float(restraint.get("min_distance", 0.0))
            upper = float(restraint["max_distance"])
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"tfg_distance[{restraint_i}] distance bounds must be numeric"
            ) from exc
        if not math.isfinite(lower) or not math.isfinite(upper):
            raise ValueError(
                f"tfg_distance[{restraint_i}] distance bounds must be finite"
            )
        if lower < 0.0 or upper < lower:
            raise ValueError(
                f"tfg_distance[{restraint_i}] must satisfy "
                "0 <= min_distance <= max_distance"
            )

        atom_i = _resolve_atom_index(
            atom_array, sequences, restraint, 1, restraint_i
        )
        atom_j = _resolve_atom_index(
            atom_array, sequences, restraint, 2, restraint_i
        )
        if atom_i == atom_j:
            raise ValueError(
                f"tfg_distance[{restraint_i}] endpoints resolve to the same atom"
            )
        pairs.append((atom_i, atom_j))
        lower_bounds.append(lower)
        upper_bounds.append(upper)

    if pairs:
        index = torch.tensor(pairs, dtype=torch.long).T.contiguous()
    else:
        index = torch.empty((2, 0), dtype=torch.long)
    return {
        "user_distance_index": index,
        "user_distance_lower_bound": torch.tensor(
            lower_bounds, dtype=torch.float32
        ),
        "user_distance_upper_bound": torch.tensor(
            upper_bounds, dtype=torch.float32
        ),
    }
