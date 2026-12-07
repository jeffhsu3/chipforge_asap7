"""ASAP7 blocked-ROM compiler with a compact periodic selector array."""

import os

# The BLAS reads these when NumPy first loads, which the imports below trigger.
# Compiles run side by side (one per word slice), and a thread pool in each made
# the placement solve hundreds of times slower. Set them to override.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from .compact import compact_periphery
from .compiler import (
    VALID_READ_MODES,
    BromSpec,
    cgen_circuit,
    decoder_circuit,
    macro_circuit,
    output_circuit,
    selector_map,
    spec_feature_tags,
)
from .controller import clocked_macro_circuit, controller_circuit
from .dense_macro import build_macro
from .distribution import DistributionSpec, size_control_distribution
from .output_register import output_register_circuit
from .package import read_contract, write_brom_package
from .periphery import build_periphery
from .pruned_macro import (
    build_pruned_macro,
    build_pruned_selector_array,
    pruned_macro_circuit,
    pruned_macro_layout,
)
from .replica import ReplicaSpec, default_replica_spec, self_timed_macro_circuit
from .selector import SelectorPlan, build_selector_array, default_selector_plan
from .sizing import BromSizing, auto_done_pairs, auto_guard_pairs, size_brom
from .views import (
    BromTimingEstimate,
    brom_macro_liberty,
    brom_macro_views,
    estimate_timing,
)
from .wire_rc import WireRCSpec, routed_control_rc, size_wire_rc_distribution

__all__ = [
    "VALID_READ_MODES",
    "BromSizing",
    "BromSpec",
    "BromTimingEstimate",
    "DistributionSpec",
    "ReplicaSpec",
    "SelectorPlan",
    "WireRCSpec",
    "auto_done_pairs",
    "auto_guard_pairs",
    "brom_macro_liberty",
    "brom_macro_views",
    "build_macro",
    "build_periphery",
    "build_pruned_macro",
    "build_pruned_selector_array",
    "build_selector_array",
    "cgen_circuit",
    "clocked_macro_circuit",
    "compact_periphery",
    "controller_circuit",
    "decoder_circuit",
    "default_replica_spec",
    "default_selector_plan",
    "estimate_timing",
    "macro_circuit",
    "output_circuit",
    "output_register_circuit",
    "pruned_macro_circuit",
    "pruned_macro_layout",
    "read_contract",
    "routed_control_rc",
    "selector_map",
    "self_timed_macro_circuit",
    "size_brom",
    "size_control_distribution",
    "size_wire_rc_distribution",
    "spec_feature_tags",
    "write_brom_package",
]
