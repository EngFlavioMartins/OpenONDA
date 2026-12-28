"""State of the vortex lattice inside a VPM backup: write, validate and restore."""

import hashlib
import inspect
import marshal
from types import CodeType, FunctionType
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.digest import configuration_digest
from openonda.core.kinematics import RigidPose
from openonda.core.metadata import metadata_value

if TYPE_CHECKING:
    import h5py

    from .solver import VLMSolver

# Layout of the ``vlm`` group of a backup.
_FORMAT_VERSION = 10
_FIELDS = (
    "panel_corner_position",
    "vortex_point_position",
    "collocation_point",
    "bound_vortex_midpoint",
    "normal",
    "area",
    "circulation",
    "circulation_old",
    "cumulative_circulation",
    "cumulative_circulation_old",
    "velocity",
    "bound_vortex_velocity",
    "kinematic_velocity",
    "external_velocity",
    "bound_kinematic_velocity",
    "bound_external_velocity",
    "relative_velocity",
    "bound_relative_velocity",
    "panel_force",
    "unsteady_panel_force",
    "unsteady_pressure_jump_coefficient",
    "panel_moment_correction",
)
# Operators of the bound field; a change of the model has to reject an older backup.
_FIELD_MODEL = {
    "particle_core_rule": "max(particle_core_radius, filament_core_radius)",
    "bound_representation": "finite_segment_global_horseshoe",
    "bound_trace_operator": "finite_segment_rosenhead_point_trace",
    "jacobian_operator": "finite_segment_rosenhead_same_source_kernel",
    "transport_target_operator": "symmetric_pair_radius",
    "near_wake_treatment": "partial_newborn_row",
}
# Accumulated rigid pose of each surface, x = rotation @ x_placed + translation.
_POSE_SHAPES = {"rotation": (3, 3), "translation": (3,)}


def _portable_code(code: CodeType) -> CodeType:
    """Return ``code`` without its source location, so that a moved case keeps its hash."""
    constants = tuple(
        _portable_code(value) if isinstance(value, CodeType) else value for value in code.co_consts
    )
    return code.replace(co_filename="<motion>", co_firstlineno=0, co_consts=constants)


def _callback_record(function: FunctionType) -> dict[str, object]:
    """Return the code hash and the captured values of a motion callback, without calling it."""
    closure = inspect.getclosurevars(function)
    captured = {
        key: {"type": type(value).__name__} if inspect.ismodule(value) or callable(value) else value
        for key, value in {**closure.globals, **closure.nonlocals}.items()
    }
    code = marshal.dumps(_portable_code(function.__code__))
    return {"code_sha256": hashlib.sha256(code).hexdigest(), "captured": metadata_value(captured)}


def restart_configuration_hash(vlm: "VLMSolver") -> str:
    """Hash the configuration, the motion callbacks and the placed geometry of ``vlm``.

    The source file of a surface stays out: its geometry and reference values are hashed instead.
    """
    controls = metadata_value(vlm.config)
    controls["field_model"] = {
        "filament_core_radius": float(vlm.lattice.filament_core_radius),
        **_FIELD_MODEL,
    }
    for surface in controls["surfaces"]:
        surface.pop("surface")
    controls["geometry_references"] = metadata_value(vlm.aircraft.refs)
    callbacks = (
        getattr(surface.kinematics, name, None)
        for surface in vlm.config.surfaces
        for name in ("velocity_function", "angular_velocity_function")
    )
    controls["motion_callbacks"] = [
        _callback_record(function) for function in callbacks if inspect.isfunction(function)
    ]
    controls["lattice"] = {
        name: getattr(vlm.lattice, name).to_numpy() for name in ("panel_corner_position", "normal")
    }
    return configuration_digest(controls)


def write_vlm_restart(vlm: "VLMSolver", group: "h5py.Group") -> None:
    """Store the lattice fields and the surface poses in ``group`` at their full precision."""
    lattice = vlm.lattice
    group.attrs["version"] = _FORMAT_VERSION
    group.attrs["configuration_hash"] = vlm.restart_hash
    group.attrs["solved"] = vlm.solved
    group.attrs["coupled_mode"] = vlm.coupled
    group.attrs["time"] = vlm.current_time
    group.attrs["reference_speed"] = lattice.reference_speed
    group.attrs["reference_velocity"] = (
        np.zeros(3) if vlm.reference_velocity is None else vlm.reference_velocity
    )
    if lattice.force_density is not None:
        group.attrs["force_density"] = lattice.force_density
    for name in _FIELDS:
        group.create_dataset(name, data=getattr(lattice, name).to_numpy())
    motion = group.create_group("motion")
    for index, pose in enumerate(vlm.surface_poses.values()):
        surface = motion.create_group(str(index))
        for name in _POSE_SHAPES:
            surface.create_dataset(name, data=getattr(pose, name))


def _validate_attributes(attributes: "h5py.AttributeManager", expected_hash: str) -> None:
    """Raise a ValueError unless the group attributes are complete, valid and of this case."""
    if int(attributes.get("version", -1)) != _FORMAT_VERSION:
        raise ValueError("Incompatible VLM restart version; start a new run with this solver")
    expected = {
        "version",
        "configuration_hash",
        "solved",
        "coupled_mode",
        "time",
        "reference_speed",
        "reference_velocity",
    }
    if set(attributes) - {"force_density"} != expected:
        raise ValueError("VLM restart attributes are incomplete or unknown")
    if attributes["configuration_hash"] != expected_hash:
        raise ValueError("VLM restart geometry or configuration does not match this solver")
    for name in ("solved", "coupled_mode"):
        if attributes[name] not in (False, True):
            raise ValueError(f"Invalid VLM restart flag {name}")
    for name, shape in (("time", ()), ("reference_speed", ()), ("reference_velocity", (3,))):
        if np.shape(attributes[name]) != shape or not np.isfinite(attributes[name]).all():
            raise ValueError(f"Invalid VLM restart attribute {name}")
    density = attributes.get("force_density", 1.0)
    if not np.isfinite(density) or density <= 0.0:
        raise ValueError("Invalid VLM restart force density")


def validate_vlm_restart(vlm: "VLMSolver", group: "h5py.Group | None") -> None:
    """Raise a ValueError unless ``group`` holds a complete state of the case of ``vlm``."""
    if group is None:
        raise ValueError("VPM backup is missing VLM continuation state")
    _validate_attributes(group.attrs, vlm.restart_hash)
    if set(group) != {*_FIELDS, "motion"}:
        raise ValueError("VLM restart fields are incomplete or unknown")
    for name in _FIELDS:
        expected = getattr(vlm.lattice, name).to_numpy()
        value = group[name][()]
        if (
            value.shape != expected.shape
            or value.dtype != expected.dtype
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid VLM restart field {name}")
    if set(group["motion"]) != {str(index) for index in range(len(vlm.surfaces))}:
        raise ValueError("VLM restart motion surface count does not match")
    for surface in group["motion"].values():
        if set(surface) != set(_POSE_SHAPES):
            raise ValueError("VLM restart motion fields do not match")
        for name, shape in _POSE_SHAPES.items():
            value = surface[name][()]
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid VLM restart motion {name}")


def restore_vlm_restart(vlm: "VLMSolver", group: "h5py.Group") -> None:
    """Set the lattice, the surface poses and the solve state from a validated ``group``."""
    lattice, attributes = vlm.lattice, group.attrs
    for name in _FIELDS:
        getattr(lattice, name).from_numpy(group[name][()])
    lattice.reference_speed = float(attributes["reference_speed"])
    lattice.force_density = (
        float(attributes["force_density"]) if "force_density" in attributes else None
    )
    poses = {}
    for index, name in enumerate(vlm.surfaces):
        surface = group["motion"][str(index)]
        poses[name] = RigidPose(surface["rotation"][()], surface["translation"][()])
    vlm.restore_state(
        solved=bool(attributes["solved"]),
        coupled=bool(attributes["coupled_mode"]),
        time=float(attributes["time"]),
        reference_velocity=np.asarray(attributes["reference_velocity"]),
        poses=poses,
    )
