"""Robot description shared by the motion library, FK, MDP and simulator.

Each robot lives in its own package ``readable_mimic/<name>/`` whose ``<name>_constants.py`` defines
``SPEC``: the MJCF, joint/body names, actuators (an mjlab ``EntityCfg``) and the motion format.
"""

from __future__ import annotations
from .config import ObservationNoiseConfig
import importlib
import re
from dataclasses import dataclass, field
from typing import Callable, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg
from .sim import DomainRandomizationConfig

MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf_path: str
    "Robot MJCF; the simulated entity and the torch FK are both built from it."
    joint_names: tuple[str, ...]
    "Actuated joints in motion-file / action order (must equal the MJCF joint order)."
    tracked_bodies: tuple[str, ...]
    "Bodies in the tracking reward; the first one is the root (anchor) body."
    default_joint_pos: dict[str, float]
    "Regex -> nominal joint position; actions are offsets from it."
    action_scale: dict[str, float]
    "Joint name -> action scale (rad per unit action)."
    center_of_mass_body: str
    "Body whose center of mass is randomized (part of the sim context xi)."
    center_of_mass_offset_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]
    motion_dir: str
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]
    domain_randomization: DomainRandomizationConfig = field(default_factory=DomainRandomizationConfig)
    "Simulator randomization (default: the paper's G1 setup)."
    observation_noise: ObservationNoiseConfig = field(default_factory=ObservationNoiseConfig)
    "How the policy observation is sensed (default: true state plus Table A.1 noise)."
    njmax: int = 500
    nconmax: int = 128
    "MuJoCo-Warp constraint / contact capacity per world."
    joint_stiffness: dict[str, float] = field(default_factory=dict)
    joint_damping: dict[str, float] = field(default_factory=dict)
    joint_effort_limit: dict[str, float] = field(default_factory=dict)
    joint_armature: dict[str, float] = field(default_factory=dict)
    terrain_boxes: tuple[tuple[float, ...], ...] = ()
    action_delay_steps: int = 0
    "Optional fixed training delay in physical steps, superseded by a nonzero random delay range."
    terrain_scenes: tuple = ()
    terrain_motion_names: tuple[str, ...] = ()

    @property
    def has_terrain(self):
        return bool(self.terrain_boxes) or bool(self.terrain_scenes)

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def default_joint_pos_list(self) -> list[float]:
        joint_positions = []
        for name in self.joint_names:
            joint_position = 0.0
            for pattern, configured_joint_pos in self.default_joint_pos.items():
                if re.fullmatch(pattern, name):
                    joint_position = configured_joint_pos
            joint_positions.append(joint_position)
        return joint_positions

    def action_scale_list(self) -> list[float]:
        return [self.action_scale[n] for n in self.joint_names]

    @property
    def has_action_delay(self) -> bool:
        """Whether any actuator delays its command (then s_{t+1} also depends on a_{t-1})."""
        return self.action_delay_steps > 0 or self.domain_randomization.action_delay_max_ms > 0


def get_robot(name: str) -> RobotSpec:
    """Load ``readable_mimic.<name>.<name>_constants.SPEC``."""
    return importlib.import_module(f"readable_mimic.{name}.{name}_constants").SPEC
