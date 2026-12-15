"""Candidate headstand pose shared by the CPU probe and the RL task."""

HEADSTAND_PITCH_DEG = 187.5
# Measured from the enabled collision meshes for the headstand target below.
# This puts the top shell about 1 mm above the floor before settling under BAM.
HEADSTAND_SPAWN_Z = 0.131
HEAD_TOP_AXIS = (0.882, 0.0, 0.471)  # jaw_soft frame, as in Roulade

# Leg portion of TUCK_OVERRIDES from the forward-roll task.
ROULADE_TUCKED_LEGS = {
    "left_hip_pitch": -1.15,
    "left_knee": 1.25,
    "left_ankle": 1.05,
    "right_hip_pitch": 1.15,
    "right_knee": -1.25,
    "right_ankle": -1.05,
}
POSES = {
    "headstand": (HEADSTAND_PITCH_DEG, 0.9, 1.0, 0.2),
    "roulade": (110.0, -1.0, 1.0, 1.0),
}


def joint_targets(home: dict[str, float], pose: str) -> dict[str, float]:
    """Blend the legs from HOME toward the roll tuck and set neck/head pitch."""
    _, neck, head, tuck = POSES[pose]
    return home | {
        name: home[name] + tuck * (angle - home[name])
        for name, angle in ROULADE_TUCKED_LEGS.items()
    } | {"neck_pitch": neck, "head_pitch": head}
