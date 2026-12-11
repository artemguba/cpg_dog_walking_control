"""Create the action implementation only after Isaac Sim has started.

Isaac Lab resolves environment configs before launch_simulation. Importing
JointPositionAction while resolving those configs can load pxr/USD too early.
ActionManager calls this factory after launch and checks the returned term.
"""


def clipped_joint_position_action(cfg, env):
    from .actions import ClippedJointPositionAction

    return ClippedJointPositionAction(cfg, env)
