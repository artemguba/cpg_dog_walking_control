"""WTW raw-action clipping with the installed Go2 joint-position action."""
from isaaclab.envs.mdp.actions import JointPositionAction


class ClippedJointPositionAction(JointPositionAction):
    def process_actions(self, actions):
        # Keep the Go2 action scale, default angles, joint ordering and motor.
        super().process_actions(actions.clamp(-10.0, 10.0))
