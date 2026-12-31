"""CPU checks for the real CPG observation stack with a simulated PhysX view."""
import ast
from pathlib import Path
from types import SimpleNamespace

import torch


class _Plant:
    def _update_commands(self):
        pass

    def _reset_idx(self, ids):
        # The solver is at rest. The cached robot.data velocities remain stale.
        view = self._robot.root_view
        view.root[ids] = 0.
        view.dof[ids] = 0.
        self._actions[ids] = 0.


def _env_classes():
    # Keep production classes, inheritance, and repository helpers. Omit only
    # simulator imports and relative imports of the adapters loaded here.
    tasks = Path(__file__).resolve().parents[1] / "exts/cpg/cpg/tasks/cpg"
    ns = {"UnitreeA1Env": _Plant}
    for name in ("cpg_env.py", "cpg_multiclock_env.py", "cpg_tonic_env.py"):
        path = tasks / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body if
                     isinstance(node, (ast.ClassDef, ast.FunctionDef))
                     or (isinstance(node, ast.Import) and node.names[0].name in ("torch", "math"))
                     or (isinstance(node, ast.ImportFrom) and not node.level
                         and node.module.split(".")[0] in ("__future__", "modules"))]
        exec(compile(tree, str(path), "exec"), ns)
    return ns["TonicCPGUnitreeGo2Env"], ns["MultiClockCPGUnitreeA1Env"]


Tonic, Legacy = _env_classes()


class _View:
    def __init__(self):
        # Identity, then +90 degrees about world z. PhysX returns xyzw.
        self.pose = torch.zeros(2, 7)
        self.pose[0, 6] = 1.
        self.pose[1, 5:] = 2 ** -.5
        self.root = torch.tensor([[10., 11., 12., 1., 2., 3.], [6., 7., 8., 2., -3., 4.]])
        self.dof = torch.arange(24, dtype=torch.float32).reshape(2, 12) / 10

    def get_root_transforms(self):
        return self.pose

    def get_root_velocities(self):
        return self.root

    def get_dof_velocities(self):
        return self.dof


def _env(cls):
    env = cls.__new__(cls)
    env.num_envs, env.device = 2, "cpu"
    env.extras = {"log": {}}
    env._physics_apply_count = env._previous_policy_apply_count = 4
    env._command_valid = torch.ones(2, dtype=torch.bool)
    width = 20 if cls is Tonic else 24
    env.cfg = SimpleNamespace(enable_exteroception=False, enable_reflex_network=True,
                              eval_mode=False, observation_noises=SimpleNamespace(enable=False),
                              observe_cpg_design_parameters=True, action_space=width)
    data = SimpleNamespace(root_ang_vel_b=torch.full((2, 3), 91.), joint_vel=torch.full((2, 12), 92.),
                           joint_pos=torch.arange(24).reshape(2, 12).float(), default_joint_pos=torch.ones(2, 12),
                           default_joint_vel=torch.full((2, 12), .25),
                           GRAVITY_VEC_W=torch.tensor([[0., 0., -1.], [0., 0., -1.]]),
                           projected_gravity_b=torch.tensor([[0., 0., -1.], [0., 0., -1.]]))
    env._robot = SimpleNamespace(data=data, root_view=_View())
    env._commands = torch.tensor([[.4, 0., 0.], [.4, 0., 0.]])
    env._actions = torch.arange(2 * width).reshape(2, width).float() / 100
    env._feet_ids = [0, 1, 2, 3]
    forces = torch.zeros(2, 2, 4, 3)
    forces[:, 0, (0, 3), 2] = 5.
    env._contact_sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w_history=forces))
    env.reflex = SimpleNamespace(reset=lambda ids: None)
    env.cpg = SimpleNamespace(reset=lambda ids: None, valid=torch.ones(2, dtype=torch.bool),
                              get_cpg_states=lambda: torch.full((2, 28), .4),
                              get_cpg_design_params=lambda: torch.full((2, 3), .6))
    return env


def _check(env, angular, dof, gravity=None):
    data = env._robot.data
    gravity = data.projected_gravity_b if gravity is None else gravity
    expected = torch.cat((angular, gravity, data.joint_pos - data.default_joint_pos,
                          dof - data.default_joint_vel, torch.tensor([[1., 0., 0., 1.]]).repeat(2, 1),
                          env._commands, env._actions, env.cpg.get_cpg_states(),
                          env.cpg.get_cpg_design_params()), dim=1)
    obs = env._get_observations()
    for name in ("policy", "critic"):
        assert obs[name].shape == (2, 88 if isinstance(env, Tonic) else 92)
        torch.testing.assert_close(obs[name], expected)
    return obs


def test_tonic_partial_and_repeated_resets_preserve_live_rows_and_old_observations():
    env = _env(Tonic)
    view = env._robot.root_view
    angular = torch.tensor([[1., 2., 3.], [-3., -2., 4.]])
    before = _check(env, angular, view.dof.clone())
    frozen = {key: value.clone() for key, value in before.items()}
    first_log = env.extras["log"]
    # World linear x in row 0 and world linear y in the yawed row.
    torch.testing.assert_close(first_log["Go2/obs_vx_m_s"], torch.tensor(8.5))
    moving = view.dof[1].clone()
    for _ in range(2):
        env._reset_idx(torch.tensor([0]))
        angular[0] = 0.
        _check(env, angular, torch.stack((torch.zeros(12), moving)))
        # A new solver state must be observed even if the cached data never changes.
        view.pose[0, 5:] = 2 ** -.5
        view.root[0, 3:] = torch.tensor([.1, -.2, .3])
        angular[0] = torch.tensor([-.2, -.1, .3])
        view.dof[0] = -1.
        _check(env, angular, torch.stack((-torch.ones(12), moving)))
    env._reset_idx(torch.arange(2))
    _check(env, torch.zeros(2, 3), torch.zeros(2, 12))
    torch.testing.assert_close(env.extras["log"]["Go2/obs_vx_m_s"], torch.tensor(0.))
    torch.testing.assert_close(first_log["Go2/obs_vx_m_s"], torch.tensor(8.5))
    for key in frozen:
        torch.testing.assert_close(before[key], frozen[key])
    assert (env._robot.data.root_ang_vel_b == 91.).all()
    assert (env._robot.data.joint_vel == 92.).all()


def test_tonic_angular_velocity_and_gravity_share_the_current_orientation():
    env = _env(Tonic)
    view = env._robot.root_view
    # Roll +90 degrees in row 0. The stale cached gravity still points down.
    view.pose[0, (3, 6)] = 2 ** -.5
    angular = torch.tensor([[1., 3., -2.], [-3., -2., 4.]])
    gravity = torch.tensor([[0., -1., 0.], [0., 0., -1.]])
    _check(env, angular, view.dof.clone(), gravity)
    torch.testing.assert_close(env._robot.data.projected_gravity_b, env._robot.data.GRAVITY_VEC_W)


def test_legacy_observations_keep_cached_velocities_without_physx_view():
    env = _env(Legacy)
    _check(env, torch.full((2, 3), 91.), torch.full((2, 12), 92.))
    del env._robot.root_view
    _check(env, torch.full((2, 3), 91.), torch.full((2, 12), 92.))


def test_reordered_dofs_and_legacy_physx_view():
    env = _env(Tonic)
    view = env._robot.root_view
    env._robot.root_physx_view = view
    del env._robot.root_view
    order = torch.tensor([2, 4, 6, 8, 10, 0, 1, 3, 5, 7, 9, 11], dtype=torch.int32)
    env._robot.data.joint_ordering = SimpleNamespace(user_to_backend=order)
    _check(env, torch.tensor([[1., 2., 3.], [-3., -2., 4.]]), view.dof[:, order.long()])


def test_physx_input_validation_never_falls_back_to_cache():
    import pytest
    for change in ("unavailable", "wrong_shape", "nan", "empty_rotation", "missing_order"):
        env = _env(Tonic)
        view = env._robot.root_view
        if change == "unavailable":
            view.get_dof_velocities = None
        elif change == "wrong_shape":
            view.root = torch.ones(2, 3)
        elif change == "nan":
            view.dof[0, 10] = torch.nan
        elif change == "empty_rotation":
            view.pose[0] = 0.
        else:
            env._robot.data.has_joint_ordering = True
        with pytest.raises(RuntimeError):
            env._get_observations()


def test_large_mixed_batch_matches_independent_inverse_rotation():
    from modules.tonic_locomotion import tonic_observation_motion
    gen = torch.Generator().manual_seed(483)
    n = 4096
    q = torch.nn.functional.normalize(torch.randn(n, 4, generator=gen), dim=1)
    x, y, z, w = q.unbind(1)
    rotation = torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), 1).view(n, 3, 3)
    robot = _env(Tonic)._robot
    robot.data.GRAVITY_VEC_W = torch.tensor([0., 0., -1.]).expand(n, 3)
    view = robot.root_view
    view.pose = torch.cat((torch.randn(n, 3, generator=gen), q), 1)
    view.root = torch.randn(n, 6, generator=gen)
    view.dof = torch.randn(n, 12, generator=gen)
    view.root[::3] = 0.
    view.dof[::3] = 0.
    vx, omega, gravity, joints = tonic_observation_motion(robot)
    for actual, world in [(vx, view.root[:, :3]), (omega, view.root[:, 3:]),
                          (gravity, robot.data.GRAVITY_VEC_W)]:
        expected = torch.bmm(world[:, None, :], rotation).squeeze(1)
        torch.testing.assert_close(actual, expected, atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(joints, view.dof)


def test_physx_warp_views():
    import pytest
    wp = pytest.importorskip("warp")
    wp.init()
    env = _env(Tonic)
    view = env._robot.root_view
    raw = view.dof.clone()
    view.pose = wp.from_torch(view.pose, dtype=wp.transformf)
    view.root = wp.from_torch(view.root, dtype=wp.spatial_vectorf)
    view.dof = wp.from_torch(view.dof)
    env._robot.data.GRAVITY_VEC_W = wp.from_torch(env._robot.data.GRAVITY_VEC_W, dtype=wp.vec3f)
    _check(env, torch.tensor([[1., 2., 3.], [-3., -2., 4.]]), raw)
