"""Verify shared reset masks and data conversion using real Torch/DLPack."""
from types import ModuleType, SimpleNamespace
import ast
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

from modules.lab_compat import as_torch, repair_sensor_reset_views


class NonIndexableArray:
    """DLPack producer reproducing the raw Warp indexing restriction."""
    def __init__(self, tensor):
        self.storage = tensor

    @property
    def ptr(self):
        return self.storage.data_ptr()

    def __dlpack__(self, stream=None):
        return self.storage.__dlpack__()

    def __dlpack_device__(self):
        return self.storage.__dlpack_device__()

    def __getitem__(self, key):
        raise RuntimeError("Item indexing is not supported on wp.array objects")

    def __setitem__(self, key, value):
        raise RuntimeError("Item indexing is not supported on wp.array objects")

    def zero_(self):
        self.storage.zero_()


class SensorInteropTests(unittest.TestCase):
    def test_tensor_identity_and_proxy_shared_view(self):
        tensor = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
        self.assertIs(as_torch(tensor), tensor)
        proxy = SimpleNamespace(torch=tensor, warp=NonIndexableArray(tensor))
        view = as_torch(proxy)
        view[1, 0, 2] = 42
        self.assertEqual(tensor[1, 0, 2], 42)

    def test_raw_dlpack_data_shares_storage(self):
        tensor = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        view = as_torch(NonIndexableArray(tensor))
        self.assertEqual(view.data_ptr(), tensor.data_ptr())
        view[1, 2] = 51
        self.assertEqual(tensor[1, 2], 51)

    def test_faulty_conversion_shim_falls_back_to_shared_dlpack(self):
        raw = NonIndexableArray(torch.zeros(4, dtype=torch.bool))
        warp = ModuleType("warp")
        warp.array = NonIndexableArray
        warp.to_torch = lambda value: value
        with patch.dict(sys.modules, {"warp": warp}):
            view = as_torch(raw)
        self.assertIsInstance(view, torch.Tensor)
        self.assertEqual(view.data_ptr(), raw.ptr)

    def test_partial_reset_repairs_indexing_and_preserves_other_environments(self):
        raw = NonIndexableArray(torch.zeros(4, dtype=torch.bool))
        sensor = SimpleNamespace(_reset_mask=raw, _reset_mask_torch=raw)
        scene = SimpleNamespace(sensors={"contact_sensor": sensor})
        with self.assertRaisesRegex(RuntimeError, "Item indexing"):
            sensor._reset_mask_torch[torch.tensor([1, 3])] = True
        self.assertEqual(repair_sensor_reset_views(scene), ["contact_sensor"])

        # Exercise the reset sequence from Lab: clear Warp mask, write sparse
        # indices through its cached Torch view, then consume the Warp buffer.
        timestamps = torch.tensor([11., 22., 33., 44.])
        raw.zero_()
        sensor._reset_mask_torch[torch.tensor([1, 3])] = True
        timestamps[raw.storage] = 0
        torch.testing.assert_close(timestamps, torch.tensor([11., 0., 33., 0.]))
        self.assertEqual(raw.storage.tolist(), [False, True, False, True])
        self.assertEqual(repair_sensor_reset_views(scene), [])

        raw.zero_()
        sensor._reset_mask_torch[torch.tensor([0])] = True
        self.assertEqual(raw.storage.tolist(), [True, False, False, False])

    def test_copied_cached_mask_is_replaced_by_alias(self):
        raw = NonIndexableArray(torch.zeros(3, dtype=torch.bool))
        sensor = SimpleNamespace(_reset_mask=raw, _reset_mask_torch=raw.storage.clone())
        scene = SimpleNamespace(sensors={"contacts": sensor})
        self.assertEqual(repair_sensor_reset_views(scene), ["contacts"])
        self.assertEqual(sensor._reset_mask_torch.data_ptr(), raw.ptr)

    def test_uninitialized_and_legacy_sensors_are_untouched(self):
        scene = SimpleNamespace(sensors={"old": SimpleNamespace(), "new": SimpleNamespace(_reset_mask=None)})
        self.assertEqual(repair_sensor_reset_views(scene), [])

    def test_invalid_mask_type_is_rejected(self):
        sensor = SimpleNamespace(_reset_mask=NonIndexableArray(torch.zeros(3)), _reset_mask_torch=None)
        with self.assertRaisesRegex(TypeError, "boolean"):
            repair_sensor_reset_views(SimpleNamespace(sensors={"contacts": sensor}))

    def test_unsupported_object_is_not_silently_copied(self):
        with self.assertRaises(TypeError):
            as_torch([1, 2, 3])

    def test_actual_env_repairs_sensor_before_parent_scene_reset(self):
        class ResetReached(Exception):
            pass

        raw = NonIndexableArray(torch.zeros(4, dtype=torch.bool))
        sensor = SimpleNamespace(_reset_mask=raw, _reset_mask_torch=raw)

        class Parent:
            def _reset_idx(self, env_ids):
                raw.zero_()
                sensor._reset_mask_torch[env_ids] = True
                raise ResetReached()

        path = Path(__file__).resolve().parents[1] / "exts/cpg/cpg/tasks/cpg/unitree_a1_env.py"
        original = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                        if isinstance(n, ast.ClassDef) and n.name == "UnitreeA1Env")
        original.body = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name == "_reset_idx"]
        namespace = {"DirectRLEnv": Parent, "torch": torch, "as_torch": as_torch,
                     "repair_sensor_reset_views": repair_sensor_reset_views}
        exec(compile(ast.Module(body=[original], type_ignores=[]), str(path), "exec"), namespace)
        env = object.__new__(namespace["UnitreeA1Env"])
        env.num_envs = 4
        env.cfg = SimpleNamespace(enable_curriculum=False)
        env._robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.zeros(4, 3)), reset=lambda ids: None)
        env._terrain = SimpleNamespace(env_origins=torch.zeros(4, 3))
        env.scene = SimpleNamespace(sensors={"contact_sensor": sensor})
        with self.assertRaises(ResetReached):
            env._reset_idx(torch.tensor([1, 3]))
        self.assertEqual(raw.storage.tolist(), [False, True, False, True])


@unittest.skipUnless(importlib.util.find_spec("warp"), "Optional native Warp runtime is unavailable")
class NativeWarpInteropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp
        cls.wp = wp
        wp.init()

    def test_native_boolean_mask_alias_and_partial_reset(self):
        mask = self.wp.zeros(4, dtype=self.wp.bool, device="cpu")
        sensor = SimpleNamespace(_reset_mask=mask, _reset_mask_torch=mask)
        self.assertEqual(repair_sensor_reset_views(SimpleNamespace(sensors={"contacts": sensor})), ["contacts"])
        self.assertEqual(sensor._reset_mask_torch.data_ptr(), mask.ptr)
        sensor._reset_mask_torch[torch.tensor([1, 3])] = True
        self.assertEqual(mask.numpy().tolist(), [False, True, False, True])
        mask.zero_()
        self.assertFalse(bool(sensor._reset_mask_torch.any()))

    def test_native_vector_data_shape_and_shared_write(self):
        raw = self.wp.zeros(2, dtype=self.wp.vec3f, device="cpu")
        view = as_torch(raw)
        self.assertEqual(tuple(view.shape), (2, 3))
        view[1, 2] = 7.5
        self.assertEqual(float(raw.numpy()[1, 2]), 7.5)

    def test_native_dlpack_fallback_for_wrong_conversion_return_type(self):
        mask = self.wp.zeros(4, dtype=self.wp.bool, device="cpu")
        sensor = SimpleNamespace(_reset_mask=mask, _reset_mask_torch=mask)
        with patch.object(self.wp, "to_torch", side_effect=lambda value: value):
            repair_sensor_reset_views(SimpleNamespace(sensors={"contacts": sensor}))
        sensor._reset_mask_torch[2] = True
        self.assertEqual(mask.numpy().tolist(), [False, False, True, False])
