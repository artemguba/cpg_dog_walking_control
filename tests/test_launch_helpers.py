import ast,unittest
from dataclasses import dataclass
from modules.lab_compat import yaw_ray_kwargs
from scripts.launch_lab_rl import legacy_registration_tree
from scripts.run_multiclock_smoke import integer_ratio

class LaunchHelperTests(unittest.TestCase):
    def test_ray_api_versions(self):
        @dataclass
        class New:ray_alignment:str='base'
        @dataclass
        class Old:attach_yaw_only:bool=False
        self.assertEqual(yaw_ray_kwargs(New),{'ray_alignment':'yaw'})
        self.assertEqual(yaw_ray_kwargs(Old),{'attach_yaw_only':True})
        with self.assertRaises(RuntimeError):yaw_ray_kwargs(object)
    def test_registration_after_launcher(self):
        source='app = AppLauncher(args)\nimport isaaclab_tasks\nrun_training()'
        tree=legacy_registration_tree(source,'mock.py')
        self.assertIsInstance(tree.body[2],ast.ImportFrom)
        self.assertEqual(tree.body[2].module,'modules.multiclock_registration')
        self.assertIsInstance(tree.body[-1],ast.Expr)
        with self.assertRaises(RuntimeError):legacy_registration_tree('run_training()','bad.py')
    def test_physics_refinement_keeps_motor_period(self):
        self.assertEqual(integer_ratio(.001,.00025,'motor'),4)
        with self.assertRaises(ValueError):integer_ratio(.001,.0003,'motor')

if __name__=='__main__':unittest.main()
