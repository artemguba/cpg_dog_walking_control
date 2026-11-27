"""Numerical and interface checks; no robot stability claim is made here."""
import math
import unittest

import torch

from modules.cpg import CPG, CPGCfg
from modules.multiclock_cpg import MultiClockCPG, topology_matrix


class FixedCfg(CPGCfg):
    use_fixed_initialization = True


class PhaseCoreTests(unittest.TestCase):
    def make(self, **kwargs):
        cpg = MultiClockCPG(num_envs=2, config=FixedCfg(), h_s=0.001, g_s=0.003, **kwargs)
        cpg.reset(torch.arange(2))
        return cpg

    def test_uncoupled_matches_published_integrator_and_geometry(self):
        old = CPG(num_envs=2, dt=0.001, decimation=10, config=FixedCfg())
        new = MultiClockCPG(num_envs=2, dt=0.001, decimation=10, h_s=0.001, g_s=0.003, config=FixedCfg())
        old.reset(torch.arange(2));new.reset(torch.arange(2))
        gen = torch.Generator().manual_seed(32)
        for _ in range(25):
            actions = torch.rand((2, 12), generator=gen) * 2 - 1
            old_feet = old.map_foot_positions(actions)
            new_feet = new.map_foot_positions(actions)
            torch.testing.assert_close(new_feet, old_feet, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(new.get_cpg_states(), old.get_cpg_states(), atol=3e-5, rtol=3e-5)
        self.assertEqual(new.get_cpg_states().shape, (2, 28))
        self.assertEqual(new.get_cpg_design_params().shape, (2, 3))

    def test_foot_readout_never_advances_and_ik_roundtrip(self):
        cpg = self.make()
        cpg.latch_actions(torch.zeros(2, 12));cpg.advance(0.03)
        before = cpg.clock.ticks.clone()
        feet = cpg.foot_positions()
        joints = cpg.compute_inverse_kinematics(feet)
        torch.testing.assert_close(cpg.compute_forward_kinematics(joints), feet, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(cpg.clock.ticks, before)
        self.assertTrue(torch.isfinite(joints).all())

    def test_persistent_delivery_clock_is_partition_independent(self):
        a = self.make(coupling_strength=8.0)
        b = self.make(coupling_strength=8.0)
        actions = torch.zeros(2, 12);actions[:, 8:] = torch.tensor([-.6, -.2, .2, .6])
        a.latch_actions(actions);b.latch_actions(actions)
        a.advance(0.020);b.advance(0.007);b.advance(0.013)
        torch.testing.assert_close(a.get_cpg_states(), b.get_cpg_states(), atol=2e-6, rtol=2e-5)

    def test_sampled_coupling_grid_changes_coupled_rhythm(self):
        a = MultiClockCPG(num_envs=1,config=FixedCfg(),h_s=0.001,g_s=0.001,coupling_strength=15.0)
        b = MultiClockCPG(num_envs=1,config=FixedCfg(),h_s=0.001,g_s=0.020,coupling_strength=15.0)
        a.reset([0]);b.reset([0])
        actions = torch.zeros(1,12);actions[:,8:] = torch.tensor([-.6,-.2,.2,.6])
        a.latch_actions(actions);b.latch_actions(actions)
        a.advance(.2);b.advance(.2)
        self.assertGreater(float((torch.sin(a._theta)-torch.sin(b._theta)).abs().max()),.001)

    def test_partial_reset_does_not_change_other_environment(self):
        cpg=self.make(coupling_strength=7)
        cpg.latch_actions(torch.zeros(2,12));cpg.advance(.019)
        before=cpg.get_cpg_states()[1].clone();tick=cpg.clock.ticks[1].clone()
        cpg.reset([0])
        torch.testing.assert_close(cpg.get_cpg_states()[1],before)
        torch.testing.assert_close(cpg.clock.ticks[1],tick)
        self.assertEqual(int(cpg.clock.ticks[0]),0)
        cpg.latch_actions(torch.zeros(2,12));cpg.advance(.011)
        self.assertTrue(torch.isfinite(cpg.get_cpg_states()).all())

    def test_zero_dt_callback_preserves_inactive_environment(self):
        cpg=self.make(coupling_strength=7)
        cpg.latch_actions(torch.zeros(2,12));cpg.advance(.019)
        before=cpg.get_cpg_states()[0].clone()
        cpg._integrate(torch.tensor([0.,.001]))
        torch.testing.assert_close(cpg.get_cpg_states()[0],before,atol=0,rtol=0)

    def test_topology_gain_and_no_false_ladder_label(self):
        degrees={"chain":[1,1,2,2],"ring":[2,2,2,2],"star":[1,1,1,3],"full":[3,3,3,3]}
        for name,expected in degrees.items():
            w=topology_matrix(name)
            torch.testing.assert_close(w.sum(1),torch.ones(4))
            self.assertEqual(sorted((w>0).sum(1).tolist()),expected)
            self.assertTrue(torch.all(w.diag()==0))
        with self.assertRaises(ValueError):topology_matrix("ladder")

    def test_izh_backend_uses_measured_bursts_and_partial_reset(self):
        cpg=MultiClockCPG(num_envs=2,config=FixedCfg(),backend="izh",h_s=.0002,g_s=.0002)
        cpg.reset([0,1]);cpg.latch_actions(torch.zeros(2,12))
        self.assertFalse(cpg.valid.any())
        cpg.advance(.8)
        self.assertTrue(cpg._izh.spike_count.gt(0).all())
        self.assertTrue(cpg.valid.all())
        self.assertTrue(torch.isfinite(cpg.get_cpg_states()).all())
        before=cpg.get_cpg_states()[1].clone()
        count=cpg._izh.spike_count[1].clone();time=cpg._izh.time_ms[1].clone()
        cpg.reset([0])
        torch.testing.assert_close(cpg.get_cpg_states()[1],before)
        torch.testing.assert_close(cpg._izh.spike_count[1],count)
        torch.testing.assert_close(cpg._izh.time_ms[1],time)
        self.assertFalse(cpg.valid[0])
        inactive=cpg.get_cpg_states()[0].clone()
        cpg._integrate(torch.tensor([0.,.0002]))
        torch.testing.assert_close(cpg.get_cpg_states()[0],inactive,atol=0,rtol=0)

    def test_izh_exchange_preserves_counts_and_other_environments(self):
        cpg=MultiClockCPG(num_envs=2,config=FixedCfg(),backend="izh",h_s=.0002,g_s=.001)
        cpg.reset([0,1])
        cpg._pending_spikes[0,0]=3;cpg._pending_spikes[1,0]=2
        cpg._exchange(torch.tensor([True,False]))
        torch.testing.assert_close(cpg._izh.syn[0],3*cpg._izh.weights[:,0])
        self.assertTrue(cpg._izh.syn[1].eq(0).all())
        self.assertEqual(int(cpg._pending_spikes[0].sum()),0)
        self.assertEqual(int(cpg._pending_spikes[1,0]),2)

    def test_izh_elapsed_time_uses_integer_clock_precision_after_partial_reset(self):
        cpg=MultiClockCPG(num_envs=2,config=FixedCfg(),backend="izh",h_s=.00013,g_s=.00037)
        cpg.reset([0,1]);cpg.latch_actions(torch.zeros(2,12))
        for duration in [.00113,.00073,.00527]:
            cpg.advance(duration)
        expected=cpg.clock.ticks.to(torch.float64)*cpg.clock.quantum_s*1000.0
        torch.testing.assert_close(cpg._izh.time_ms,expected,atol=1e-9,rtol=0)
        cpg.reset([0])
        for duration in [.00042,.00119]:
            cpg.advance(duration)
        expected=cpg.clock.ticks.to(torch.float64)*cpg.clock.quantum_s*1000.0
        torch.testing.assert_close(cpg._izh.time_ms,expected,atol=1e-9,rtol=0)
        self.assertGreater(float(expected[1]),float(expected[0]))

    def test_invalid_clocks_and_action_layout_fail(self):
        for h in [0,-1,float('nan')]:
            with self.assertRaises(ValueError):MultiClockCPG(h_s=h)
        with self.assertRaises(ValueError):MultiClockCPG(g_s=0)
        with self.assertRaises(ValueError):MultiClockCPG(backend="analytical_fake_izh")
        with self.assertRaises(ValueError):self.make().latch_actions(torch.zeros(2,13))
        bad = torch.zeros(2,12);bad[0,0] = float('nan')
        with self.assertRaises(ValueError):self.make().latch_actions(bad)


if __name__ == "__main__":
    unittest.main()
