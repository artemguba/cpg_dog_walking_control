"""Meaningful numerical contracts, independent of Isaac Sim installation."""
import math
import unittest
import torch
from modules.izh_neurons import IzhConfig, IzhNeuralCore, module_adjacency


class TestIzhNeuralCore(unittest.TestCase):
    def test_graphs_and_trot_wiring(self):
        for name, degrees in [("chain",[1,1,2,2]),("ring",[2,2,2,2]),("star",[1,1,1,3]),("full",[3,3,3,3])]:
            cfg=IzhConfig(topology=name,coupling_strength=.17)
            c=IzhNeuralCore(cfg)
            self.assertEqual(sorted(c.adjacency.sum(1).tolist()), degrees)
            w=c.weights.clone()
            for i in range(4):w[2*i,2*i+1]=w[2*i+1,2*i]=0
            torch.testing.assert_close(w.sum(1),torch.full((8,),.17))
            self.assertEqual(c.weights[0,2],.17/c.adjacency[0].sum() if c.adjacency[0,1] else 0.)
            if c.adjacency[0,3]:self.assertGreater(c.weights[0,7],0.)

    def test_delivery_is_independent_of_integration_h(self):
        c=IzhNeuralCore(IzhConfig(topology="none"),num_envs=2)
        pulse=torch.zeros(2,8);pulse[:,0]=3
        c.deliver(pulse)
        torch.testing.assert_close(c.syn[:,1],torch.full((2,),3.))
        torch.testing.assert_close(c.syn[:,0],torch.zeros(2))
        # Exact conductance decay has the semigroup property.
        c.integrate(torch.tensor([1.,0.]))
        self.assertAlmostEqual(c.syn[0,1].item(),3*math.exp(-1/20),places=6)
        self.assertEqual(c.syn[1,1],3.)

    def test_zero_dt_and_partial_reset_preserve_other_environment(self):
        c=IzhNeuralCore(num_envs=2)
        c.set_omega(torch.full((2,4),math.tau*3))
        initial=c.v[1].clone()
        for _ in range(10):c.integrate(torch.tensor([.1,0.]))
        torch.testing.assert_close(c.v[1],initial,rtol=0,atol=0)
        self.assertEqual(c.time_ms[1],0.)
        before=c.v[0].clone();time=c.time_ms[0].clone()
        c.reset([1])
        torch.testing.assert_close(c.v[0],before,rtol=0,atol=0)
        self.assertEqual(c.time_ms[0],time)

    def test_spike_reset_and_recovery(self):
        c=IzhNeuralCore(IzhConfig(topology="none"),dtype=torch.float64)
        c.v.fill_(29.);c.u.fill_(0.)
        ev=c.integrate(.01)
        self.assertTrue(ev.all())
        torch.testing.assert_close(c.v,torch.full_like(c.v,c.cfg.c))
        self.assertTrue((c.u>1.9).all())
        # Emission itself does not prematurely deliver local synapses.
        self.assertEqual(c.syn.sum(),0.)

    def test_readout_cannot_run_forever_after_missing_burst(self):
        c=IzhNeuralCore()
        c.set_omega(torch.full((1,4),math.tau*3))
        c.last_onset_ms.fill_(100.);c.period_ms.fill_(300.)
        c.time_ms.fill_(250.)
        theta,rate,valid=c.phase_readout()
        torch.testing.assert_close(theta,torch.full_like(theta,math.pi))
        self.assertTrue(valid.all());self.assertTrue((rate>0).all())
        c.time_ms.fill_(700.)
        theta,rate,valid=c.phase_readout()
        self.assertFalse(valid.any());self.assertEqual(rate.sum(),0.)
        self.assertTrue((theta<math.tau).all())

    def test_no_phase_validity_without_neural_bursts(self):
        c=IzhNeuralCore()
        c.set_omega(torch.full((1,4),math.tau*3))
        self.assertFalse(c.phase_readout()[2].any())
        c.integrate(0.)
        self.assertEqual(c.spike_count.sum(),0)

    def test_nonfinite_state_invalidates_previously_measured_rhythm(self):
        c=IzhNeuralCore(num_envs=2)
        c.set_omega(torch.full((2,4),math.tau*3))
        c.period_ms.fill_(300.);c.last_onset_ms.fill_(0.);c.time_ms.fill_(100.)
        c.v[0,0]=torch.nan
        self.assertFalse(c.phase_readout()[2][0].any())
        self.assertTrue(c.phase_readout()[2][1].all())
        c.integrate(.1)
        self.assertTrue(c.numerical_failure[0])
        c.v[0,0]=-65.
        self.assertFalse(c.phase_readout()[2][0].any())
        c.reset([0]);self.assertFalse(c.numerical_failure[0])


if __name__ == '__main__':unittest.main()
