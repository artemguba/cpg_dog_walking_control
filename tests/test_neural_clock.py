import unittest
import torch
from modules.neural_clock import NeuralClock


class ClockTests(unittest.TestCase):
    def test_delivery_grid_and_no_duration_loss(self):
        c=NeuralClock(.0003,.0004,2)
        elapsed=torch.zeros(2,dtype=torch.float64);deliveries=[];steps=[]
        def integrate(dt):
            elapsed.add_(dt);steps.append(dt.clone())
        def deliver(mask):
            for i in range(2):
                if mask[i]:deliveries.append((i,int(c.ticks[i])))
        c.advance(.001,integrate,deliver)
        self.assertEqual(c.ticks.tolist(),[1000000,1000000])
        self.assertEqual(deliveries,[(0,400000),(1,400000),(0,800000),(1,800000)])
        torch.testing.assert_close(elapsed,torch.full_like(elapsed,.001),rtol=0,atol=1e-15)
        self.assertTrue(all(torch.all(x<=.0003+1e-15) for x in steps))

    def test_grid_continues_across_calls(self):
        c=NeuralClock(.0001,.0016);times=[]
        for _ in range(5):c.advance(.001,lambda dt:None,lambda m:times.extend(c.ticks[m].tolist()))
        self.assertEqual(times,[1600000,3200000,4800000])
        self.assertEqual(int(c.ticks[0]),5000000)

    def test_reset_is_local_and_does_not_change_other_trajectory(self):
        c=NeuralClock(.0003,.0004,2);v=torch.ones(2,dtype=torch.float64)
        def integ(dt):v.add_(-v*dt*100)
        c.advance(.001,integ,lambda m:None)
        expected=NeuralClock(.0003,.0004);ev=torch.ones(1,dtype=torch.float64)
        expected.advance(.001,lambda dt:ev.add_(-ev*dt*100),lambda m:None)
        c.reset(torch.tensor([0]));v[0]=1
        c.advance(.0003,integ,lambda m:None)
        expected.advance(.0003,lambda dt:ev.add_(-ev*dt*100),lambda m:None)
        self.assertEqual(c.ticks.tolist(),[300000,1300000])
        torch.testing.assert_close(v[1:2],ev,rtol=0,atol=0)

    def test_invalid_times(self):
        for h in [0,-1,float('nan'),1.1e-9]:
            with self.assertRaises(ValueError):NeuralClock(h,.001)

if __name__=='__main__':unittest.main()
