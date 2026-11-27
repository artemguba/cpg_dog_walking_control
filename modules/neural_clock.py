"""Independent episode clocks; all public durations are seconds.

h is a maximum integration step. Absolute h/g grids persist between calls;
delivery and input boundaries may shorten a step. No elapsed time is dropped.
Networks in a vector batch have no connections to each other.
"""
from __future__ import annotations
import math
import torch


class NeuralClock:
    def __init__(self, h_s, g_s, num_envs=1, device='cpu', quantum_s=1e-9):
        self.quantum_s=float(quantum_s)
        if not math.isfinite(self.quantum_s) or self.quantum_s<=0:
            raise ValueError('quantum_s must be finite and positive')
        self.h_ticks=self._duration_ticks(h_s,'h_s')
        self.g_ticks=self._duration_ticks(g_s,'g_s')
        self.h_s=self.h_ticks*self.quantum_s
        self.g_s=self.g_ticks*self.quantum_s
        if isinstance(num_envs,bool) or int(num_envs)!=num_envs or num_envs<1:
            raise ValueError('num_envs must be a positive integer')
        self.ticks=torch.zeros(int(num_envs),dtype=torch.int64,device=device)
        self.delivery_count=torch.zeros_like(self.ticks)
        self.integration_count=torch.zeros_like(self.ticks)

    def _duration_ticks(self,value,name,allow_zero=False):
        value=float(value)
        if not math.isfinite(value) or value<0 or (value==0 and not allow_zero):
            raise ValueError(f'{name} must be finite and positive')
        ticks=round(value/self.quantum_s)
        if ticks<0 or (ticks==0 and value!=0):
            raise ValueError(f'{name} is below clock resolution')
        if not math.isclose(ticks*self.quantum_s,value,rel_tol=1e-10,abs_tol=self.quantum_s*1e-5):
            raise ValueError(f'{name} must be representable at quantum_s')
        if ticks>2**62:
            raise ValueError(f'{name} exceeds clock range')
        return ticks

    def reset(self,env_ids):
        self.ticks[env_ids]=0
        self.delivery_count[env_ids]=0
        self.integration_count[env_ids]=0

    def advance(self,duration_s,integrate,deliver):
        """integrate(dt_s[N]); then deliver(mask[N]) at due g boundaries.

        integrate must leave zero-duration rows unchanged. deliver must affect
        only selected rows. Events produced at a delivery timestamp are eligible
        on that timestamp, after integration; there is no future input access.
        """
        duration=self._duration_ticks(duration_s,'duration_s',allow_zero=True)
        if not duration:
            return
        end=self.ticks+duration
        # Each row crosses at most ceil(D/h)+ceil(D/g)+1 distinct boundaries.
        bound=math.ceil(duration/self.h_ticks)+math.ceil(duration/self.g_ticks)+2
        for _ in range(bound):
            next_h=(torch.div(self.ticks,self.h_ticks,rounding_mode='floor')+1)*self.h_ticks
            next_g=(torch.div(self.ticks,self.g_ticks,rounding_mode='floor')+1)*self.g_ticks
            next_t=torch.minimum(torch.minimum(next_h,next_g),end)
            delta=next_t-self.ticks
            active=delta>0
            integrate(delta.to(torch.float64)*self.quantum_s)
            self.integration_count+=active.to(torch.int64)
            self.ticks=next_t
            due=active & (next_t==next_g)
            deliver(due)
            self.delivery_count+=due.to(torch.int64)
        if not torch.equal(self.ticks,end):
            raise RuntimeError('clock failed to reach requested duration')
