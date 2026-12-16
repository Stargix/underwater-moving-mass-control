"""Device-resident position sensor and velocity estimator for cruise evaluations."""
import numpy as np
import torch


def position_noise(seeds, samples):
    """Reproduce the position draws from Measurements for its ideal attitude setup."""
    all_noise=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        rows=[]
        for tick in range(2*samples):
            if tick % 2 == 0:
                rng.random()  # position dropout draw
                rows.append(rng.normal(0, .005, 3))
            rng.normal(0, 0., 3)  # attitude noise
            rng.normal(0, 0., 3)  # gyro noise
            rng.normal(0, 0.)     # encoder noise
        all_noise.append(rows)
    return np.asarray(all_noise)


class CruisePositionSensor:
    """25 Hz, 80 ms delayed positions and 0.5 s filtered velocity at 50 Hz."""
    def __init__(self, seeds, ticks, device="cuda"):
        self.noise=torch.as_tensor(position_noise(seeds,(ticks+1)//2),dtype=torch.float64,device=device)
        self.queue=torch.zeros((4,len(seeds),3),dtype=torch.float64,device=device)
        self.last=torch.zeros((len(seeds),3),dtype=torch.float64,device=device)
        self.velocity=torch.zeros_like(self.last)
        self.tick=0

    def update(self, position):
        tick=self.tick
        if tick%2==0:
            self.queue[(tick//2)%4].copy_(position.to(torch.float64)+self.noise[:,tick//2])
        valid=tick>=6
        if tick>=4 and tick%2==0:
            sample=self.queue[((tick-4)//2)%4]
            if tick>=6:
                raw=(sample-self.last)/.04
                if tick==6:
                    self.velocity.copy_(raw)
                else:
                    self.velocity.add_((raw-self.velocity)*(.04/.54))
            self.last.copy_(sample)
        age=.08+(.02 if tick%2 else 0.)
        self.tick+=1
        return self.last, self.velocity, age, valid
