"""Exploration rate over training (report Algorithm 3.1): epsilon falls linearly from 1 to 0.05 over `horizon`
training steps, counted from the end of the ACTIVE warm-up, and then stays at 0.05."""


class LinearEpsilon:

    def __init__(self, horizon, warmup_steps=0):
        self.horizon = int(horizon)
        self.warmup_steps = int(warmup_steps)

    def __call__(self, global_step):
        steps = min(max(0, global_step - self.warmup_steps), self.horizon)
        return max(.05, 1 - .95 * steps / self.horizon)
