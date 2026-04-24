from .Interface import *

class ADAM(Adam):
    def __init__(self, lr, beta_1=0.9, beta_2=0.999, epsilon=1e-8, mask_updates=False, uniform=False, params = None):
        super().__init__(lr, beta_1, beta_2, epsilon, mask_updates, uniform, params)
    
    # | override
    def holeFill(self, g_p, **kwargs):
        return g_p