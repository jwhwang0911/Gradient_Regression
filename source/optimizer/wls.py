from .Adam import *
from least_square.least_squares import LeastSquares

class WLS_Adam(Adam):
    def __init__(self, lr, beta_1=0.9, beta_2=0.999, epsilon=1e-8, mask_updates=False, uniform=False, params = None, order=1, win_size=31):
        super().__init__(lr, beta_1, beta_2, epsilon, mask_updates, uniform, params)
        self.order = order
        self.win_size = win_size
    
    def holeFill(self, g_p, **kwargs):
        return LeastSquares(g_p, self.order, self.win_size)
        