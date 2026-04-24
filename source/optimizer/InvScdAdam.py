from .Adam import *
from least_square.least_squares import WLSquares

class InvSecondAdam(Adam):
    def __init__(self, lr, beta_1=0.9, beta_2=0.999, epsilon=1e-8, mask_updates=False, uniform=False, params = None, order=1, win_size=31):
        super().__init__(lr, beta_1, beta_2, epsilon, mask_updates, uniform, params)
        self.order = order
        self.win_size = win_size
        self.pGrad = {}
    
    def holeFill(self, g_p, **kwargs):
        # variance = 0.5 * dr.sqr(g_p - kwargs["pGrad"])
        return WLSquares(g_p, kwargs["pGrad"], self.order, self.win_size)
    
    def step(self, **kwargs):
        """Take a gradient step"""
        bf_grad = []
        hf_grad = []
        for k, p in self.variables.items():
            self.t[k] += 1
            lr_scale = dr.sqrt(1 - self.beta_2 ** self.t[k]) / (1 - self.beta_1 ** self.t[k])
            lr_scale = dr.opaque(dr.detached_t(mi.Float), lr_scale, shape=1)

            lr_t = self.lr_v[k] * lr_scale
            g_prev = dr.grad(p)
            bf_grad.append(g_prev)

            shape = dr.shape(g_prev)

            if shape == 0:
                continue
            elif shape != dr.shape(self.state[k][0]):
                # Reset state if data size has changed
                self.reset(k)

            unbiased_v_tp = self.pGrad[k]
            unbiased_v_t = self.beta_2 * unbiased_v_tp + (1 - self.beta_2) * dr.square(g_prev)
            nonzero = g_prev != 0
            if self.mask_updates:
                unbiased_v_t = dr.select(nonzero, unbiased_v_t, unbiased_v_tp)
            
            self.pGrad[k] = unbiased_v_t
            
            g_p = self.holeFill(g_prev, pGrad = self.pGrad[k] * dr.sqrt(1 - self.beta_2 ** self.t[k]))

            hf_grad.append(g_p)

            m_tp, v_tp = self.state[k]

            # Ensure that operations to compute moments and step size are 
            # element-wise.
            # e.g. dr.square(complex2f) != dr.square(array2f)
            m_type = type(m_tp)
            v_type = type(v_tp)
            grad_type = type(g_p)
            if dr.is_special_v(grad_type):
                g_p = dr.array_t(g_p)(g_p)
                m_tp = dr.array_t(m_tp)(m_tp)
                v_tp = dr.array_t(v_tp)(v_tp)

            m_t = self.beta_1 * m_tp + (1 - self.beta_1) * g_p
            v_t = self.beta_2 * v_tp + (1 - self.beta_2) * dr.square(g_p)

            if self.mask_updates:
                nonzero = g_p != 0.
                m_t = dr.select(nonzero, m_t, m_tp)
                v_t = dr.select(nonzero, v_t, v_tp)
            self.state[k] = (m_type(m_t), v_type(v_t))
            dr.schedule(self.state[k])

            if self.uniform:
                step = lr_t * m_t / (dr.sqrt(dr.max(v_t)) + self.epsilon)
            else:
                step = lr_t * m_t / (dr.sqrt(v_t) + self.epsilon)
            if self.mask_updates:
                step = dr.select(nonzero, step, 0.)

            u = dr.detach(p) - m_type(step)
            u = type(p)(u)
            dr.enable_grad(u)
            self.variables[k] = u
            dr.schedule(self.variables[k])

        dr.eval()
        
        return bf_grad, hf_grad
    
    def reset(self, key):
        """Zero-initializes the internal state associated with a parameter"""
        p = self.variables[key]
        shape = dr.shape(p) if dr.is_tensor_v(p) else dr.width(p)
        self.state[key] = (dr.zeros(dr.detached_t(p), shape),
                           dr.zeros(dr.detached_t(p), shape))
        self.pGrad[key] = dr.zeros(dr.detached_t(p), shape)
        self.t[key] = 0