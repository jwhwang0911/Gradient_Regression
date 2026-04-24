#  Copyright (c) 2024 CGLab, GIST. All rights reserved.
#  
#  Redistribution and use in source and binary forms, with or without modification, 
#  are permitted provided that the following conditions are met:
#  
#  - Redistributions of source code must retain the above copyright notice, 
#    this list of conditions and the following disclaimer.
#  - Redistributions in binary form must reproduce the above copyright notice, 
#    this list of conditions and the following disclaimer in the documentation 
#    and/or other materials provided with the distribution.
#  - Neither the name of the copyright holder nor the names of its contributors 
#    may be used to endorse or promote products derived from this software 
#    without specific prior written permission.
#  
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" 
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE 
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
#  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE 
#  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL 
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR 
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER 
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, 
#  OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE 
#  OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import torch
import drjit as dr
import least_squares_cpp

@dr.wrap(source="drjit", target="torch")
def LeastSquares(grad, order, win_size):
    return least_squares_cpp.least_squares_forward(grad, order, win_size)

@dr.wrap(source="drjit", target="torch")
def SpatioTempFilter(grad, curr_param, order, win_size, iteration):
    return least_squares_cpp.spatiotemp(grad,curr_param, order, win_size, iteration)


@dr.wrap(source="drjit", target="torch")
def WLSquares(grad, variance, order, win_size):
    return least_squares_cpp.inv_var_weighted_ls(grad, variance, order, win_size)

@dr.wrap(source="drjit", target="torch")
def RLSquares(grad, beta, P, win_size, order):
    output, out_beta, out_p = least_squares_cpp.rls_forward(grad, beta, P, win_size, order)
    return output, out_beta, out_p

class RLS(torch.nn.Module):
    def __init__(self, win_size, feat_dim=3, order=1):
        super(RLS, self).__init__()
        self.win_size = win_size
        self.feat_dim = feat_dim
        self.max_order = 12
        self.order = order
        self.beta = None
        self.P = None
        
    def reset(self, shape):
        height, width, channel = shape
        identity_flat = torch.eye(self.max_order).flatten()
        self.beta = torch.zeros((height, width, self.max_order * channel)).to("cuda")
        print(self.beta.shape)
    
        self.P = identity_flat.repeat(height, width, 1).to("cuda")
        print(self.P.shape)
        
    
    def forward(self, grad):
        print(grad.shape)
        output, out_beta, out_p = RLSquares(grad, self.beta, self.P, self.win_size, self.order)
        self.beta = out_beta
        self.P = out_p
        return output
        