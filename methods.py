import torch
class RationalQuadratic:
    def __init__(self, l, sigma, alpha=1.0):

        self.l = l
        self.sigma = sigma
        self.alpha=alpha

    def __call__(self, dx):
        return (self.sigma**2)*(1+dx ** 2 / (2 * self.alpha * self.l ** 2))**(-self.alpha)
    
def trial_wise_matmul(A, B):
    return torch.einsum('...ji,...j->...i', [A, B])