import torch

class AdamW:
    def __init__(self, model, b1=0.9, b2=0.999, wei_de=0.01, lr=1e-3):
        self.b1 = b1
        self.b2 = b2
        self.wei = wei_de
        self.lr = lr
        self.model = model

        para = model.parameters()
        self.m = [torch.zeros_like(p) for p in para]
        self.v = [torch.zeros_like(p) for p in para]
        self.t = 1

    @torch.no_grad()
    def step(self):
        param = self.model.parameters()
        grads = self.model.gradients()

        for i, (w,g) in enumerate(zip(param, grads)):
            self.m[i] = self.b1*self.m[i] + (1-self.b1)*g
            self.v[i] = self.b2*self.v[i] + (1-self.b2)*(g)**2

            m_bia = self.m[i]/(1-self.b1**self.t)
            v_bia = self.v[i]/(1-self.b2**self.t)

            w  -= self.lr*(self.wei*w + m_bia/(v_bia**0.5 + 1e-8))

        self.t += 1

    @torch.no_grad()
    def zero(self):
        for g in self.model.gradients():
            g.zero_()
