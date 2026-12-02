"""R33: same normal-training spread/covariance penalty as R31, weight amplified 1 -> 10."""
import torch
from distilled_model import DistilledModel

WEIGHT = 10.0


def spread_penalty(z, target_std=1.):
    # Bounded deterministic sample from the complete normal training graph.
    if len(z)>4096:
        z=z[torch.linspace(0,len(z)-1,4096,device=z.device).long()]
    centered=z-z.mean(0)
    cov=centered.T@centered/max(len(z)-1,1)
    std=torch.sqrt(torch.diagonal(cov)+1e-4)
    variance=torch.relu(target_std-std).mean()
    off=cov-torch.diag_embed(torch.diagonal(cov))
    decorrelation=off.square().sum()/z.shape[1]
    return variance,decorrelation


class SpreadModel(DistilledModel):
    def _encode(self,g,mask):
        encoded,rep=super()._encode(g,mask)
        self._spread=spread_penalty(encoded[:,-self.hidden:])
        return encoded,rep

    def compute_loss(self,g,mask):
        loss,parts=super().compute_loss(g,mask)
        variance,covariance=self._spread
        loss=loss+WEIGHT*(variance+covariance)
        self.last_loss_parts.update(variance=float(variance.detach()),covariance=float(covariance.detach()),weight=WEIGHT)
        del self._spread
        return loss,dict(self.last_loss_parts)
