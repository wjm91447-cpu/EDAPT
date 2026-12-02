"""Controlled multiview/EMA mechanisms inspired by MGDA and GraphMAE2.

References: MGDA, Computer Networks274(2026)111806, sections4.2.2-4.2.3;
THUDM/GraphMAE2 (MIT, Copyright2023 THUDM). This is a new implementation
on the already licensed MAGIC/RECAL port, not the unavailable MGDA code.
"""
import copy
import torch
from torch import nn
from typed_link_model import TypedLinkModel
from legacy_core.src.model.loss_func import sce_loss


def aggregate(loss,types,balanced):
    if not len(loss):raise ValueError('Empty reconstruction set')
    if not balanced:return loss.mean()
    return torch.stack([loss[types==kind].mean() for kind in torch.unique(types)]).mean()


class DistilledModel(TypedLinkModel):
    def __init__(self,n_feat,n_rel,cfg):
        super().__init__(n_feat,n_rel,cfg)
        setting=cfg['distillation'];self.setting=setting;self.balanced=setting['aggregation']=='type_balanced'
        self.dec_mask_token=nn.Parameter(torch.zeros(1,self.hidden))
        self.projector=nn.Sequential(nn.Linear(self.hidden,256),nn.PReLU(),nn.Linear(256,self.hidden))
        self.predictor=nn.Sequential(nn.PReLU(),nn.Linear(self.hidden,self.hidden))
        self.encoder_ema=copy.deepcopy(self.encoder);self.projector_ema=copy.deepcopy(self.projector)
        self.encoder_ema.requires_grad_(False);self.projector_ema.requires_grad_(False)
        self.last_loss_parts={};self.train(True)

    def train(self,mode=True):
        super().train(mode)
        if hasattr(self,'encoder_ema'):self.encoder_ema.eval();self.projector_ema.eval()
        return self

    def _generator(self,device,kind):
        if kind in ('positive','negative'):return super()._generator(device,kind)
        key=str(device)+'/'+kind
        if key not in self._sampler_generators:
            offsets={'node_mask':71001,'remask':51001}
            generator=torch.Generator(device=device).manual_seed(self.sampler_seed+offsets[kind])
            if key in self._pending_sampler_states:generator.set_state(self._pending_sampler_states.pop(key))
            self._sampler_generators[key]=generator
        return self._sampler_generators[key]

    @torch.no_grad()
    def ema_update(self):
        momentum=.996
        for student,teacher in ((self.encoder,self.encoder_ema),(self.projector,self.projector_ema)):
            for a,b in zip(student.parameters(),teacher.parameters()):b.mul_(momentum).add_(a,alpha=1-momentum)

    def compute_loss(self,g,mask):
        encoded,rep=self._encode(g,mask);nodes=torch.nonzero(mask,as_tuple=False).flatten()
        types=g.ntype[nodes];feature=[]
        for _ in range(self.setting['remask_views']):
            view=rep
            if self.setting['mode']=='distilled':
                remask=torch.zeros(g.num_nodes,dtype=torch.bool,device=g.device)
                chosen=torch.randperm(g.num_nodes,device=g.device,generator=self._generator(g.device,'remask'))[:g.num_nodes//2]
                remask[chosen]=True
                view=torch.where(remask[:,None],self.dec_mask_token,rep)
            recon=self.decoder(view,g.edge_index,g.edge_attr)
            per=sce_loss(recon[nodes],g.x[nodes],self.alpha_l,reduction='none')
            feature.append(aggregate(per,types,self.balanced))
        feature_loss=torch.stack(feature).sum();latent=encoded.sum()*0
        if self.setting['latent_weight']:
            with torch.no_grad():
                target=self.projector_ema(self.encoder_ema(g.x,g.edge_index,g.edge_attr))
            prediction=self.predictor(self.projector(encoded[:,-self.hidden:]))
            per=sce_loss(prediction,target,1,reduction='none')
            latent=aggregate(per,g.ntype,self.balanced)
        structure=self._link_pred_loss(g,encoded)
        total=feature_loss+self.setting['latent_weight']*latent+structure
        self.last_loss_parts=dict(feature=float(feature_loss.detach()),latent=float(latent.detach()),structure=float(structure.detach()),balanced=self.balanced)
        return total,dict(self.last_loss_parts)
