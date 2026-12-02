"""Bounded CUDA graph reuse; inputs and graph populations remain unchanged."""
from collections import OrderedDict
import torch
from paper_input_store import PaperInputStore
from unified import guard


class CachedNativeStore(PaperInputStore):
    def __init__(self,home,manifest,device='cuda',budget=1<<30):
        super().__init__(home,manifest);self.device=torch.device(device);self.budget=budget;self.graph_cache=OrderedDict();self.used=0
    def arrays(self,tag):
        value=super().arrays(tag)
        while len(self.cache)>1:self.cache.popitem(last=False)
        return value
    def graph(self,tag,rng=None,max_edges=None):
        if rng is not None or max_edges is not None:raise ValueError('R8 cache only accepts complete graphs')
        if tag in self.graph_cache:
            self.graph_cache.move_to_end(tag);return self.graph_cache[tag]
        guard();g=super().graph(tag).to(self.device)
        size=g.nbytes()
        if size<=self.budget:
            while self.used+size>self.budget and self.graph_cache:
                _,old=self.graph_cache.popitem(last=False);self.used-=old.nbytes()
            self.graph_cache[tag]=g;self.used+=size
        return g
