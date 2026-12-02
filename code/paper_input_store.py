"""Select the native type block without modifying any frozen graph file."""
from unified import Store


class PaperInputStore(Store):
    def arrays(self,tag):
        z=super().arrays(tag)
        return dict(z,x=z['x'][:,:self.manifest['node_types']])
