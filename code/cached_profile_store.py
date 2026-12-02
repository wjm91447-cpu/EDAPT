"""Same bounded graph cache, retaining the existing lawful behavior profile."""
from cached_native_store import CachedNativeStore
from unified import Store


class CachedProfileStore(CachedNativeStore):
    def arrays(self,tag):
        value=Store.arrays(self,tag)
        while len(self.cache)>1:self.cache.popitem(last=False)
        return value
