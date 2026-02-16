from dataclasses import dataclass
import numpy as np
import torch
import os

@dataclass
class DomainData:
    parent: str
    name: str
    domain: str
    features: torch.Tensor   # [N, D]
    labels: torch.Tensor     # [N]

    def __len__(self):
        return self.features.shape[0]
    
    def get_metadata(self):
        return self.parent, self.name, self.domain, self.features, self.labels
    
    @classmethod
    def ConcatDataset(cls, datasets, max_samples=None, seed=0):
        assert len(datasets) > 0

        parents  = [d.parent for d in datasets]
        names    = [d.name for d in datasets]
        domains  = [d.domain for d in datasets]
        features = [d.features for d in datasets]
        labels   = [d.labels for d in datasets]

        parent = "_".join(dict.fromkeys(parents))
        name   = "_".join(dict.fromkeys(names))
        domain = "_".join(dict.fromkeys(domains))

        features = torch.cat(features, dim=0)
        labels   = torch.cat(labels, dim=0)

        if max_samples is not None:
            assert max_samples > 0

            n = features.shape[0]
            if max_samples < n:
                g = torch.Generator()
                g.manual_seed(seed)
                idx = torch.randperm(n, generator=g)[:max_samples]
                features = features[idx]
                labels   = labels[idx]

        return cls(parent, name, domain, features, labels)

