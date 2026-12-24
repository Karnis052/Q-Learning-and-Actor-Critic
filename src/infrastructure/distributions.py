import torch
import torch.distributions as D 
from typing import Union


def make_multi_normal(
    mean: torch.Tensor, std: Union[float, torch.Tensor]
) -> D.Distribution:
    if isinstance(std, float):
        std = torch.tensor(std, device=mean.device)
        
    if std.shape == ():
        std = std.expand(mean.shape)
    
    return D.Independent(D.Normal(mean, std), reinterpreted_batch_ndims=1)


def make_tanh_transformed(
    mean: torch.Tensor, std: Union[float, torch.Tensor]
) -> D.Distribution:
    if isinstance(std, float):
        std = torch.tensor(std, device=mean.device)
    if std.shape == ():
        std = std.expand(mean.shape)
    
    return D.Independent(
        D.TransformedDistribution(
            base_distribution=D.Normal(mean, std),
            transforms=[D.TanhTransform(cache_size=1)],
        ),
        reinterpreted_batch_ndims=1
    )

