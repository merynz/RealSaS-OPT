"""Full-bank observation context on predicted actor addresses only."""
import torch
from torch import nn
from .material_component_bank_v1 import axis_full_bank_attention_v1

class ObservationReadBlockV8(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.norm=nn.LayerNorm(width)
        self.read=nn.MultiheadAttention(width,heads,batch_first=True)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,width))

    def forward(self,x,memory):
        x=x+axis_full_bank_attention_v1(self.read,self.norm(x),memory)
        return x+self.ff(x)

class PoseForestContextV8(nn.Module):
    def __init__(self,width,heads,layers):
        super().__init__()
        self.geometry=nn.Linear(7,width)
        self.graph=nn.ModuleList(nn.Sequential(nn.LayerNorm(3*width),nn.Linear(3*width,width),nn.GELU(),nn.Linear(width,width)) for _ in range(layers))
        self.global_read=nn.ModuleList(nn.MultiheadAttention(width,heads,batch_first=True) for _ in range(layers))
        self.observation=nn.ModuleList(ObservationReadBlockV8(width,heads) for _ in range(layers))

    def forward(self,x,memory,pivots,parents):
        ids=torch.arange(len(parents),device=x.device)
        parent=torch.tensor(parents,device=x.device,dtype=torch.long)
        root=parent<0
        safe=parent.clamp_min(0)
        child=ids[~root];host=parent[~root]
        offset=(pivots-pivots[safe]).masked_fill(root[:,None],0.)
        x=x+self.geometry(torch.cat((pivots,offset,root[:,None].to(pivots)),-1).to(x))[None]
        degree=x.new_zeros(len(parents)).index_add(0,host,x.new_ones(len(host))).clamp_min(1.)
        for graph,global_read,obs in zip(self.graph,self.global_read,self.observation):
            h=x[0]
            up=h[safe].masked_fill(root[:,None],0.)
            down=torch.zeros_like(h).index_add(0,host,h[child])/degree[:,None]
            x=x+graph(torch.cat((h,up,down),-1))[None]
            x=x+axis_full_bank_attention_v1(global_read,x,x)
            x=obs(x,memory)
        return x
