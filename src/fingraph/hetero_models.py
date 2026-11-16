"""Phase 06 models. Sparse incidence operations; no all-address attention."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


def sum_to(x, index, n):
    return x.new_zeros((n, *x.shape[1:])).index_add_(0, index, x)


def mean_message(src, edge, n):
    i,j = edge
    count = torch.bincount(j,minlength=n).to(src.dtype).clamp_min(1)
    return sum_to(src[i],j,n) / count[:,None]


def present(edge,n):
    return torch.bincount(edge[1],minlength=n) > 0


def segment_softmax(scores, index, n):
    # scores [E,H], softmax over incoming edges for each destination/head.
    if not len(index): return scores
    ix = index[:,None].expand_as(scores)
    maxima = scores.new_full((n,scores.shape[1]),-torch.inf)
    maxima.scatter_reduce_(0,ix,scores.detach(),reduce='amax',include_self=True)
    exp = (scores-maxima[index]).exp()
    return exp / sum_to(exp,index,n)[index].clamp_min(1e-12)


def undirected(edge):
    return torch.unique(torch.cat([edge,edge.flip(0)],dim=1),dim=1)


class Message(nn.Module):
    def __init__(self,d,attention=False,heads=4):
        super().__init__(); self.attention=attention; self.heads=heads
        self.v=nn.Linear(d,d,bias=False)
        if attention:
            assert d % heads == 0
            self.q=nn.Linear(d,d,bias=False); self.k=nn.Linear(d,d,bias=False)

    def forward(self,src,dst,edge):
        n,d = dst.shape; i,j=edge
        if not self.attention: return mean_message(self.v(src),edge,n)
        h=self.heads; width=d//h
        q=self.q(dst).reshape(n,h,width)[j]
        k=self.k(src).reshape(-1,h,width)[i]
        v=self.v(src).reshape(-1,h,width)[i]
        scores=(q*k).sum(-1)/(width**0.5)
        w=segment_softmax(scores.float(),j,n).to(v.dtype)
        return sum_to(v*w[...,None],j,n).reshape(n,d)


class RelationUpdate(nn.Module):
    def __init__(self,d,n_rel,attention,dropout):
        super().__init__(); self.attention=attention
        self.messages=nn.ModuleList([Message(d,attention) for _ in range(n_rel)])
        self.root=nn.Linear(d,d); self.norm=nn.LayerNorm(d)
        self.drop=nn.Dropout(dropout)
        if attention: self.score=nn.Linear(2*d,1,bias=False)

    def forward(self,dst,relations):
        n=len(dst)
        messages=torch.stack([m(src,dst,e) for m,(src,e) in zip(self.messages,relations)],dim=1)
        mask=torch.stack([present(e,n) for src,e in relations],dim=1)
        if self.attention:
            z=self.score(torch.cat([dst[:,None,:].expand_as(messages),messages],dim=-1)).squeeze(-1)
            w=torch.softmax(z.masked_fill(~mask,-1e4),dim=1)*mask
        else: w=mask.to(dst.dtype)
        w=w/w.sum(1,keepdim=True).clamp_min(1e-12)
        return self.norm(dst+self.drop(F.gelu(self.root(dst)+(messages*w[...,None]).sum(1))))


@dataclass
class Result:
    logits: torch.Tensor
    tx_z: torch.Tensor
    addr_z: torch.Tensor | None = None
    class_logits: torch.Tensor | None = None


# Final configuration from phase05/phaseC_final_test/runs/
# GraphSAGE_2layers_final/seed_42/metrics.json (same across seeds).
GRAPH_SAGE_FINAL = {
    "feature_mode": "all", "preprocess": "median_quantile",
    "hidden_dim": 64, "dropout": .3, "num_layers": 2,
    "learning_rate": .001, "weight_decay": .0001,
    "epochs": 120, "patience": 20, "weight_multiplier": 1.,
    "edge_mode": "real", "optimizer": "Adam",
    "loss": "weighted_cross_entropy", "seeds": [42, 123, 2026],
    "step_encoding": False, "missing_indicator": False,
}

class GraphSAGE(nn.Module):
    """Original Phase05 PyG two-layer architecture; expose hidden embedding."""
    def __init__(self,in_dim,d=64,dropout=.3):
        super().__init__()
        from torch_geometric.nn import SAGEConv
        self.convs=nn.ModuleList([SAGEConv(in_dim,d), SAGEConv(d,2)])
        self.dropout=dropout
    def forward(self,s,prior=None):
        from torch_geometric.utils import to_undirected
        e=to_undirected(s.tt,num_nodes=len(s.x))
        z=F.relu(self.convs[0](s.x,e))
        logits=self.convs[1](F.dropout(z,p=self.dropout,training=self.training),e)
        return Result(logits[:,1]-logits[:,0],z, class_logits=logits)


class HeteroEncoder(nn.Module):
    """Alternating address then transaction updates; role-specific messages."""
    def __init__(self,in_dim,d=64,dropout=.3,attention=False):
        super().__init__(); self.tx=nn.Linear(in_dim,d); self.addr=nn.Linear(4,d)
        self.au=nn.ModuleList([RelationUpdate(d,2,attention,dropout) for _ in range(2)])
        self.tu=nn.ModuleList([RelationUpdate(d,3,attention,dropout) for _ in range(2)])
        self.head=nn.Linear(d,1)
    def forward(self,s,prior=None):
        x=F.gelu(self.tx(s.x)); a=F.gelu(self.addr(s.a)); e=undirected(s.tt)
        for au,tu in zip(self.au,self.tu):
            a=au(a,[(x,s.inp.flip(0)),(x,s.out)])
            x=tu(x,[(x,e),(a,s.inp),(a,s.out.flip(0))])
        return Result(self.head(x).squeeze(-1),x,a)


class SetPool(nn.Module):
    """K transaction-conditioned slots per role; O(K * incidences * d)."""
    def __init__(self,d,k):
        super().__init__(); self.k=k; self.d=d
        self.q=nn.Linear(d,k*d); self.key=nn.Linear(d,d); self.val=nn.Linear(d,d)
    def forward(self,a,x,edge):
        i,j=edge; n=len(x); d=self.d
        q=self.q(x).reshape(n,self.k,d)
        key=self.key(a)[i]; val=self.val(a)[i]
        slots=[]
        for k in range(self.k):
            score=(q[j,k]*key).sum(-1,keepdim=True)/(d**0.5)
            w=segment_softmax(score.float(),j,n).to(val.dtype)
            slots.append(sum_to(w*val,j,n))
        return torch.stack(slots,dim=1)


class RATH(nn.Module):
    """Directed role sets + compact cross-attention + optional snapshot memory."""
    def __init__(self,in_dim,d=64,dropout=.3,k=4,temporal=False,use_history=False):
        super().__init__(); self.temporal=temporal; self.d=d
        self.tx=nn.Linear(in_dim,d); self.addr=nn.Linear(4,d)
        self.input_context=nn.Linear(d,d,bias=False); self.output_context=nn.Linear(d,d,bias=False)
        self.addr_norm=nn.LayerNorm(d); self.gru=nn.GRUCell(d,d)
        self.history_enc=nn.Linear(6,d,bias=False) if use_history else None
        self.state_norm=nn.LayerNorm(d)
        self.graph=nn.ModuleList([RelationUpdate(d,1,True,dropout) for _ in range(2)])
        self.pin=SetPool(d,k); self.pout=SetPool(d,k)
        self.io=nn.MultiheadAttention(d,4,batch_first=True,dropout=dropout)
        self.oi=nn.MultiheadAttention(d,4,batch_first=True,dropout=dropout)
        self.fuse=nn.Linear(2*d,d); self.gate=nn.Linear(2*d,d)
        self.norm=nn.LayerNorm(d); self.drop=nn.Dropout(dropout); self.head=nn.Linear(d,1)

    def forward(self,s,prior=None):
        x=F.gelu(self.tx(s.x)); e=undirected(s.tt)
        z=x
        for layer in self.graph: z=layer(z,[(z,e)])
        a=F.gelu(self.addr(s.a))
        a=self.addr_norm(a+self.input_context(mean_message(x,s.inp.flip(0),len(a)))
                           +self.output_context(mean_message(x,s.out,len(a))))
        if self.history_enc is not None:
            a=a+self.history_enc(s.history)
        if self.temporal:
            if prior is None or prior.shape != a.shape: raise ValueError('Supply prior memory for active addresses')
        else:
            if prior is not None: raise ValueError('Static model has no historical memory')
            prior=torch.zeros_like(a)
        # Same cell in both variants. Static receives zero state.
        # Current state participates in classification, so GRU receives gradients.
        if len(a): a=self.state_norm(a+self.gru(a,prior))
        p=self.pin(a,x,s.inp); q=self.pout(a,x,s.out.flip(0))
        has_in=present(s.inp,len(x)); has_out=present(s.out.flip(0),len(x))
        both=has_in & has_out
        if both.any():
            pi,qi=p[both],q[both]
            p=p.clone(); q=q.clone()
            p[both]=pi+self.io(pi,qi,qi,need_weights=False)[0]
            q[both]=qi+self.oi(qi,pi,pi,need_weights=False)[0]
        actor=F.gelu(self.fuse(torch.cat([p.mean(1),q.mean(1)],dim=-1)))
        gate=torch.sigmoid(self.gate(torch.cat([z,actor],dim=-1)))
        h=self.norm(z+self.drop((has_in|has_out)[:,None]*gate*actor))
        return Result(self.head(h).squeeze(-1),h,a)


class MemoryBank:
    """External detached CPU state; replay in chronological order per epoch/eval."""
    def __init__(self,n_addresses,d=64):
        self.values=torch.zeros(n_addresses,d); self.last_step=0
    def read(self,s):
        if s.step <= self.last_step: raise ValueError('Non-chronological memory read')
        return self.values[s.addr_global.cpu()].to(s.x.device)
    def commit(self,s,result):
        if s.step <= self.last_step: raise ValueError('Non-chronological memory update')
        if result.addr_z is None: raise ValueError('No address state')
        self.values[s.addr_global.cpu()]=result.addr_z.detach().cpu()
        self.last_step=s.step


def make_model(name,in_dim,d=64,dropout=.3,use_history=None):
    if use_history is None: use_history = (name == "RATH-Temporal")
    if use_history and not name.startswith("RATH"): raise ValueError("History option is RATH-only")
    if name=='GraphSAGE': return GraphSAGE(in_dim,d,dropout)
    if name=='HeteroGraphSAGE': return HeteroEncoder(in_dim,d,dropout,False)
    if name=='TRGT': return HeteroEncoder(in_dim,d,dropout,True)
    if name=='RATH-Static': return RATH(in_dim,d,dropout,temporal=False,use_history=use_history)
    if name=='RATH-Temporal': return RATH(in_dim,d,dropout,temporal=True,use_history=use_history)
    raise ValueError(name)

# Only these three are in the main experimental plan.
MODELS=('GraphSAGE','HeteroGraphSAGE','RATH-Temporal')
