import torch
import pytest
from torch import nn
from types import SimpleNamespace
from models.rss_vnext.reference_auxiliary_ar_v1 import AuxiliaryDFS, AuxiliaryCausalPrefix, opt350m_config


def test_dfs_branch_roundtrip():
    c=AuxiliaryDFS(256,3)
    x=torch.tensor([[.1,.2,.3],[.1,.2,.3],[.7,.8,.9],[-.4,.2,.3]])
    p=(1,0,3,3)
    tokens,order=c.encode(x,p)
    y,q=c.decode(tokens)
    assert order==[1,0,2,3] and q==(0,1,4,4)
    assert (y-x[order]).abs().max() <= 1/255+1e-6
    for i in range(1,len(tokens)): assert tokens[i] in c.allowed(tokens[:i])
    with pytest.raises(ValueError): c.decode(tokens[:-1])
    assert c.decode([c.bos,c.eos])[0].shape==(0,3)


class TinyCausal(nn.Module):
    # Diagnostic interface double, NOT an OPT implementation.
    def __init__(self,vocab):
        super().__init__(); self.config=SimpleNamespace(max_position_embeddings=64)
        self.emb=nn.Embedding(vocab,8); self.project=nn.Linear(8,16)
        self.block=nn.TransformerEncoderLayer(16,4,32,dropout=0,batch_first=True)
        self.head=nn.Linear(16,vocab)
    def get_input_embeddings(self): return self.emb
    def forward(self,inputs_embeds,attention_mask,**kwargs):
        h=self.project(inputs_embeds); n=h.shape[1]
        causal=torch.ones(n,n,device=h.device,dtype=torch.bool).triu(1)
        return SimpleNamespace(logits=self.head(self.block(h,src_mask=causal,src_key_padding_mask=~attention_mask.bool())))


def test_prefix_causality_and_gradient():
    torch.manual_seed(7)
    c=AuxiliaryDFS(8,2); m=AuxiliaryCausalPrefix(TinyCausal(c.vocab_size),c,width=8)
    stream,_=c.encode(torch.zeros(1,3),(0,)); ids=torch.tensor([stream]); valid=torch.ones_like(ids,dtype=torch.bool)
    prefix=torch.randn(1,5,8,requires_grad=True)
    loss=m(prefix,ids,valid); loss.backward(); assert prefix.grad.norm()>0
    modified=ids.clone(); modified[0,3]=1
    a=m.logits(prefix,ids,valid); b=m.logits(prefix,modified,valid)
    torch.testing.assert_close(a[:,:3],b[:,:3])
    assert not torch.allclose(a,m.logits(prefix+torch.randn_like(prefix),ids,valid))
    pad=torch.cat((ids,torch.full((1,2),c.pad)),1)
    mask=pad!=c.pad; torch.testing.assert_close(m(prefix,pad,mask),loss)
    with pytest.raises(ValueError): m.logits(torch.zeros(1,64,8),ids,valid)


def test_real_opt_projection_and_causal_prefix():
    transformers=pytest.importorskip("transformers")
    c=AuxiliaryDFS(8,2); cfg=opt350m_config(c)
    assert (cfg.hidden_size,cfg.word_embed_proj_dim,cfg.num_hidden_layers,cfg.num_attention_heads)==(1024,512,24,16)
    # Real OPT implementation, reduced diagnostic dimensions; not full-size qualification.
    cfg.hidden_size=32; cfg.word_embed_proj_dim=16; cfg.num_hidden_layers=2
    cfg.num_attention_heads=4; cfg.ffn_dim=64; cfg.max_position_embeddings=64; cfg.dropout=0.
    m=AuxiliaryCausalPrefix(transformers.OPTForCausalLM(cfg),c,width=16)
    assert m.decoder.model.decoder.project_in.in_features==16
    assert m.decoder.model.decoder.project_in.out_features==32
    tokens,_=c.encode(torch.zeros(1,3),(1,))
    ids=torch.tensor([tokens]); valid=torch.ones_like(ids,dtype=torch.bool)
    prefix=torch.randn(1,5,16,requires_grad=True)
    loss=m(prefix,ids,valid); loss.backward()
    assert prefix.grad.norm()>0 and m.decoder.model.decoder.project_in.weight.grad.norm()>0
    other=ids.clone(); other[0,3]=1
    torch.testing.assert_close(m.logits(prefix,ids,valid)[:,:3],m.logits(prefix,other,valid)[:,:3])
