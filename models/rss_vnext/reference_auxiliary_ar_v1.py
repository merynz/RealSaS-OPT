"""Paper-derived DFS/OPT prefix path. Grammar and vocabulary are clean-room
choices, not unpublished TailorRig token compatibility. No pretrained weights.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class AuxiliaryDFS:
    bins: int
    body_count: int

    def __post_init__(self):
        if self.bins < 2 or self.body_count < 1:
            raise ValueError('REFERENCE_DFS_CAPACITY')

    @property
    def bos(self): return self.bins
    @property
    def eos(self): return self.bins + 1
    @property
    def pad(self): return self.bins + 2
    @property
    def child(self): return self.bins + 3
    @property
    def close(self): return self.bins + 4
    @property
    def anchor(self): return self.bins + 5
    @property
    def vocab_size(self): return self.anchor + self.body_count

    def _parse(self, tokens):
        if not tokens or tokens[0] != self.bos:
            raise ValueError('REFERENCE_DFS_BOS')
        stack, parents, coords = [], [], []
        pending, end = None, False
        for token in tokens[1:]:
            if end:
                raise ValueError('REFERENCE_DFS_AFTER_EOS')
            if pending is not None:
                if not 0 <= token < self.bins:
                    raise ValueError('REFERENCE_DFS_COORDINATE')
                coords[-1].append(token)
                if len(coords[-1]) == 3:
                    stack.append(pending)
                    pending = None
            elif token == self.eos and not stack:
                end = True
            elif token == self.close and stack:
                stack.pop()
            elif (token == self.child and stack) or (self.anchor <= token < self.vocab_size and not stack):
                parents.append(self.body_count + stack[-1] if stack else token - self.anchor)
                pending = len(parents) - 1
                coords.append([])
            else:
                raise ValueError('REFERENCE_DFS_GRAMMAR')
        if end: allowed = ()
        elif pending is not None: allowed = range(self.bins)
        elif stack: allowed = (self.child, self.close)
        else: allowed = (self.eos, *range(self.anchor,self.vocab_size))
        return parents, coords, allowed, end

    def allowed(self, tokens): return self._parse(tokens)[2]

    def encode(self, xyz, parents):
        xyz = torch.as_tensor(xyz)
        p = tuple(parents)
        if xyz.shape != (len(p),3) or not bool(torch.isfinite(xyz).all()) or bool((xyz.abs() > 1).any()):
            raise ValueError('REFERENCE_DFS_UNIT_RANGE')
        children = [[] for _ in range(self.body_count+len(p))]
        for i, parent in enumerate(p):
            if type(parent) is not int or not 0 <= parent < self.body_count+i:
                raise ValueError('REFERENCE_DFS_PARENT_ORDER')
            children[parent].append(self.body_count+i)
        q = ((xyz+1)*(self.bins-1)/2).round().long().tolist()
        stream, order = [self.bos], []
        # Iterative DFS; children retain explicit input order, not coordinate identity.
        work = [(j,self.anchor+b) for b in range(self.body_count) for j in children[b]][::-1]
        while work:
            j, op = work.pop()
            if op == self.close:
                stream.append(op); continue
            stream.extend([op,*q[j-self.body_count]])
            order.append(j-self.body_count)
            work.append((j,self.close))
            work.extend((k,self.child) for k in reversed(children[j]))
        return stream+[self.eos], order

    def decode(self, tokens):
        p, q, _, end = self._parse(tokens)
        if not end: raise ValueError('REFERENCE_DFS_INCOMPLETE')
        return torch.tensor(q,dtype=torch.float32).reshape(-1,3)*2/(self.bins-1)-1, tuple(p)


def opt350m_config(codec):
    # Published facebook/opt-350m dimensions; skeleton vocab replaces text vocab.
    # TailorRig's pretrained-vs-random initialization is not asserted.
    from transformers import OPTConfig
    return OPTConfig(vocab_size=codec.vocab_size,hidden_size=1024,word_embed_proj_dim=512,
                     ffn_dim=4096,num_hidden_layers=24,num_attention_heads=16,
                     max_position_embeddings=2048,do_layer_norm_before=False,
                     activation_function='relu',dropout=.1,attention_dropout=0.,
                     activation_dropout=0.,layerdrop=0.,bos_token_id=codec.bos,
                     eos_token_id=codec.eos,pad_token_id=codec.pad)


class AuxiliaryCausalPrefix(nn.Module):
    def __init__(self, decoder, codec, *, width=512):
        super().__init__()
        self.decoder, self.codec = decoder, codec
        embed = decoder.get_input_embeddings()
        if embed.num_embeddings != codec.vocab_size or embed.embedding_dim != width:
            raise ValueError('REFERENCE_OPT_EXTERNAL_EMBEDDING')
        self.width = width

    @classmethod
    def production(cls, codec):
        from transformers import OPTForCausalLM
        return cls(OPTForCausalLM(opt350m_config(codec)),codec)

    def logits(self, prefix, ids, valid):
        if prefix.ndim != 3 or prefix.shape[-1] != self.width or ids.ndim != 2 or ids.shape != valid.shape or len(ids) != len(prefix) or ids.dtype != torch.long or valid.dtype != torch.bool:
            raise ValueError('REFERENCE_OPT_PREFIX_DOMAIN')
        if not prefix.shape[1] or not ids.shape[1] or prefix.shape[1]+ids.shape[1] > self.decoder.config.max_position_embeddings:
            raise ValueError('REFERENCE_OPT_CONTEXT_CAPACITY')
        if not bool(valid[:,0].all()) or bool((valid[:,1:] & ~valid[:,:-1]).any()) or bool((ids[~valid] != self.codec.pad).any()):
            raise ValueError('REFERENCE_OPT_PADDING')
        emb = self.decoder.get_input_embeddings()(ids)
        x = torch.cat((prefix.to(emb),emb),1)
        mask = torch.cat((torch.ones_like(prefix[...,0],dtype=torch.bool),valid),1)
        # OPT project_in is applied internally to both kinds of 512-d embeddings.
        return self.decoder(inputs_embeds=x,attention_mask=mask.long(),use_cache=False,return_dict=True).logits[:,prefix.shape[1]:]

    def forward(self, prefix, ids, valid):
        for row, mask in zip(ids,valid): self.codec.decode(row[mask].tolist())
        logits = self.logits(prefix,ids,valid)
        target = ids[:,1:].masked_fill(~valid[:,1:],-100)
        return F.cross_entropy(logits[:,:-1].transpose(1,2),target)

    @torch.no_grad()
    def generate(self, prefix, *, max_tokens):
        if self.training or len(prefix) != 1 or max_tokens < 2:
            raise ValueError('REFERENCE_OPT_GENERATION_DOMAIN')
        stream = [self.codec.bos]
        for _ in range(max_tokens-1):
            ids = torch.tensor([stream],device=prefix.device,dtype=torch.long)
            scores = self.logits(prefix,ids,torch.ones_like(ids,dtype=torch.bool))[0,-1]
            allowed = list(self.codec.allowed(stream))
            stream.append(allowed[int(scores[allowed].argmax())])
            if stream[-1] == self.codec.eos:
                return stream,self.codec.decode(stream)
        raise RuntimeError('REFERENCE_DFS_GENERATION_INCOMPLETE')
