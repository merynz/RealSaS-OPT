"""Source animation ownership, not a physical controller specification."""
import hashlib
import json
from .native_palette_graph_v8 import project_native_palette_graph_v8


def source_channel_ownership_v1(source_bytes, binder_identity):
    """Map source TRS channels to exact projected native local addresses.

    A skipped ancestor can affect several local matrices. A direct palette
    channel is owned by its own local matrix, not every descendant local.
    Morph weights and outside-projection nodes are not negative labels.
    This is provenance, not a claim that each source channel is a separate
    DOF or that folded affine motion admits exact TRS in arbitrary poses.
    """
    digest=hashlib.sha256(source_bytes).hexdigest()
    if digest!=binder_identity['source_asset_sha256']:
        raise ValueError('SOURCE_CHANNEL_ASSET_PIN')
    source=json.loads(source_bytes); nodes=source['nodes']; graph=binder_identity['source_graph']
    parents=[-1]*len(nodes)
    for i,node in enumerate(nodes):
        for child in node.get('children',[]):
            if type(child) is not int or not 0<=child<len(nodes) or parents[child]!=-1:
                raise ValueError('SOURCE_CHANNEL_FOREST')
            parents[child]=i
    rebuilt=project_native_palette_graph_v8(parents,graph['source_palette'],graph['axis_nodes'])
    if rebuilt!=graph:raise ValueError('SOURCE_CHANNEL_GRAPH_PIN')
    axis={n:i for i,n in enumerate(graph['axis_nodes'])}; folded={}
    for n,path in zip(graph['source_palette'],graph['source_nonpalette_ancestor_paths']):
        for p in path:folded.setdefault(p,[]).append(axis[n])
    rows=[]
    for ci,clip in enumerate(source.get('animations',[])):
        seen=set();samplers=clip['samplers']
        for ai,channel in enumerate(clip['channels']):
            target=channel['target']; n=target.get('node'); path=target.get('path'); s=channel['sampler']
            if (type(s) is not int or not 0<=s<len(samplers) or
                    (n is not None and (type(n) is not int or not 0<=n<len(nodes)))):
                raise ValueError('SOURCE_CHANNEL_ADDRESS')
            if n is not None and (n,path) in seen:raise ValueError('SOURCE_CHANNEL_DUPLICATE')
            seen.add((n,path)); sampler=samplers[s]
            if path not in ('translation','rotation','scale') or n is None:
                status='UNMAPPED_CHANNEL_KIND'; actions=[]
            elif n in axis:status='DIRECT_PALETTE_LOCAL';actions=[axis[n]]
            elif n in folded:status='FOLDED_ANCESTOR_LOCAL';actions=sorted(folded[n])
            else:status='OUTSIDE_PALETTE_PROJECTION';actions=[]
            rows.append(dict(clip_index=ci,channel_index=ai,source_node=n,
                source_node_name=nodes[n].get('name') if n is not None else None,
                path=path,sampler_index=s,input_accessor=sampler['input'],output_accessor=sampler['output'],
                interpolation=sampler.get('interpolation','LINEAR'),status=status,native_local_actions=actions))
    return dict(source_asset_sha256=digest,rows=rows,legal_dof_qualified=False,
        physical_limits_qualified=False,physical_constraint_qualified=False,
        teacher_admission=False,training_admission=False)
