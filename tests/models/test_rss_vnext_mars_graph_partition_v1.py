"""Synthetic graph-only structural partition tests; no private data."""
import numpy as np
import pytest
from models.rss_vnext.mars_graph_partition_v1 import (
 partition_current_graph_v1 as build, ANCHOR_GROUP, ROOT_COMPONENT_GROUP,
 graph_domain_sha256)
def sample():
 # Non-topological order, two independent roots, coincident occurrence rows,
 # one material-free exterior pivot, candidates that alias a verified row.
 x=np.array([[0,0,0],[0,0,0],[.1,.2,.3],[0,0,0],[.2,.3,.4],
             [.7,-.8,.9],[2.,-1.,.4]],dtype=np.float32)
 p=np.array([2,-1,-1,0,3,1,5],np.int32)
 ids=np.array([9,12,42,6,20,45,16],np.int64)
 r=np.full(19,-1,np.int64);r[[0,1,2,3]]=[0,3,1,3]
 v=np.zeros(19,bool);v[[0,1]]=True
 return x,p,ids,r,v
def test_partition_exact_roles_and_distinct_roots():
 x,p,ids,r,v=sample();q=build(x,p,ids,r,v)
 assert q.nearest_anchor_role.tolist()==[0,-1,-1,1,1,-1,-1]
 assert q.ancestor_reference_row.tolist()==[0,1,2,3,3,1,1]
 assert q.root_component_row.tolist()==[2,1,2,2,2,1,1]
 assert q.ancestor_distance.tolist()==[0,0,0,0,1,1,2]
 assert q.group_kind.tolist()==[ANCHOR_GROUP,ANCHOR_GROUP,ROOT_COMPONENT_GROUP,ROOT_COMPONENT_GROUP]
 assert q.group_key.tolist()==[0,1,1,2];assert q.group_reference_row.tolist()==[0,3,1,2]
 np.testing.assert_array_equal(q.order,[0,3,4,1,5,6,2])
 np.testing.assert_array_equal(q.order[q.inverse],np.arange(7))
 np.testing.assert_array_equal(q.restore_parent(),p)
 np.testing.assert_array_equal(q.native_node_ids[q.order][q.inverse],ids)
 np.testing.assert_array_equal(q.coordinates,x)
 np.testing.assert_allclose(q.reconstruct_offsets(),x,atol=1e-12,rtol=0)
 assert q.role_rows[3]==3 and not q.verified_role_mask[3]
 assert not q.ownership_claim and not q.attachment_claim and not q.training_admission
 with pytest.raises(ValueError):q.parent.setflags(write=True)
 with pytest.raises(ValueError):q.coordinates.setflags(write=True)
def test_no_verified_anchors_keeps_distinct_roots():
 x,p,ids,r,v=sample();q=build(x,p,ids,r,np.zeros(19,bool))
 assert np.all(q.nearest_anchor_role==-1)
 assert q.group_key.tolist()==[1,2] and np.unique(q.group_reference_row).size==2
 np.testing.assert_array_equal(q.restore_parent(),p)
def test_input_immutability_and_hash_pin():
 x,p,ids,r,v=sample();sig=graph_domain_sha256(x,p,ids,r,v);q=build(x,p,ids,r,v,expected_domain_sha256=sig)
 assert q.domain_sha256==sig
 x[0]=[1,2,3];p[0]=1;ids[0]=99
 assert q.coordinates[0,0]==0 and q.parent[0]==2 and q.native_node_ids[0]==9
 with pytest.raises(ValueError,match="GRAPH_DOMAIN_PIN"):build(x,p,ids,r,v,expected_domain_sha256=sig)
@pytest.mark.parametrize("field,value,msg",[
 (1,[0,-1,-1,0,3,1,5],"SELF_PARENT"),
 (1,[3,-1,-1,0,3,1,5],"PARENT_CYCLE"),
 (1,[7,-1,-1,0,3,1,5],"PARENT_DOMAIN"),
 (1,[-2,-1,-1,0,3,1,5],"PARENT_DOMAIN"),
 (2,[9,9,42,6,20,45,16],"DUPLICATE_NATIVE_NODE_ID"),
 (2,np.array([2**64-1,12,42,6,20,45,16],np.uint64),"NODE_ID_DOMAIN"),
 (4,np.zeros(19,np.uint8),"VERIFIED_ROLE_MASK"),
 (0,np.full((7,3),np.nan),"COORDINATES"),
])
def test_reject_invalid_graph(field,value,msg):
 args=list(sample());args[field]=np.asarray(value)
 with pytest.raises(ValueError,match=msg):build(*args)
def test_duplicate_verified_and_missing_pointer_rejected():
 x,p,ids,r,v=sample();v[3]=True
 with pytest.raises(ValueError,match="VERIFIED_ROLE_POINTER"):build(x,p,ids,r,v)
 v[3]=False;v[18]=True
 with pytest.raises(ValueError,match="VERIFIED_ROLE_POINTER"):build(x,p,ids,r,v)
def test_nonfinite_offset_rejected_without_silent_clip():
 x,p,ids,r,v=sample();x=x.astype(np.float64);x[0]=1e308;x[2]=-1e308
 # child 3 owns its own anchor; node 4 offset finite, choose child 0 unverified
 v[0]=False
 with pytest.raises(ValueError,match="OFFSET_NONFINITE"):build(x,p,ids,r,v)
def test_deep_arbitrary_order_forest_without_recursion():
 n=3000;x=np.zeros((n,3),np.float64);p=np.arange(1,n+1,dtype=np.int64);p[-1]=-1
 r=np.full(19,-1,np.int64);r[0]=n-1;v=r>=0
 q=build(x,p,np.arange(n,dtype=np.int64),r,v)
 assert q.ancestor_distance[0]==n-1 and q.order[0]==n-1
 np.testing.assert_array_equal(q.restore_parent(),p)
