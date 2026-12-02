import unittest
import numpy as np
import torch
from unified import make_graph,upper_position,combine_evidence
from evaluate import best_threshold,measures


class UnifiedProtocolTests(unittest.TestCase):
    def test_tail_counts_match_direct_oracle(self):
        ref=np.array([1.,2.,2.,3.]);values=np.array([0.,1.,2.,2.5,4.])
        expected=[1-(1+np.sum(ref>=s))/(len(ref)+1) for s in values]
        np.testing.assert_allclose(upper_position(ref,values),expected)

    def test_tied_threshold_realizable(self):
        y=np.array([1,0,0]);s=np.array([.9,.9,.2]);ids=np.arange(3)
        tau=best_threshold(s,y);self.assertAlmostEqual(measures(ids,s,y,tau)['f1'],200/3)

    def test_threshold_cannot_change_AP(self):
        y=np.array([0,1,1,0]);s=np.array([.9,.8,.2,.1]);ids=np.arange(4)
        a=measures(ids,s,y,.85);b=measures(ids,s,y,.15)
        self.assertEqual(a['grouped_ap'],b['grouped_ap']);self.assertEqual(a['auc'],b['auc'])

    def test_isolated_nodes_remain_in_graph(self):
        g=make_graph('tiny',np.eye(3,dtype=np.float32),np.array([[0],[1]],dtype=np.int64),np.array([0]),np.arange(3),1)
        self.assertEqual(g.num_nodes,3);self.assertEqual(g.rel_part[0].tolist(),[0,1])

    def test_small_model_forward_and_backward(self):
        from legacy_core.src.model.autoencoder import RECALModel
        import json
        from unified import ROOT
        cfg=json.loads((ROOT/'EXPERIMENT_CONFIG.json').read_text())
        g=make_graph('tiny',np.eye(4,dtype=np.float32),np.array([[0,1,2,3],[1,2,3,0]],dtype=np.int64),np.array([0,1,0,1]),np.arange(4),2)
        model=RECALModel(4,2,cfg);mask=torch.tensor([True,False,True,False])
        loss,_=model(g,mask);loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None for p in model.parameters()))


if __name__=='__main__':unittest.main()
