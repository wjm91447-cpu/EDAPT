"""Exact duplicate weighting must agree with expanded KNN, including k cuts."""
import unittest
import numpy as np
import torch
from full_index_control import weighted_knn


class WeightedNeighbors(unittest.TestCase):
    def test_duplicate_weighting_matches_expansion(self):
        index=np.array([[0.,0.],[1.,2.],[3.,4.]],dtype=np.float32);weights=np.array([5,2,3]);q=np.array([[0.,0.],[2.,3.],[8.,9.]],dtype=np.float32)
        expanded=np.repeat(index,weights,axis=0)
        distance=torch.cdist(torch.tensor(q),torch.tensor(expanded)).sort(1).values.numpy()
        result=weighted_knn(index,weights,q,[1,4,7,10],device='cpu',query_block=2,index_block=2)
        for k,v in result.items():np.testing.assert_allclose(v,distance[:,:k].mean(1),rtol=2e-6,atol=2e-6)

    def test_invalid_logical_k_rejected(self):
        with self.assertRaises(ValueError):weighted_knn(np.zeros((1,2)),np.array([2]),np.ones((1,2)),[3],device='cpu')


if __name__=='__main__':unittest.main()
