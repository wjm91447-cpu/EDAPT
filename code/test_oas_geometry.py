import unittest
import numpy as np
from oas_geometry import geometry,shrinkage
from sklearn.covariance import oas


class OASFormula(unittest.TestCase):
    def test_weighted_formula_matches_library_on_expanded_population(self):
        x=np.array([[0.,1.,2.],[2.,3.,-1.],[4.,-1.,0.],[1.,3.,5.]])
        weights=np.array([40,20,30,10]);center,_,white,cov=geometry(x,weights)
        reference,amount=oas(np.repeat(x,weights,axis=0))
        self.assertAlmostEqual(shrinkage(cov,weights.sum()),amount,places=12)
        np.testing.assert_allclose(white.T@reference@white,np.eye(3),atol=1e-12)


if __name__=='__main__':unittest.main()
