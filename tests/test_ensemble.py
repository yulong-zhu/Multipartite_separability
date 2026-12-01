"""Independent dense identities for the reduced losses and block recurrence."""
import unittest
import numpy as np
from separability.states import pure_state
from separability.structures import make_spec
from separability.ensemble import Ensemble
from separability.optimization import fit


class EnsembleTests(unittest.TestCase):
    def test_reduced_losses_against_dense(self):
        for name in ('GHZ','Cluster','W','Dicke'):
            for kind,value in [('FSEP',None),('KPART',2)]:
                model=Ensemble(3,name,make_spec(3,kind,value),k=6)
                params=model.random_parameters(5)
                rho=np.asarray(model.density(params));target=np.asarray(model.target(.12))
                dense=8*np.linalg.norm(rho-target,'fro')**2
                self.assertAlmostEqual(float(model.loss(params,.12)),dense,places=11)
                self.assertAlmostEqual(np.trace(rho).real,1.,places=12)
                self.assertGreater(np.linalg.eigvalsh(rho).min(),-1e-12)

    def test_nonadjacent_partition_tensor_order(self):
        model=Ensemble(3,'GHZ',make_spec(3,'FIXED',cut=((0,2),(1,))),k=1,symmetry='none')
        params=model.random_parameters(2)
        factors,w=model.normalize(params)
        actual=np.asarray(model.seed_vectors(factors))[0]
        expected=np.array([factors[0][0][0,((i>>2)&1)*2+(i&1)]*factors[0][1][0,(i>>1)&1] for i in range(8)])
        np.testing.assert_allclose(actual,expected)

    def test_unsafe_permutation_average_rejected(self):
        spec=make_spec(3,'FIXED',cut=((0,1),(2,)))
        with self.assertRaises(ValueError):Ensemble(3,'W',spec,symmetry='orbit')
        self.assertEqual(Ensemble(3,'W',spec).symmetry,'none')

    def test_adam_retains_final_update_and_lbfgs_best(self):
        model=Ensemble(2,'GHZ',make_spec(2),k=8)
        start=model.random_parameters(42)
        initial=float(model.loss(start,.15))
        best,report=fit(model,.15,params=start,phases=((.01,1),),chunk_size=1)
        self.assertLess(report['loss'],initial)
        self.assertAlmostEqual(report['loss'],float(model.loss(best,.15)))
        refined,new=fit(model,.15,params=best,phases=(),lbfgs_steps=2,chunk_size=1)
        self.assertLessEqual(new['loss'],report['loss'])
        self.assertTrue(bool(model.valid(refined)))


if __name__=='__main__':unittest.main()
