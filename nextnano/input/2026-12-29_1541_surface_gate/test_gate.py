"""No solver is launched. Optional integration checks use existing native data."""
from unittest import TestCase,main,skipUnless
from unittest.mock import patch
import numpy as np
import evaluate as ev
from prepare import check_layer,geometry,make,cases,P,O

class TestGate(TestCase):
    def test_periodic(self):
        self.assertAlmostEqual(check_layer([(0,0,39.463)]),6.537)
        with self.assertRaises(ValueError): check_layer([(0,0,46)],minimum=0)
        with self.assertRaises(ValueError): check_layer([(-17,0,10),(17,0,12)])
        with self.assertRaises(ValueError): check_layer([(-17,0,20),(17,0,25)],minimum=0)
        self.assertAlmostEqual(check_layer([(-10,0,16),(10,0,18)]),3)
    def test_vertical(self):
        with self.assertRaises(ValueError): geometry(h=6)
        with self.assertRaises(ValueError): geometry(h=5.774)
        self.assertAlmostEqual(geometry()['apex_to_surface_nm'],6.140143480896332)
    def test_staged(self):
        for name in cases: ev.validated(name)
        for model,names in ev.MODELS.items():
            for a,b in zip(names[:2],names[2:]):
                for k in ('pin','sheet','alpha','e','h'):
                    self.assertEqual(cases[a].get(k),cases[b].get(k))
                self.assertFalse(cases[b]['coarse'])
                self.assertEqual(b.startswith('fineTrap'),model=='trap')
        with self.assertRaises(ValueError): make(1,1,1,sheet=5.e12)
    def test_log_and_residual(self):
        t=np.array([[1,0,.5,.4,.2],[2,1,.0002,0,.00001]])
        msg='SOLVING QUANTUM-POISSON FINISHED'
        self.assertFalse(ev.check_iterations(t,msg,30))
        self.assertIn('solver',ev.check_iterations(t,msg+' QUANTUM-POISSON failed to converge!!',30))
        self.assertIn('iteration_limit',ev.check_iterations(t,msg,2))
        for j,v,reason in [(1,0,'approximate_final'),(2,.001,'electron_residual'),
                           (3,.001,'hole_residual'),(4,.001,'potential_residual')]:
            u=t.copy()
            u[-1,j]=v
            self.assertIn(reason,ev.check_iterations(u,msg,30))
        t[-1,2]=np.nan
        with self.assertRaises(ValueError): ev.check_iterations(t,msg,30)
    def test_missing(self):
        with patch.object(ev,'inspect',side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError): ev.gate('trap','pilot')
    @skipUnless((O/'trap32/copy_complete.txt').exists(),'local extended diagnostic')
    def test_real_tail(self):
        rows={k:ev.inspect(k) for k in ('trap32','trap50')}
        self.assertIn('trap32:tail_e',ev.compare(('trap32','trap50'),rows)['fails'])
    @skipUnless((O/'pin12/copy_complete.txt').exists(),'local extended diagnostic')
    def test_real_nonconvergence(self):
        self.assertIn('solver',ev.inspect('pin12')['fails'])
    @skipUnless((O/'trap40/copy_complete.txt').exists(),'local extended diagnostic')
    def test_real_offset(self):
        names=('trap40','trap50')
        rows={k:ev.inspect(k) for k in names}
        self.assertTrue(ev.compare(names,rows)['passed'])
        rows['trap50']['e']['edge']+=.003
        self.assertFalse(ev.compare(names,rows)['passed'])

if __name__=='__main__': main(verbosity=2)
