import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from heterogeneous_fedgan import aggregate_generator, metadata, union_codec, projection, networks, default_schemas


class HeterogeneousTests(unittest.TestCase):
    def test_union_projection_no_missing_imputation(self):
        a = pd.DataFrame({'income':['10','20'], 'loan_amount':['100','200'], 'action_taken':['1','3']})
        b = pd.DataFrame({'loan_amount':['300','400'], 'property_value':['500','600'], 'action_taken':['1','3']})
        codec = union_codec([metadata(a),metadata(b)])
        self.assertEqual(set(codec.cols), {'income','loan_amount','property_value'})
        local, indices = projection(codec,a.columns.drop('action_taken'))
        self.assertEqual(local.encode(a).shape,(2,len(indices)))
        g,_ = networks(codec.width,2,16)
        output = g(torch.randn(3,66))
        output[:,indices].sum().backward()
        unseen = np.ones(codec.width,dtype=bool)
        unseen[indices] = False
        self.assertTrue(torch.equal(g[4].weight.grad[unseen],torch.zeros_like(g[4].weight.grad[unseen])))
        self.assertGreater(g[0].weight.grad.abs().sum().item(),0)

    def test_owner_normalization(self):
        states = [{'0.bias':np.array([v],dtype='float32'), '4.bias':np.array([v,v,v],dtype='float32'),
                   '4.weight':np.full((3,2),v,dtype='float32')} for v in (2,10)]
        result = aggregate_generator(states,[1,3],[[1,1,0],[0,1,1]])
        np.testing.assert_allclose(result['0.bias'],[8])
        np.testing.assert_allclose(result['4.bias'],[2,8,10])
        np.testing.assert_allclose(result['4.weight'],[[2,2],[8,8],[10,10]])
        with self.assertRaises(ValueError):
            aggregate_generator(states,[1,3],[[1,1,0],[0,1,0]])

    def test_schema_union_and_overlap(self):
        columns = ['income','loan_amount','applicant_sex','interest_rate','property_value','action_taken']
        schemas = default_schemas(columns)
        self.assertEqual(set().union(*map(set,schemas)),set(columns)-{'action_taken'})
        self.assertTrue(all(len(s)<len(columns)-1 for s in schemas))
        self.assertTrue(all({'income','loan_amount'}<=set(s) for s in schemas))


if __name__ == '__main__':
    unittest.main()
