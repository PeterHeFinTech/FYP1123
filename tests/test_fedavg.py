import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedavg_gan import average, merge_codec, metadata, networks
import torch


class FederationTests(unittest.TestCase):
    def test_spectral_state_aggregation(self):
        _, model = networks(10, 3, 32, True)
        first = {key: value.detach().numpy().copy() for key, value in model.state_dict().items()}
        second = {key: value.copy() for key, value in first.items()}
        for key in second:
            if key.endswith(("._u", "._v")):
                second[key] *= -1
        result = average([first, second], [.5, .5])
        for key in first:
            if key.endswith(("._u", "._v")):
                np.testing.assert_array_equal(result[key], first[key])
        model.load_state_dict({key: torch.from_numpy(value) for key,value in result.items()})
        loss = model(torch.randn(8, 13)).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_weighted_updates(self):
        states = [{"w": np.array([2., 4.])}, {"w": np.array([10., 8.])}]
        np.testing.assert_allclose(average(states, [.25, .75])["w"], [8., 7.])

    def test_disjoint_vocabularies_and_missing_numeric(self):
        a = pd.DataFrame({"income": ["10","NA"], "loan_term": ["180","Exempt"], "action_taken":["1","1"]})
        b = pd.DataFrame({"income": ["30","50"], "loan_term": ["360","360"], "action_taken":["3","3"]})
        codec = merge_codec([metadata(a),metadata(b)])
        self.assertEqual(codec.decode(codec.encode(a).numpy()).loan_term.tolist(), ["180","Exempt"])
        self.assertEqual(codec.decode(codec.encode(b).numpy()).loan_term.tolist(), ["360","360"])
        expected = np.log1p([10.,30.,50.]).mean()
        self.assertAlmostEqual(codec.spec[0][3],expected)
        self.assertEqual(codec.decode(codec.encode(a).numpy()).income.iloc[1],"NA")


if __name__ == "__main__":
    unittest.main()
