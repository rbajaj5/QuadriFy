"""Small CPU tests for the exact v1 model and task. No training runs required."""
import unittest
from train import definitions
from audit import params


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = definitions()
        cls.torch = cls.env["torch"]
        cls.torch.set_num_threads(1)

    def model(self, method):
        return self.env["BracketLM"](72, 256, 4, 2, method, 0.1).eval()

    def test_protocol(self):
        e = self.env
        self.assertEqual([e[k] for k in ("TRAIN_DEPTH","TEST_DEPTH","N_TRAIN","N_VAL","N_TEST",
                         "V_BRACKETS","BATCH_SIZE","N_EPOCHS","N_LAYERS","N_HEADS","DROPOUT","LR")],
                         [5,10,8000,1000,2000,35,64,20,2,4,0.1,3e-4])
        for d in [5, 10]:
            x,y = e["make_dataset"](40,d,"cross_serial")
            self.assertEqual(x.shape,(40,2*d+1))
            self.assertTrue((x[:,0]==70).all())
            self.assertTrue((y[:,:d]==-100).all() and (y[:,-1]==-100).all())
            self.assertTrue((y[:,d:2*d]==x[:,1:d+1]+35).all())
            self.assertTrue((y[:,d:2*d]==x[:,d+1:]).all())

    def test_causal_at_fixed_length(self):
        # Changing current/future answers cannot change the first closing prediction.
        t = self.torch
        x,_ = self.env["make_dataset"](2,10,"cross_serial")
        altered=x.clone()
        altered[:,11:]= (x[:,11:]-35+1)%35+35
        with t.no_grad():
            for method in ("alibi","quadrify","rope"):
                model=self.model(method)
                t.testing.assert_close(model(x)[:,:11], model(altered)[:,:11])

    def test_extra_positions(self):
        m = self.model("rope")
        self.assertEqual(m.nparams(), params(256,72,True))
        self.assertEqual(tuple(m.pos.weight.shape), (512,256))
        x,y = self.env["make_dataset"](4,5,"cross_serial")
        self.env["F"].cross_entropy(m(x).flatten(0,1),y.flatten(),ignore_index=-100).backward()
        grad = m.pos.weight.grad
        self.assertGreater(grad[:10].abs().sum().item(),0)
        self.assertEqual(grad[10:].abs().sum().item(),0)
        m.pos=None
        self.assertEqual(m.nparams(), self.model("alibi").nparams())
        self.assertTrue(all(b.attn.rope is not None for b in m.blocks))

    def test_length_normalization(self):
        bias = self.env["poly_bias"]
        for p, ratio in [(1,1.), (2,0.5)]:
            small, large = (bias(length,4,p,"cpu") for length in [11,21])
            self.torch.testing.assert_close(large[:,:11,:11],ratio*small)


if __name__ == "__main__":
    unittest.main()
