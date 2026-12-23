"""python -m unittest discover -s tests -v"""
import json
import unittest
import tempfile
from pathlib import Path
import numpy as np
from model import DigitMLP, Adam, PARAM_COUNT, softmax, sparse_cross_entropy, evaluate
from mnist_data import normalize, load_mnist
from train import test_samples, ARTIFACTS

class ModelTests(unittest.TestCase):
    def test_params_softmax(self):
        model = DigitMLP()
        p = model.predict_proba(np.ones((7, 784), dtype=np.float32))
        self.assertEqual(p.shape,(7,10))
        self.assertEqual(sum(w.size for w in model.params.values()), PARAM_COUNT)
        self.assertEqual(PARAM_COUNT,109386)
        np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-6)
        self.assertTrue(np.all(p >= 0))

    def test_stable_loss(self):
        z=np.array([[1000,999],[-1000,1000]], dtype=np.float32)
        self.assertTrue(np.isfinite(sparse_cross_entropy(z,np.array([0,1]))))
        np.testing.assert_allclose(softmax(z).sum(axis=1),1.0,atol=1e-6)

    def test_optimizer_decreases_loss(self):
        rng=np.random.default_rng(1)
        x=rng.random((64,784),dtype=np.float32)
        y=rng.integers(0,10,size=64)
        model=DigitMLP()
        opt=Adam(model.params)
        before=sparse_cross_entropy(model.forward(x)[2],y)
        for _ in range(35): model.train_batch(x,y,opt)
        after=sparse_cross_entropy(model.forward(x)[2],y)
        self.assertLess(after,before)

    def test_normalize(self):
        x=np.zeros((2,28,28),np.uint8);x[0,0,0]=255;x[1,0,0]=128
        out=normalize(x)
        self.assertEqual(out.shape,(2,784))
        self.assertEqual(out.dtype,np.float32)
        self.assertAlmostEqual(float(out[1,0]),128/255,places=6)
        self.assertEqual(float(out[0,0]),1.0)

    def test_save_reload(self):
        m=DigitMLP();x=np.zeros((1,784),np.float32)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"model.npz";m.save(path)
            np.testing.assert_array_equal(m.predict_proba(x),DigitMLP.load(path).predict_proba(x))

    def test_real_mnist_checkpoint(self):
        x,y,xt,yt=load_mnist()
        self.assertEqual((x.shape,y.shape,xt.shape,yt.shape),((60000,784),(60000,),(10000,784),(10000,)))
        model=DigitMLP.load(ARTIFACTS/"model.npz")
        report=json.loads((ARTIFACTS/"report.json").read_text(encoding="utf-8"))
        actual=evaluate(model,xt,yt)
        self.assertEqual(len(report["history"]),5)
        self.assertAlmostEqual(actual["accuracy"],report["test"]["accuracy"],places=5)
        self.assertAlmostEqual(actual["loss"],report["test"]["loss"],places=5)
        self.assertEqual(sum(map(sum,actual["confusion"])),10000)
        samples=test_samples(model,xt,yt,np.array([0,1,2,3,4]))
        self.assertEqual(len(samples),5)
        self.assertEqual(len({s["index"] for s in samples}),5)

if __name__=="__main__": unittest.main()
