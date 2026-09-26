"""Small hand-checkable cases, independent of the image cache."""
import unittest
import numpy as np
import pandas as pd
import torch
import geoopt

from src.common import seed_all
from src.diagnostics import sampled_delta
from src.experiment import select_runs, specifications
from src.features import assign_splits
from src.geometry import GeometryHead, clip_tangent
from src.metrics import Taxonomy, classification_metrics, exact_neighbors, radius_depth_correlation, retrieval_metrics
from src.matched import choose_matched
from src.scratch import ScratchModel


def toy_taxonomy():
    return Taxonomy(dict(status="verified",human_verified=True,source=dict(citation="Synthetic unit test only",url="test://fixture",location="fixture"),
        root="root",nodes=[dict(id="root",parent=None),dict(id="coarse",parent="root"),
            dict(id="p",parent="coarse"),dict(id="q",parent="coarse"),
            dict(id="a",parent="p"),dict(id="b",parent="p"),dict(id="c",parent="q")],
        class_to_leaf=dict(a="a",b="b",c="c")),["a","b","c"])


class CoreTests(unittest.TestCase):
    def test_clipping(self):
        x = torch.tensor([[0.,0.],[3.,4.],[.1,.2]])
        z, fraction = clip_tangent(x)
        self.assertTrue(torch.all(z.norm(dim=1) <= 1.000001))
        self.assertAlmostEqual(float(fraction),1/3,places=6)
        self.assertTrue(torch.isfinite(z).all())

    def test_geometry_gradients_and_limit(self):
        seed_all(0)
        for learned in [False,True]:
            head = GeometryHead(8,4,3,"hyperbolic",learnable=learned)
            x = torch.randn(7,8)
            z,_ = head.embed(x)
            self.assertTrue(torch.all(head.c*z.square().sum(1) < 1))
            distance = -head.similarity(z,z)
            torch.testing.assert_close(distance,distance.T)
            torch.testing.assert_close(distance.diag(),torch.zeros(7),atol=1e-5,rtol=0)
            logits,_ = head(x)
            torch.nn.functional.cross_entropy(logits,torch.arange(7)%3).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()))
        small = GeometryHead(8,4,3,"hyperbolic",curvature=1e-7).double()
        u,v = torch.tensor([[.1,.2,.3,.4]],dtype=torch.float64),torch.tensor([[.3,.2,.1,0.]],dtype=torch.float64)
        dist = -small.similarity(small.expmap(u),small.expmap(v))[0,0]
        # geoopt's origin convention approaches 2*Euclidean tangent distance.
        self.assertAlmostEqual(float(dist),2*float((u-v).norm()),places=5)

    def test_matched_initialization(self):
        seed_all(2)
        a = GeometryHead(8,4,3,"euclidean")
        seed_all(2)
        b = GeometryHead(8,4,3,"hyperbolic")
        torch.testing.assert_close(a.projection.weight,b.projection.weight)
        torch.testing.assert_close(a.prototypes,b.prototypes)

    def test_pairwise_matches_geoopt_values_and_gradients(self):
        for c in [.1,.3,1.,3.,9.]:
            seed_all(0)
            head = GeometryHead(8,4,3,"hyperbolic",curvature=c,learnable=True).double()
            x,_ = head.embed(torch.randn(7,8,dtype=torch.float64))
            p = head.prototype_points()
            actual = -head.similarity(x,p)
            expected = geoopt.manifolds.stereographic.math.dist(x[:,None],p[None],k=-head.c)
            torch.testing.assert_close(actual,expected,rtol=1e-7,atol=1e-7)
            params = [head.projection.weight,head.prototypes,head.raw_c]
            a = torch.autograd.grad(actual.sum(),params,retain_graph=True)
            b = torch.autograd.grad(expected.sum(),params)
            for aa,bb in zip(a,b):
                torch.testing.assert_close(aa,bb,rtol=1e-6,atol=1e-6)

    def test_taxonomy_metrics(self):
        tax = toy_taxonomy()
        self.assertEqual(tax.distances[0,1],2)
        self.assertEqual(tax.distances[0,2],4)
        m = classification_metrics([0],[1],tax)
        self.assertEqual(m["top1"],0)
        self.assertAlmostEqual(m["hierarchical_f1"],2/3)
        self.assertEqual(m["level_2_accuracy"],1)
        self.assertEqual(radius_depth_correlation([1,2,3],tax)[1],"undefined_constant_leaf_depth")

    def test_recall_is_not_hit(self):
        m = retrieval_metrics([0],[0,0,1],[[0,2]],ks=[1,2],taxonomy=toy_taxonomy())
        self.assertEqual(m["recall@1"],.5)
        self.assertEqual(m["hit@1"],1.)

    def test_unverified_taxonomy_rejected(self):
        with self.assertRaisesRegex(ValueError,"human"):
            Taxonomy(dict(status="unverified",human_verified=False),["a"])

    def test_published_taxonomy_is_complete_but_provisional(self):
        import json
        from pathlib import Path
        document = json.loads(Path("configs/nwpu_taxonomy.json").read_text())
        classes = sorted(document["class_to_leaf"])
        self.assertEqual(len(classes),45)
        with self.assertRaisesRegex(ValueError,"verification"):
            Taxonomy(document,classes)
        taxonomy = Taxonomy(document,classes,allow_provisional=True)
        self.assertEqual({len(path) for path in taxonomy.paths},{2})

    def test_retrieval_ties_and_perfect_classification(self):
        head = GeometryHead(2,2,3,"euclidean")
        q = torch.tensor([[1.,0.]])
        g = torch.tensor([[1.,0.],[1.,0.],[0.,1.],[1.,0.]])
        np.testing.assert_array_equal(exact_neighbors(head,q,g,3,1,1),[[0,1,3]])
        m = classification_metrics([0,1,2],[0,1,2],toy_taxonomy())
        self.assertEqual(m["hierarchical_f1"],1.)
        self.assertEqual(m["tree_distance"],0.)

    def test_chunked_retrieval(self):
        seed_all(1)
        for geometry in ["euclidean","hyperbolic"]:
            head = GeometryHead(8,4,3,geometry)
            q,_ = head.embed(torch.randn(5,8))
            g,_ = head.embed(torch.randn(13,8))
            truth = head.similarity(q,g).argsort(dim=1,descending=True,stable=True)[:,:4].detach().numpy()
            np.testing.assert_array_equal(exact_neighbors(head,q,g,4,2,3),truth)

    def test_nested_splits(self):
        frame = pd.DataFrame(dict(label=np.repeat([0,1],100),path=[str(i) for i in range(200)]))
        a,b = assign_splits(frame,2026,50),assign_splits(frame,2026,50)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.quick.sum(),100)
        self.assertEqual(a[a.quick].groupby("split").size().to_dict(),dict(train=60,val=20,test=20))

    def test_quadruples(self):
        # Four points on a line have delta=0.
        # sampled_delta normalizes inputs, so use a two-point metric with duplicates.
        x = np.array([[1.,0.],[1.,0.],[-1.,0.],[-1.,0.]])
        frame = sampled_delta(x,20,0)
        self.assertTrue((frame.normalized_delta == 0).all())
        self.assertTrue(all(len(set(row))==4 for row in frame[list("abcd")].to_numpy()))

    def test_failed_seed_excludes_selection(self):
        rows = [dict(geometry="euclidean",dim=d,curvature=1.,learnable=False,seed=s,status="failed" if d==16 and s==2 else "complete",val_top1=.9 if d==16 else .8)
                for d in [16,32] for s in range(3)]
        _,chosen = select_runs(pd.DataFrame(rows),[0,1,2])
        self.assertEqual(chosen.iloc[0]["dim"],32)

    def test_equal_width_selection_ignores_better_different_width(self):
        sweep = pd.DataFrame([
            dict(geometry="euclidean",dim=32,curvature=1.,learnable=False,success_count=3,val_top1_mean=.7),
            dict(geometry="hyperbolic",dim=16,curvature=.1,learnable=False,success_count=3,val_top1_mean=.9),
            dict(geometry="hyperbolic",dim=32,curvature=.1,learnable=False,success_count=3,val_top1_mean=.8),
            dict(geometry="hyperbolic",dim=32,curvature=1.,learnable=False,success_count=3,val_top1_mean=.75)])
        chosen = choose_matched(sweep.iloc[:2],sweep,3)
        self.assertEqual(chosen.dim.tolist(),[32,32])
        self.assertEqual(chosen.iloc[1].curvature,.1)

    def test_scratch_heads_are_matched_and_differentiable(self):
        states=[]
        for geometry in ["cosine","flat","hyperbolic"]:
            seed_all(7); model=ScratchModel(geometry); x=torch.randn(2,3,64,64)
            logits,clip=model(x); self.assertEqual(tuple(logits.shape),(2,45)); self.assertTrue(torch.isfinite(logits).all())
            torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
            states.append((model.encoder.blocks[0].weight.detach().clone(),model.head.projection.weight.detach().clone(),model.head.prototypes.detach().clone()))
        for group in zip(*states):
            torch.testing.assert_close(group[0],group[1]); torch.testing.assert_close(group[0],group[2])


if __name__ == "__main__":
    unittest.main()
