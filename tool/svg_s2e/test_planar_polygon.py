
"""Synthetic checks for shared polygon junctions and the pre-export pen pass."""
import unittest
import numpy as np
from planar_fit import Segment
from planar_graph import Edge, Graph, Ring
import planar_polygon as polygon


def arm(a, b):
    pts = np.array([a, b], dtype=float)
    return Edge(1, 2, pts.copy(), True, True, 3.,
                [Segment(pts[0].copy(), pts[1].copy())])


def ray(n, h):
    return polygon._Observation(np.asarray(n, float), h, 0., 24., 3.)


def plus():
    arms = [arm((32., 32.), q) for q in [(4,32), (32,4), (60,32), (32,60)]]
    rings = [Ring(i+1, [-i-1, (i+1)%4+1], 90.) for i in range(4)]
    return Graph(arms, rings, {12: [1, 2, 3, 4]})


class Geometry(unittest.TestCase):
    def test_channel_with_crossing_and_asymmetric_colors(self):
        colors = np.array([[0,0,0], [224,145,60], [53,88,202]])
        y = np.indices((128,128))[0] + .5
        visible = 1. - np.clip(2. - abs(y-50.), 0, 1)
        body = np.where((y < 50.)[:,:,None], colors[2], colors[1])
        rgb = np.rint(body * visible[:,:,None]).astype(np.uint8)
        rgb[:,40:43] = 0
        edge = arm((14.,49.4), (110.,50.4))
        obs = polygon._measure(edge.segments[0], edge, rgb, colors, 1.)
        self.assertIsNotNone(obs)
        self.assertLess(abs(obs.signed(np.array([96.,50.]))), .015)
        self.assertLess(abs(obs.width-3.), .02)
        colors[1] = 0
        self.assertIsNone(polygon._measure(edge.segments[0],edge,rgb,colors,1.))

    def test_true_shared_crossing_is_not_an_occlusion(self):
        graph = plus()
        obs = {(i,0): ray([0,1] if i%2 else [1,0],32.) for i in range(1,5)}
        self.assertEqual(polygon._recover(graph, np.zeros((64,64,3),np.uint8), 1., obs), [])
        self.assertEqual(len(graph.edges),4)

    def test_corner_split_preserves_opposite_traversals(self):
        graph = plus()
        points = [np.array(x, float) for x in [(30,33),(32,31),(29,30)]]
        self.assertTrue(polygon._split(graph, 12, [1,2,3,4], *points, 3.))
        self.assertEqual([r.refs for r in graph.rings], [[-1,5,2],[-2,3],[-3,-5,4],[-4,1]])
        self.assertEqual((graph.edge(5).right,graph.edge(-5).left), (1,3))
        self.assertEqual(len(graph.nodes),2)
        for positive, negative in zip(graph.edge(5).oriented(5),
                                      graph.edge(5).oriented(-5)[::-1]):
            np.testing.assert_array_equal(positive.start, negative.end)
            np.testing.assert_array_equal(positive.end, negative.start)

    def test_degenerate_faces_cannot_be_split(self):
        graph = plus()
        graph.rings[2].face = graph.rings[0].face
        before = [r.refs.copy() for r in graph.rings]
        q = np.array([32.,32.])
        self.assertFalse(polygon._split(graph,12,[1,2,3,4],q,q,q,3.))
        self.assertEqual([r.refs for r in graph.rings], before)
        self.assertEqual(len(graph.edges), 4)

    def test_intersection_stays_on_circle_and_rejects_tangency(self):
        p = 10. * np.array([np.cos(.01), np.sin(.01)])
        arc = Segment(p, np.array([0.,10.]), arc=(10.,10.,0,0,1))
        q = polygon._circle_join([arc], [ray([0.,1.],0.)],p,1.)
        np.testing.assert_allclose(q, [10.,0.], atol=1e-6)
        self.assertIsNone(polygon._circle_join([arc], [ray([1.,0.],10.)],p,1.))



class PenTests(unittest.TestCase):
    def setUp(self):
        self.path = 'M 36 94 L 64 18 L 92 94'
        self.points = np.array([[36.,94.], [64.,18.], [92.,94.]])
        self.report = {'dominant': True, 'consensus': 4.}

    def picture(self, miter):
        mask = polygon._tile(self.points, 4., (0,0,128,128), False, miter)
        return np.repeat(np.rint(255*(1.-mask)).astype(np.uint8)[:,:,None], 3, axis=2)

    def test_only_visible_tip_changes_the_join(self):
        runs = [(self.path, 4., False)]
        for miter in (True, False):
            with self.subTest(miter=miter):
                self.assertEqual(polygon.polygon_pens(runs, self.picture(miter), 1.,
                                                      self.report), [(4., miter)])

    def test_nearby_stroke_can_obscure_the_tip(self):
        runs = [(self.path, 4., False), ('M 56 15 L 72 15', 9., False)]
        result = polygon.polygon_pens(runs, self.picture(True), 1., self.report)
        self.assertEqual(result, [(4., False),(9., False)])

    def test_preserve_butt_cap_curved_pen_and_fixed_width(self):
        runs = [('M 12 10 L 90 10', 4.09, False),
                ('M 12 20 L 90 20', 4.09, True),
                ('M 12 30 C 16 30 50 20 98 28', 4.11, False),
                ('M 12 40 A 20 20 0 0 0 52 40', 4.11, False)]
        expected = [(4.,False), (4.09,False), (4.11,False), (4.11,False)]
        self.assertEqual(polygon.polygon_pens(runs, self.picture(False), 1., self.report),
                         expected)
        self.assertEqual(polygon.polygon_pens(runs, None, 1., None),
                         [(w,False) for _,w,_ in runs])

    def test_unsupported_commands_keep_original_pens(self):
        runs = [(self.path, 4.09, False), ('M 11 20 Q 15 40 20 30', 2.8, False)]
        self.assertEqual(polygon.polygon_pens(runs, self.picture(True), 1., self.report),
                         [(4.09,False), (2.8,False)])

    def test_grid_alone_cannot_estimate_pixel_phase(self):
        obs = {j: ray([1.,0.] if j % 2 else [0.,1.],10.*j) for j in range(10)}
        self.assertIsNone(polygon._pen_consensus(obs,1.))
        for j in range(5):
            obs[j] = ray([.6,.8],10.*j)
        self.assertEqual(polygon._pen_consensus(obs,1.),3.)


if __name__ == '__main__':
    unittest.main(verbosity=2)
