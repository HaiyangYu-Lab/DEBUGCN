import unittest

import torch
from debugcn import Detector, bipartite, fc_features, grid, parse, threshold


class TestGraphs(unittest.TestCase):
    def test_signed_edges(self):
        w = torch.tensor([[[1.,-2.],[3.,4.]]])
        x = torch.arange(1.,5.).reshape(1,4,1)
        self.assertEqual(bipartite(x,w).flatten().tolist(),[15.,10.,-3.,11.])
        self.assertEqual(fc_features(w)[0,2].tolist(),[1.,1.,-.5,-2.,1.])

    def test_grid_and_gradient(self):
        adj = torch.zeros(147,147)
        for i in range(147):
            plane,offset = divmod(i,49)
            row,col = divmod(offset,7)
            if row:
                adj[i,i-7] = 1
            if col:
                adj[i,i-1] = 1
            if plane and offset==24:
                adj[i,i-49] = 1
        adj = adj+adj.T
        x = torch.randn(2,147,4,requires_grad=True)
        y = grid(x)
        torch.testing.assert_close(y,adj@x)
        g = torch.randn_like(y)
        y.backward(g)
        torch.testing.assert_close(x.grad,adj@g)

    def test_dual_branch(self):
        net = Detector()
        logits = net(torch.rand(2,10,512)*.01,torch.rand(2,64,3,7,7))
        self.assertEqual(logits.shape,(2,2))
        logits.sum().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in net.parameters()))

    def test_validation(self):
        self.assertEqual(threshold([0,1,1,0],[.1,.4,.7,.2]),.4)
        args = parse('--benign b --positive p --split s --output o'.split())
        self.assertEqual(args.device,'cpu')
