DeBUGCN usage
=============

Prepare the files described in README.md. From the repository root::

   python -m debugcn --benign assets/clean --positive assets/positive --split assets/split.json --output results/example

Use a new output directory. CPU is the default; ``--device cuda`` is
optional. Split rows may include ``sha256`` from ``debugcn.fingerprint``
to verify tensor content. The fingerprint covers sorted names, shapes,
dtypes and contiguous tensor bytes. Keep reports and learned weights private.

The final linear layer is a signed bidirectional bipartite graph. Its 522
nodes each carry a constant, an output indicator and the mean, minimum and
maximum of incident weights. The first convolution supplies 9,408 scalar
nodes. Each 7 by 7 plane uses four-neighbour edges. Consecutive planes in
output-major, input-minor order link their centres in both directions.

Each branch applies three 64-channel layers with separate linear maps for
the node and the sum of incoming messages, followed by ReLU. Concatenate
mean pools for a two-class linear classifier. Train with cross-entropy,
Adam at .001, batches of 24 and a learning rate multiplier of .7 every
two epochs. Use epoch 20 and seed 42. The positive softmax probability
is the score. Choose the smallest validation threshold maximizing positive
F1, then flag test scores at or above that threshold.

``detector.pt`` and ``validation.json`` record the frozen decision before
test checkpoints are loaded. ``report.json`` contains split fingerprints,
test scores in split order, AUROC, F1 and a confusion matrix with true
labels in rows and predictions in columns, benign first.
