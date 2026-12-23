# DeBUGCN: detecting backdoors in CNNs

Train and evaluate a graph classifier on labeled CIFAR-10 ResNet-18
checkpoints. The fixed FC+2D / GCN_5 configuration combines the final
classifier and first convolution. It requires no images or trigger examples.

## Install and test

Use a fresh Python 3.11 environment on Linux. From the repository root:

```bash
conda create -n debugcn python=3.11 -y
conda activate debugcn
python -m pip install -r requirements.list.txt
# Alternative in the active environment: poetry install --no-root
python -m debugcn --help
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
```

## Data and command

Use trusted raw state dictionaries from `torchvision.models.resnet18` with
ten outputs and the default stem. The required tensors are `fc.weight`
(10×512) and `conv1.weight` (64×3×7×7). Put benign models in `assets/clean/`
and backdoored models in `assets/positive/`. Name each file `<id>.pth`.
IDs are local to the folder. For example, with distinct `0.pth`, `1.pth`
and `2.pth` in each folder, create `assets/split.json`:

```json
{
  "train":      [{"label":0,"id":0},{"label":1,"id":0}],
  "validation": [{"label":0,"id":1},{"label":1,"id":1}],
  "test":       [{"label":0,"id":2},{"label":1,"id":2}]
}
```

```bash
python -m debugcn --benign assets/clean --positive assets/positive \
  --split assets/split.json --output results/example
```

This tiny example illustrates the format. For meaningful evaluation use
larger splits, group related checkpoints together and match training recipes
across labels. Repeated graph inputs are rejected. See [results](RESULTS.md)
and `docs/index.rst` for the evaluation design and output format.

## Provenance

Vartak, Hossain and Oates, [DeBUGCN — Detecting Backdoors in CNNs Using Graph
Convolutional Networks](https://arxiv.org/abs/2502.18592), sections 5.1 and
5.5, tables 2 and 4, figure 8. This independent PyTorch implementation
follows a GBD adaptation. The plane ordering for multichannel convolutions
is an implementation choice without author confirmation. The scope excludes
other graph variants and architectures. The maintainer authorized publication of this independent adaptation. No author implementation or explicit upstream code license was established during the review. No upstream license or additional licensing grant is asserted.
