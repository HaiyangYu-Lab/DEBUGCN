# CIFAR-10 ResNet-18 evaluation

Use the folder and split format in README.md:

```bash
python -m debugcn --benign assets/clean --positive assets/badnet \
  --split assets/split.json --device cpu --output results/badnet
```

The BadNets evaluation uses 240 training, 80 validation and 80 held-out test
models per class. Seed 42, 20 epochs, final checkpoint. Higher positive
probability indicates a suspected backdoor. The validation F1 cutoff is
frozen before test scoring. Chance AUROC is .5.

Validation AUROC was 0.99719. At the validation-selected cutoff of
0.463213 (rounded), the detector identified all 80 BadNets models and
flagged 2 of 80 benign models. Test AUROC was **0.99578** and F1 was
**0.98765**. The true-positive rate was 100% and the false-positive rate
was 2.5%. All 800 checkpoints had distinct graph inputs.

The earlier GBD implementation on this split reported test AUROC 0.99516
and F1 0.98765. These runs give similar results on the same population.
They provide no independent estimate for other training recipes or attacks.

This repeats a historical split. The graph configuration was previously
chosen by mean validation AUROC across six conditions. The current run
covers BadNets only. Model ancestry and training recipes are incompletely
documented. Recipe differences could explain separation. Exact replication
requires the private weights and split membership.
