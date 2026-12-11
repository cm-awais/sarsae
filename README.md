# Adapt or Sparsify? Foundation Models for Imbalanced SAR Ship Classification

<p align="center">
  <b><a href="https://github.com/cm-awais/sarsae">arXiv (coming soon)</a></b> |
  <b><a href="https://github.com/cm-awais/sarsae">WACVW Paper (coming soon)</a></b> |
  <b><a href="https://github.com/cm-awais/sarsae">Code</a></b>
</p>

**<a href="https://scholar.google.com/citations?user=6tT70cEAAAAJ&hl=en">Ch Muhammad Awais</a>, <a href="https://scholar.google.com/citations?user=-BYEhCwAAAAJ&hl=en">Marco Reggiannini</a>, <a href="https://scholar.google.com/citations?user=C2hZrI4AAAAJ&hl=en">Davide Moroni</a>**
MaCVi Workshop at the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2027

**TL;DR:** Sparse features hurt foundation models on imbalanced SAR ship data unless added after adaptation, where, with a reweighted loss, they modestly improve rare-class recall.

<!-- ![Study design](method.png) -->
<!-- <img src="method.png" width="600">  -->

<p align="center"><img src="method.png" width="600"></p>

## Abstract

In Synthetic Aperture Radar ship classification, rare ship types are both underrepresented and difficult to discriminate, as small, low-resolution targets provide few distinctive features. Sparse representations, which encode each image with a small number of active features, are a plausible means of isolating such features, but their effect on foundation models under class imbalance has received little attention. Objective of this work is to evaluate all the possible combinations of low-rank adaptation techniques, sparse autoencoders and class-weighted loss on eight foundation models and two benchmark datasets. Our results show that the beneficial effect of sparsity varies depending on the training order in the processing pipeline: when applied to frozen features or trained jointly with adaptation, sparsity lowers macro-F1. When applied after adaptation and combined with a reweighted classifier, it gives the highest macro-F1 and balanced accuracy on OpenSARShip (0.489 and 0.503, against 0.425 and 0.481 for a reweighted classifier on frozen features), although its tail recall (0.308) remains below that of the frozen reweighted classifier (0.349). On top of adaptation and reweighting, the sparse autoencoder raises OpenSARShip tail recall by 0.054 in all six ViT-B models. Latent allocation analysis reveals that staged sparse autoencoders assign rare classes only 0.48 to 0.79 of an equal share of latents, which may explain why sparsity benefits the tail only when combined with reweighting. These findings indicate that foundation models should be adapted before sparsification, and motivate class-aware sparsity for rare-class recognition.


## Key findings

1. **Sparsity on frozen features hurts.** TopK SAEs on frozen embeddings lower macro-F1 in every model, on both datasets.
2. **Adapt first, then sparsify.** After LoRA, the same SAE no longer lowers macro-F1; with class-weighted loss it raises OpenSARShip tail recall in all six ViT-B models.
3. **Joint training collapses.** Training LoRA and the SAE together with learned loss weights leaves only 1 to 2% of the latents active and performs worse than staged training.
4. **SAEs under-allocate rare classes.** In every staged SAE, the tail classes own fewer latents than an equal share.
5. **Adaptation closes the domain gap.** On FUSAR-Ship, LoRA mainly helps models pretrained on natural images; reweighting trades precision for tail recall.

## Study design

Three factors, ten configurations (odd: cross-entropy, even: class-weighted cross-entropy):

| Config | LoRA | SAE | Training |
|---|---|---|---|
| c01 / c02 | | | head on frozen embeddings |
| c03 / c04 | | yes | staged: SAE, then head |
| c05 / c06 | yes | | end to end |
| c07 / c08 | yes | yes | staged: LoRA, then SAE, then head |
| c09 / c10 | yes | yes | joint, learned loss weights |

**Models:** SAR-JEPA, SARATR-X (SAR); DOFA (multi-sensor); DINOv2, CLIP, DINOv3-B (natural images); DINOv3-L web and satellite (domain probe).
**Datasets:** OpenSARShip and FUSAR-Ship, four classes each (two frequent, two rare).
**Runs:** 10 configurations × 8 models × 2 datasets × 3 seeds = 480 runs (about 30 A100 GPU-hours).

## Main results

Mean over the six ViT-B models and three seeds (macro-F1, tail recall, balanced accuracy):

| Config | OpenSARShip F1 | Tail | BAcc | FUSAR-Ship F1 | Tail | BAcc |
|---|---|---|---|---|---|---|
| c01 Frozen, CE | .442 | .189 | .428 | .688 | .722 | .685 |
| c02 Frozen, WCE | .425 | .349 | .481 | .680 | .758 | .699 |
| c03 Frozen+SAE, CE | .335 | .079 | .323 | .534 | .437 | .521 |
| c04 Frozen+SAE, WCE | .354 | .468 | .500 | .573 | .743 | .653 |
| c05 LoRA, CE | .474 | .208 | .454 | .738 | .771 | .724 |
| c06 LoRA, WCE | .483 | .255 | .476 | .736 | .794 | .737 |
| c07 LoRA+SAE, CE | .465 | .165 | .435 | **.741** | .748 | .715 |
| c08 LoRA+SAE, WCE | **.489** | .308 | **.503** | .738 | **.799** | **.744** |
| c09 Joint, CE | .439 | .175 | .428 | .708 | .765 | .704 |
| c10 Joint, WCE | .389 | .250 | .404 | .707 | .797 | .713 |

The margin of staged LoRA + SAE over LoRA alone is within seed noise; the paper reports per-model results and factor effects.

## Code

| File | Purpose |
|---|---|
| `env.sh`, `config.py` | Paths, environment variables and dataset definitions |
| `sar_utils.py` | Data loading and 224×224 image cache |
| `fm_registry.py` | Loading and input adaptation for the eight foundation models |
| `embeddings.py` | Frozen embedding extraction |
| `frozen.py` | Heads on frozen embeddings (c01, c02) |
| `sae_staged.py` | Staged SAEs and heads (c03, c04, c07, c08) |
| `gpu_train.py`, `worker.py` | LoRA and joint training (c05, c06, c09, c10) on multiple GPUs |
| `analysis.py` | Result tables, factor effects, Wilcoxon tests with Holm correction |
| `latent_alloc.py` | Latent allocation analysis |
| `xai.py` | Grad-CAM and SAE latent maps |
| `make_report.py`, `status.py` | Excel report and progress overview |
| `*.sbatch` | SLURM job scripts for each step |

### Setup

Python 3.11, PyTorch 2.7.1 (CUDA 11.8), PEFT 0.13.2, timm 1.0.20 or newer.

```bash
conda create -n sarsae python=3.11
conda activate sarsae
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
pip install peft==0.13.2 "timm>=1.0.20" scikit-learn pandas openpyxl
```

Set the data and working directories in `env.sh`, then:

```bash
source env.sh
```

### Reproducing the paper

Run the steps in order (SLURM):

```bash
sbatch embeddings.sbatch     # frozen embeddings for all models and datasets
sbatch frozen.sbatch         # c01, c02
sbatch train.sbatch          # c05, c06, c09, c10 (LoRA and joint)
sbatch sae_staged.sbatch     # c03, c04, c07, c08 (needs c05/c06 first)
python analysis.py           # tables and factor effects
sbatch latent_alloc.sbatch   # latent allocation (Table 6)
sbatch xai.sbatch            # Grad-CAM maps (Fig. 2)
```

## Notes

- SARATR-X was pretrained on a collection that includes OpenSARShip images, so its OpenSARShip results are not fully held out.
- Some model weights must be downloaded separately (e.g. the SAR-JEPA checkpoint); see `fm_registry.py`.

## Citation

```bibtex
@inproceedings{awais2027adapt,
  title     = {Adapt or Sparsify? Foundation Models for Imbalanced {SAR} Ship Classification},
  author    = {Awais, Ch Muhammad and Reggiannini, Marco and Moroni, Davide},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision Workshops (WACVW)},
  year      = {2027}
}
```
