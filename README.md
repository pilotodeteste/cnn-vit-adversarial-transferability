# CNN-to-ViT Adversarial Transferability

Reproduction of Zhang et al., *Why Does Little Robustness Help? A Further Step Towards Understanding Adversarial
Transferability* (IEEE S&P 2024) on CIFAR-10, extended to transfer between convolutional networks (CNNs) and vision
transformers (ViTs).

The paper explains transfer-based attacks with two surrogate properties: **model smoothness** (top eigenvalue of the
input Hessian) and **gradient similarity** (cosine between surrogate and target input gradients). We retrain its 24
ResNet-18 surrogates, check how well the published numbers reproduce, and test whether the two-factor model still
explains transfer when the surrogate and the target belong to different architecture families.

> Course project for *Deep Learning* (CIn/UFPE, 2026). The progress reports are written in Portuguese;
> an English paper version is in preparation.

## Contents

- [Key results](#key-results)
- [Repository layout](#repository-layout)
- [Data and artifacts](#data-and-artifacts)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Auditing](#auditing)
- [Base code and patches](#base-code-and-patches)
- [Citation](#citation)
- [License](#license)

## Key results

All attacks are untargeted PGD L∞ (20 steps of 2/255, ε ∈ {4, 8, 16}/255) on the CIFAR-10 test set and on 5,000
ImageNet validation images (Draft 4 rows). Every hypothesis was
tested with a decision rule fixed in the code **before** the corresponding run (see `docs/problems_and_decisions.md`).

| Question | Result | Verdict |
|---|---|---|
| Does the paper reproduce? (24 surrogates × 4 CNN targets) | mean absolute error 4.39 p.p. against the published ASR (3.26 p.p. without ResNet-50); clean accuracy within 0.72 p.p. | reproduced |
| H1, CNN → transformer: do smoothness and similarity still explain transfer? | median R² 0.871 (minimum 0.717) over 9 target × ε cells | supported |
| H1, ViT → CNN: same question with 9 ViT-S/4 surrogates added (33 in total) | median R² 0.897 (minimum 0.773); adding the model family gains +0.071 | supported |
| H2: does the recipe of a ViT surrogate (SAM, MixUp) change transfer as in CNNs? | MixUp lowers similarity and transfer; SAM smooths but does not transfer more | partial |
| Target control: architecture or training recipe? | conditional ASR at ε = 4: ResNet-50 66.8%, ResNet-50 with the transformer recipe 37.7%, ViT 13.3% | mixed (recipe ≈ 54% of the gap) |
| R1: which component of the transformer recipe breaks gradient similarity? (MixUp × RandAugment factorial) | similarity of MixUp surrogates jumps to 0.207 (seed 40; 0.204 ± 0.002 over 3 seeds, R4) only on targets trained with MixUp | MixUp |
| R2: does the low-frequency energy ratio (LFR) predict transfer out of sample? (12 new surrogates) | median out-of-sample R² −1.70, but Spearman 1.0 within the new recipes | refuted (level), holds (ranking) |
| R3: does the factorial give the same answer on a ViT-S/4 target? | without MixUp, r(GS, ASR) = 0.95 and 0.91; with MixUp, the MixUp surrogates have the top similarity and r drops to 0.06 and 0.13 | MixUp |
| R4: does the ResNet-50 factorial replicate over seeds 40, 41, 42? | MixUp causes the anomaly in 3 of 3 seeds; MixUp surrogate similarity 0.204 ± 0.002, r from +0.68 to −0.41 ± 0.03 | robust |
| **ImageNet, 29 pre-trained models at 224 px (Draft 4):** | | |
| I1: does the two-factor model hold? (17 surrogates × 5 targets × 3 ε) | median R² 0.750 (minimum 0.330, Swin-T); adding the surrogate family raises Swin-T to 0.63–0.87 | inconclusive |
| I2: does a MixUp target break gradient similarity? (ResNet-101/152 with and without MixUp) | the GS advantage of non-MixUp surrogates (0.055 vs 0.028) vanishes on MixUp targets; r(GS, ASR) drops from 0.97 to −0.02 | confirmed (4/4) |
| I3: does the LFR rank surrogates? (Swin-T, DeiT-III-S, ConvNeXt-T) | median Spearman 0.85 (smoothness: 0.21); post hoc, the ranking comes only from the separation between surrogate groups (0.06 within groups) | confirmed by the rule, not useful to pick a surrogate |
| I4: does a little robustness help? (Madry lab ResNet-50, L2 ε 0 / 0.1 / 0.5 / 3) | mean ASR at ε = 8: 51.6 / 81.2 / 84.5 / 59.1% | confirmed (inverted U) |

Compute: 69 trained models, 104.7 GPU-hours of training (79.3 for the first 59, almost all on an A100; 25.4 on L4 and
A100 GPUs for the 10 strengthening targets of notebook 20). GPU-hours on different GPUs are not directly comparable. Attacks, smoothness and similarity add a few GPU-hours;
the ImageNet validation trains nothing.

## Repository layout

```
.
├── colab/                   Google Colab pipeline (everything runs there; see below)
│   ├── src/                 single source of truth for the code embedded in the notebooks
│   │   ├── tas_colab.py         training queue, attacks, ASR, smoothness, similarity, regressions
│   │   ├── patch_oficial.py     bug fixes and extensions applied to the base repository
│   │   ├── tas_transformers.py  ViT-S/4, Swin, ConvNeXt and ResNet-50 variants adapted to 32 px
│   │   ├── draft2_analises.py   extra attacks (MI/DI-FGSM), frequency analysis, saliency, H1/H2/control reports
│   │   ├── draft3_analises.py   R1 (factorial) and R2 (LFR out of sample) reports
│   │   ├── imagenet_scale.py    Draft 4: pre-trained 224 px models, attacks, smoothness, similarity, rules I1–I4
│   │   ├── posthoc_draft4.py    post hoc checks of Draft 4 (LFR within groups, bootstrap of I1, permutation test of I2)
│   │   ├── factorial_checks.py  after Draft 5: ViT factorial and extra seeds of the ResNet-50 factorial (rules R3, R4, figure)
│   │   ├── figuras_draft*.py    figures and numbers cited in each report (drafts 1–4)
│   │   ├── figuras_final.py     final figures in the IEEE style (Portuguese report and English IJCNN version)
│   │   ├── relatorio_word.py    Word version of Draft 1
│   │   └── paper_cifar10_asr.csv  ASR published in the paper (reference for the reproduction)
│   ├── build_notebooks.py   regenerates every notebook from src/
│   └── *.ipynb              notebooks 00–21
├── data/                    mirror of the small results (CSV/JSON, 5.8 MB); see below
├── report/                  LaTeX sources and PDFs of the progress reports, figures and tables
├── audit/                   audit script and its last report
├── tools/                   anonymized export for double-blind review
├── literature/              literature search with hyperresearch (queries, script, results) and the verified review
└── docs/                    design log, extension plan, video script and the original one-page proposal (Portuguese)
```

Language: the older modules, the notebooks 00–19 and the design log use Portuguese identifiers and comments (they also
name the Drive folders `runs/`, `results/`, `figuras/`, `advs/`); the newer modules (`imagenet_scale.py`,
`factorial_checks.py`, `audit/audit.py`) and notebooks 17, 18, 20 and 21 are in English. New code is written in English.
Frequent Portuguese terms: *substituto* = surrogate, *alvo* = target, *receita* = training recipe, *suavidade* =
smoothness, *semente* = seed, *figuras* = figures, *relatorio* = report, *numeros* = numbers, *rodar* = run.

## Data and artifacts

| What | Where | Size |
|---|---|---|
| Results (ASR, smoothness, similarity, spectra) and per-model training metadata | `data/` in this repository | 5.8 MB |
| Trained weights of the 69 models, figures, everything above | private Hugging Face dataset [`biboy1/cnn-vit-adversarial-transferability`](https://huggingface.co/datasets/biboy1/cnn-vit-adversarial-transferability) | a few GB |
| SHA-256 of every artifact | `MANIFEST.sha256` (Hugging Face; copy in `data/` once notebook 17 has run) | |

The weights and the manifest are produced by notebook 17, which reads the Drive folder used during the experiments.
Adversarial examples are not versioned by default; notebook 04 regenerates them from the weights.

### `data/results/`

ASR files: one row per (surrogate, ε, mode, target), plus a `WHITE-BOX` row for the attack on the surrogate itself.

| Column | Meaning |
|---|---|
| `asr_paper` | ASR as computed by the base code (over the whole test set) |
| `asr_cond` | ASR over the images the target classifies correctly when clean |
| `asr_def3` | the paper's Definition 3 (both surrogate and target correct when clean, both fooled) |
| `clean_acc`, `gen_s` | target clean accuracy (%) and attack generation time (s) |

| File | Content |
|---|---|
| `asr_cifar10_test_passo2.csv` | main reproduction: 24 surrogates × 4 CNN targets (VGG16, ResNet-50, DenseNet121, InceptionV3) |
| `asr_cifar10_test_passo2_tf.csv` | 24 surrogates × transformer targets (ViT-S/4 with transformer and CNN recipes, Swin, ConvNeXt) and the ResNet-50 control |
| `asr_cifar10_test_passo2_f2.csv` | 10 Phase 2 surrogates (9 ViT-S/4, 1 ResNet-18 with AdamW) × 9 targets |
| `asr_cifar10_test_passo2_d3alvos.csv` | 24 surrogates × the 3 factorial ResNet-50 targets (AdamW, +MixUp, +RandAugment) |
| `asr_cifar10_test_passo2_d6.csv` | 24 surrogates × the 10 notebook 20 targets (ViT-S/4 MixUp only and RandAugment only; ResNet-50 factorial seeds 41 and 42); untargeted only, no WHITE-BOX rows or `gen_s` |
| `asr_cifar10_test_passo2_d3.csv` | 12 Draft 3 surrogates (MixUp 0.1, CutMix 0.9, label smoothing 0.1, Cutout 24; 3 seeds each) × 12 targets |
| `asr_cifar10_test_{mifgsm,difgsm}.csv` | MI-FGSM and DI-FGSM, 34 surrogates × 9 targets |
| `asr_cifar10_test.csv` | first full run with step ε/4, superseded by the 2/255 step of the paper's scripts (decision D4) |
| `asr_cifar10_test_passo2_abl.csv` | ablation: adversarial training without random start (notebook 09) |
| `ms_cifar10_*.csv` | smoothness: top input-Hessian eigenvalue per surrogate (`ms_mean`, `ms_median`, convergence) |
| `gs_cifar10_*.csv` | gradient similarity per surrogate–target pair |
| `gs_bandas_cifar10_test.csv` | gradient similarity restricted to 5 frequency bands |
| `espectros_pert.csv` | radial power spectrum of the perturbations and LFR (energy at radius ≤ 4 and ≤ 8) |
| `qualitativo.{npz,json}` | saliency maps and example perturbations (Draft 2, qualitative analysis) |
| `bench_fase0.json` | per-epoch cost of each architecture and recipe (Phase 0) |
| `*_relatorio.txt` | text output of notebooks 10, 13, 15, 18 (`in_relatorio.txt`) and 20 (verdicts and tables) |
| `in_asr.csv`, `in_gs.csv`, `in_ms.csv`, `in_spectra.csv`, `in_clean.csv` | ImageNet validation (notebook 18): ASR of 17 surrogates × 12 targets × 3 ε, gradient similarity, smoothness, perturbation spectra and LFR, clean top-1 against the published value |

### `data/runs/<model>/`

`DONE.json` (architecture, recipe flags, seed, final accuracy, GPU-hours), `metrics.csv` (per-epoch accuracy, loss and
learning rate), `times.json` (per-epoch timing). Model names: `<recipe>-s<seed>` for the 24 surrogates, `f2-*` for
Phase 2, `d3-*` for Draft 3, `d6-*` for the notebook 20 targets, `abl-*` for ablations and `target-<arch>-s40` for
targets.
`runs_file_listing.json` lists the files of each run folder on Drive.

## Reproducing the experiments

Everything runs on Google Colab (A100 for training, CPU for analyses and figures), with outputs on Google Drive.

1. Copy `colab/*.ipynb` to Colab. In the configuration cell, set `TAS_ROOT` to a Drive folder.
2. Run the notebooks in order. Each GPU notebook clones the base repository at the pinned commit, applies
   `patch_oficial.py` and fails loudly if any patch does not match. Training is resumable and guarded by lock files, so
   several accounts can share the queue. Run notebook 17 **last** (after 20 and 21), so that the manifest, the run
   listing and the Hugging Face upload include every model, result and figure.
   Prerequisites: notebook 17 needs a Hugging Face token of type Write; notebook 18 reads the ImageNet validation set from
   the gated `ILSVRC/imagenet-1k` dataset (accept its terms on the Hub and provide a read token).
3. To change code, edit `colab/src/` and run `python colab/build_notebooks.py`. Never edit the notebooks directly.

| Notebook | Purpose | Runtime |
|---|---|---|
| `00_setup_smoke_test_e_orcamento` | smoke test of every recipe, cost benchmark | GPU |
| `01_reproducao_minima_baseline` | minimal end-to-end reproduction | GPU |
| `02_treino_alvos`, `03_treino_substitutos` | train the 4 CNN targets and the 24 ResNet-18 surrogates | GPU |
| `04_ataques_e_asr` | PGD attacks and ASR | GPU |
| `05_suavidade_similaridade_regressao` | smoothness, similarity and the paper's regressions | GPU |
| `06_extensao_pathmnist` | PathMNIST extension (H3, not run) | GPU |
| `07_painel_acompanhamento`, `08_resumo_final_texto` | queue dashboard and text summary | CPU |
| `09_teste_at_sem_inicio_aleatorio` | ablation of adversarial training | GPU |
| `10_extensao_fase0_fase1` | transformer targets, H1 CNN → transformer | GPU |
| `11_figuras_draft1`, `12_draft1_notebook_completo` | Draft 1 figures and tables; read-only walkthrough of Draft 1 | CPU |
| `13_draft2_fase2_e_analises`, `14_draft2_figuras_e_numeros` | ViT surrogates, control target, extra attacks, frequency analysis; figures | GPU / CPU |
| `15_draft3_fatorial_e_lfr`, `16_draft3_figuras` | factorial targets, new recipes, R1 and R2; figures | GPU / CPU |
| `17_artifacts_manifest_and_hf_upload` | SHA-256 manifest and upload to Hugging Face | CPU |
| `18_imagenet_pretrained_validation` | ImageNet-scale validation: 17 pre-trained surrogates × 12 targets at 224 px (rules I1–I4) | GPU |
| `19_draft4_figuras` | Draft 4 figures and numbers | CPU |
| `20_factorial_vit_and_seeds` | strengthening for the paper: MixUp × RandAugment factorial on a ViT target (R3) and seeds of the ResNet-50 factorial (R4) | GPU |
| `21_final_figures` | final figures in the IEEE style, Portuguese (report) and English (IJCNN) | CPU |

The reports are built with any LaTeX engine from `report/`: `tectonic report/draft5.tex` gives the review version with
the new content in red, and `tectonic report/relatorio_final.tex` the clean final report (same source, no red).

## Environment

- **Training, attacks, smoothness and similarity** ran on Google Colab GPUs (A100, L4; one run partly on a T4) with
  the default Colab image of October–November 2026 (its exact versions were not recorded then). The notebooks install `timm` and the Jacobian
  regularizer without a version pin; since 30/11/2026 every GPU session appends the versions it used (Python, torch,
  torchvision, timm, CUDA, GPU) to `results/ambiente.jsonl` on Drive. To load the ViT, Swin and ConvNeXt checkpoints
  with a later `timm`, check that `timm.create_model` builds the same parameter names (`load_model` fails loudly if not).
- **Analysis, figures and audit** run on CPU with the versions in `requirements-cpu.txt`
  (`pip install -r requirements-cpu.txt`).
- The CPU-only notebooks (07, 08, 11, 12, 14, 16, 17, 19, 21) open in a CPU runtime; the others request a GPU.

## Auditing

`audit/audit.py` checks the repository end to end, on CPU, in a few seconds:

- no credentials are committed;
- the code embedded in the notebooks matches `colab/src/`;
- the patch applies to the base repository at the pinned commit and compiles (skipped with `--skip-clone`);
- every results file has the expected rows, unique keys and ASR in [0, 100];
- every model listed in `data/runs_file_listing.json` finished, with a final checkpoint and a complete per-epoch log;
- `data/` is byte-identical to Drive (once `data/MANIFEST.sha256` exists);
- the key numbers of the five reports (drafts 1–5, including the notebook 20 results) are recomputed from `data/` and
  found in the LaTeX sources.

```bash
pip install -r requirements-cpu.txt
python audit/audit.py              # writes audit/AUDIT_REPORT.md; --skip-clone skips the patch check (needs git and network)
```

The last report is in [`audit/AUDIT_REPORT.md`](audit/AUDIT_REPORT.md).

## Base code and patches

The training and attack code is the authors' repository,
[CGCL-codes/TransferAttackSurrogates](https://github.com/CGCL-codes/TransferAttackSurrogates) (MIT), pinned at
commit `6fed370`. It is not vendored here. `colab/src/patch_oficial.py` applies, by exact string replacement (each
snippet must match exactly once, and the result must compile):

- **B1–B8, B14**: the nine fixes needed to run the original training code (a syntax error, a missing module, the
  learning-rate scheduler step removed in a later commit, exceptions silently swallowed, `np.int` removed from NumPy…);
- **engineering additions**: resumable training, per-epoch `metrics.csv`, epoch timing, configurable DataLoader workers;
- **X1–X3**: 32-px transformer models (ViT-S/4, Swin, ConvNeXt), RandAugment and TF32 for the extension;
- **E1–E6**: PathMNIST support (prepared for H3, not used in the reports).

B9–B13 are bugs in scripts the pipeline does not use (it calls the official PGD attacker directly). Every item is
described in `docs/problems_and_decisions.md`, together with each ambiguity of the paper and how it was resolved
(D1–D17).

## Citation

```bibtex
@inproceedings{zhang2024little,
  title     = {Why Does Little Robustness Help? A Further Step Towards Understanding Adversarial Transferability},
  author    = {Zhang, Yechao and Hu, Shengshan and Zhang, Leo Yu and Shi, Junyu and Li, Minghui and Liu, Xiaogeng and
               Wan, Wei and Jin, Hai},
  booktitle = {IEEE Symposium on Security and Privacy (S\&P)},
  year      = {2024}
}
```

## License

MIT, see [LICENSE](LICENSE). Code adapted from the base repository keeps its original MIT copyright notice; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for it and for the models and data used at run time.

## Anonymized copy for double-blind review

`python tools/export_anonymous.py <folder>` writes a copy of the code, notebooks, data mirror, audit and design log
without git history and with every author and institution identifier replaced; it stops if any identifier is left.
The course reports, the proposal and the literature search are not exported. Push the folder as a new single-commit
repository and share it through an anonymizing proxy (e.g., anonymous.4open.science).
