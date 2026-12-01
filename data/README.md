# Data mirror

Small results of the experiments (CSV/JSON, 5.8 MB), byte-identical to the Google Drive folder used during the runs
(checked by `audit/audit.py` against `MANIFEST.sha256`). Weights are on the Hugging Face dataset linked in the main
README; figures are not versioned (notebook 21 regenerates them from these files).

## `data/results/`

ASR files: one row per (surrogate, ε, mode, target), plus a `WHITE-BOX` row for the attack on the surrogate itself.

| Column | Meaning |
|---|---|
| `asr_paper` | ASR as computed by the base code (over the whole test set) |
| `asr_cond` | ASR over the images the target classifies correctly when clean |
| `asr_def3` | the paper's Definition 3 (both surrogate and target correct when clean, both fooled); empty on `WHITE-BOX` rows |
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

## `data/runs/<model>/`

`DONE.json` (architecture, recipe flags, seed, final accuracy, GPU-hours), `metrics.csv` (per-epoch accuracy, loss and
learning rate), `times.json` (per-epoch timing). Model names: `<recipe>-s<seed>` for the 24 surrogates, `f2-*` for
Phase 2, `d3-*` for Draft 3, `d6-*` for the notebook 20 targets, `abl-*` for ablations and `target-<arch>-s40` for
targets.
`runs_file_listing.json` lists the files of each run folder on Drive.
