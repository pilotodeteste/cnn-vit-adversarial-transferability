# Third-party notices

## CGCL-codes/TransferAttackSurrogates (MIT)

`colab/src/patch_oficial.py` contains snippets of, and patches to,
https://github.com/CGCL-codes/TransferAttackSurrogates, distributed under the
MIT License:

Copyright (c) 2023 CGCL-codes

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Software and models downloaded at run time (not redistributed here)

- [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0): ImageNet pre-trained models of the ImageNet
  validation (notebook 18).
- [MadryLab robust ImageNet models](https://github.com/MadryLab/robust-imagenet-models) (MIT): ResNet-50 adversarially
  trained checkpoints (Salman et al., NeurIPS 2020).
- [facebookresearch/jacobian_regularizer](https://github.com/facebookresearch/jacobian_regularizer) (MIT): Jacobian
  regularization used by the JR recipes.

## Data

- CIFAR-10 (Krizhevsky, 2009): `data/results/qualitativo.npz` stores 6 test images used for the saliency figure.
- ImageNet (ILSVRC 2012) validation set: used only through the gated Hugging Face dataset `ILSVRC/imagenet-1k`; no
  ImageNet image or image array is stored in this repository or in the Hugging Face artifacts (only aggregate numbers).
