# Networks with different objectives: do they learn the same thing inside?

I wanted to know whether neural networks that see **the same images** (CIFAR-10) but pursue
**different objectives** end up learning the same thing internally. To find out, I trained several
networks, one per objective, and repeated everything in **three architectures**. Then I measured, layer
by layer, how similar their internal representations are with CKA, within each architecture and across
architectures, and finally I compared them with real neurons from mice and macaques.

> **How I made it.** I did this project in collaboration with Claude (Anthropic), an AI assistant. I
> posed the question and made the experiment's decisions (which objectives, which architectures,
> comparing with the brain, the large scale) and ran the training on my Mac. Claude wrote a good part of
> the code and the text with me, and I have been reviewing and studying it piece by piece to understand
> it in depth.

| Objective | What it learns to do | Uses labels? |
|---|---|---|
| Classification | say which object it is (10 classes) | yes |
| Autoencoder | reconstruct the image through a bottleneck | no |
| Denoising | reconstruct the clean image from a noisy one | no |
| Colorization | see the image in grayscale and restore its color | no |
| Rotation | guess whether the image was rotated 0, 90, 180 or 270° | no |
| Contrastive (SimCLR) | recognize that two distorted crops come from the same photo | no |

Baselines: I trained each objective with **two seeds** (same objective, different initialization: the
reasonable ceiling for similarity) and added two **untrained networks**.

| Architecture | What it is | Parameters |
|---|---|---|
| CNN | 4 blocks of 2 convolutions: 32×32 → 16×16 → 8×8 → 4×4 | 1.2 M |
| ResNet | same widths and resolutions, twice the layers, with residual shortcuts | 2.8 M |
| ViT | Vision Transformer: 4×4 patches (64 tokens), 8 attention blocks, dimension 192 | 3.6 M |

From each network I measured 5 layers at quarters of its depth (`bloque1` to `bloque4`) plus `global`,
the final vector. In the ViT, blocks 1 to 4 are the outputs of its attention blocks 2, 4, 6 and 8.
Within an architecture, the only thing that changes between objectives is the head on top.

The code, file names and the report are in Spanish (*objetivo* = objective, *red* = network,
*entrenar* = train, *comparar* = compare, *gráficas* = plots, *cerebro* = brain).

## How to run it

```bash
git clone https://github.com/xlupusxx/neural-comparisons.git
cd neural-comparisons
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python entrenar.py --max-minutos 20   # repeat until it says nothing is left
python comparar.py                    # CKA + linear probes -> resultados/
python graficas.py                    # figures -> figs/
```

* **Short training runs with checkpoints.** Each network is saved at the end of every epoch in
  `checkpoints/`. If the process stops, run `entrenar.py` again and it picks up where it left off.
  `--max-minutos` stops it cleanly at the end of an epoch. `--red vit-rotacion_s0` trains just one network.
* Uses the GPU if there is one: `mps` on Apple Silicon Macs, `cuda` on Colab, otherwise CPU.
* By default, 8 epochs per network (`EPOCAS` in `config.py`); there are 14 networks per architecture
  (12 trained and 2 untrained), 42 in total. `--arq vit` trains only one architecture.
* On **free Colab**: upload the folder (or clone the repo), `pip install scipy` and run the same three
  commands with a GPU runtime. Save `checkpoints/` to Drive if you want to resume.
* `--sinteticos` in all three scripts uses random images: it only checks that the code runs.

## Large scale (64×64, to compare with the macaque brain)

```bash
ESCALA=grande python entrenar.py --max-minutos 25   # repeat until nothing is left
ESCALA=grande python comparar.py
ESCALA=grande python graficas.py
```

Uses Tiny ImageNet (100,000 images of 64×64, 200 classes; downloaded automatically, 237 MB) and networks
with twice the channels (CNN 4.7 M, ResNet 11 M and ViT 14 M parameters; the ViT uses 8×8 patches). 4 epochs
per network. Everything is saved separately: `checkpoints_grande/`, `modelos_grande/`, `resultados_grande/`
and `figs_grande/`.

## On a cloud GPU (Azure)

`nube/azure.sh` sets everything up and runs it on an Ubuntu machine with an NVIDIA GPU: it installs the
driver if missing, Python and the dependencies, clones the repo, trains the large scale, compares the
networks with each other and with the brain, and leaves everything in `~/resultados_grande.tar.gz`. See
the steps in [`nube/AZURE.md`](nube/AZURE.md) (in Spanish).

## Comparison with the brain

```bash
python cerebro_datos.py      # once: mouse (Allen, ~11 GB download) and macaque (DiCarlo, ~300 MB)
python comparar_cerebro.py   # RSA and CKA of each layer against each area, divided by the noise ceiling
python graficas_cerebro.py
```

## What is measured

* **Unbiased linear CKA** (Kornblith et al. 2019; Song et al. 2012 estimator) between all
  (network, layer) pairs, on the same 2,000 test images. 1 = the same representation up to rotation and
  scale; 0 = nothing in common. Each network sees the images in its natural format: the colorization one
  in grayscale, the rest in color, with no noise or rotation.
* **Linear probe**: a logistic regression on each layer (spatially averaged) to see how much class
  information is there, even if the network never saw labels.

My figures and conclusions are in [`REPORTE.md`](REPORTE.md) (in Spanish).
