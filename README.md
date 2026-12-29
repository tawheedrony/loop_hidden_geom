# Exploring Representation Geometry of Looped Transformers 

What does each extra pass of a **looped transformer** do to its hidden states? This repository tracks the geometry of
the last-token representation through every layer application of six looped models and two ordinary ones.

![Effective rank after every layer application](figures/blog/rankme.png)

## Findings

- **Looping does not have to mean converging.** Only Huginn settles to a fixed state. The other designs behave more
  like a fixed sequence of stages.
- **How much a pass changes the representation says little about how much it lowers the loss.** Dory's passes differ as
  much as Nanbeige's, but its three extra passes save 0.07 nats on FineWeb and Nanbeige's second pass saves more than 5.
- **The rank collapse between passes is functionally empty.** At pass boundaries in Nanbeige and Dory one direction
  holds 40–76% of the variance. Deleting it changes the loss by less than 0.01 nats, because the model's own handoff
  discards it.
- **Shared layers do repeat similar work.** This is clearer in what a layer adds than in the state it outputs.

These are statements about next-token loss on ordinary text. They do not measure reasoning, where extra passes may
matter more.

## Models

| Key | Model | Layers | Passes |
|---|---|---|---|
| `muse` | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 52 | no loop |
| `qwen35` | [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 32 | no loop |
| `nanbeige42` | [Nanbeige 4.2 3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) | 22, all looped | 2 |
| `nanbeige43` | [Nanbeige 4.3 3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | 22, all looped | 2 |
| `inkling` | [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | 6 + 12 looped + 6 | 3 |
| `inkling_base` | [Inkling 2 Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) | 6 + 12 looped + 6 | 3 |
| `dory` | [Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) | 14 + 24 looped + 14 | 4 |
| `huginn` | [Huginn 3.5B](https://huggingface.co/tomg-group-umd/huginn-0125) | 2 + 4 looped + 2 | 32 |

Dory counts every attention, recurrent or MLP sublayer as a layer. Revisions are pinned in `loopgeom/models.py`.
Nanbeige and Huginn run modeling code from their Hugging Face repositories (`trust_remote_code`).

## Redraw the figures

The numbers behind every current figure are in `results/metrics/`, so no GPU or model is needed:

```sh
pip install -r requirements.txt
python -m plots.all_models     # figures/*.png, *.pdf   all eight models
python -m plots.blog           # figures/blog/*.png     narrow versions
```

Both take figure names as arguments, e.g. `python -m plots.all_models cka pass_sweep`.

## Run the experiments

`./run_all.sh` runs everything in order. For one model:

```sh
python -m loopgeom.data                                # 2048 WikiText passages, 2048 FineWeb documents
python -m loopgeom.extract inkling                     # GPU: hidden states, loss per layer, loss per pass count
python -m loopgeom.analyze inkling                     # RankMe, TwoNN, CKA between all layers
python -m loopgeom.similarity inkling                  # CCA, PWCCA, SVCCA, CKA across passes
python -m loopgeom.direction inkling                   # top principal component, geometry without it
python -m loopgeom.updates inkling                     # do shared layers write similar updates?
python -m loopgeom.ablate nanbeige42 calibrate ablate  # GPU: remove the dominant direction while the model runs
```

`python -m loopgeom.extract MODEL --limit 64` is a quick test. It overwrites that model's files in `results/`, so point
`LOOPGEOM_RESULTS` at another folder first.

`updates` needs `python -m loopgeom.ablate MODEL inputs` first for Nanbeige and Dory. Hidden states go to
`results/acts/` (about 40 GB for all models, not in git).

## Layout

| Path | Contents |
|---|---|
| `loopgeom/data.py`, `models.py` | text sets; one interface to all models |
| `loopgeom/dory2.py`, `huginn.py` | PyTorch port of Dory 2.0; Huginn with a seeded start |
| `loopgeom/extract.py`, `ablate.py` | GPU experiments |
| `loopgeom/geometry.py` and the other modules | metrics and analysis |
| `plots/` | figures |
| `results/metrics/` | published numbers |
| `figures/` | all figures; `blog/` narrow versions, `archive/` earlier drafts and MMLU figures |

The figures in `figures/archive/` come from earlier versions of the code and are not redrawn by the scripts here.

## Reading the results

- **Which state is measured matters.** Inkling's raw layer outputs restart from zero every six layers. For Inkling and
  Huginn the analysis therefore uses what each layer reads; for the other models it uses the residual stream.
- **Check the chance level.** With 1024 texts and thousands of dimensions, SVCCA is near 0.9 even for shuffled texts.
- **Last token only, 1024 texts, one sample.** The geometry has no error bars, so trust trends over exact values.
- **Dory is a reimplementation.** transformers has no Dory model. The recurrent layer was checked against NVIDIA's
  reference, the full model's outputs were not.

## References

[RankMe](https://arxiv.org/abs/2210.02885) ·
[TwoNN](https://doi.org/10.1038/s41598-017-11873-y) ·
[CKA](https://arxiv.org/abs/1905.00414) ·
[SVCCA](https://arxiv.org/abs/1706.05806) ·
[PWCCA](https://arxiv.org/abs/1806.05759) ·
[Huginn](https://arxiv.org/abs/2502.05171) ·
[Dory 2.0](https://arxiv.org/abs/2610.12582) ·
[FineWeb](https://arxiv.org/abs/2406.17557) ·
[WikiText](https://arxiv.org/abs/1609.07843)

## License

MIT, see [LICENSE](LICENSE). Models and datasets keep their own licenses.
