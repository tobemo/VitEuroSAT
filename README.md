# Applying ViT-base to EuroSAT-RGB
> Applying deep learning computer vision to satellite images to label different terrain types.

**EuroSAT dataset:** A remote sensing dataset of 27,000 labeled, geo-referenced Sentinel-2 satellite RGB-images across 10 land use and land cover classes
- RGB images of terrains
- 10 different classes (forest, highway, pasture, ...)

**ViT model:**  A computer vision architecture that splits images into patches and processes them using self-attention.
- Current R&D standard
- Works with JEPA

<details open>
<summary>EuroSAT RGB samples</summary>

![EuroSAT RGB samples: AnnualCrop, Forest, SeaLake](assets/eurosat_samples.png)

</details>

## Intent
I want to compare:
- *as-is*: start from the ViT backbone and immediately fit a classifier head to label images.
- with *FiLM*: use feature-wise linear modulation applied to ViT's LayerNorms to help stabilize across regimes*.
- with *JEPA*: first pre-training the ViT backbone through I-JEPA, and then adding a classifier head**.

(All starting from a model pre-trained on ImageNet, to speed things up.)

\* By regimes I mean things which make images which are ordinarily the same look different, think of changing seasons, weather (e.g. mist), sensor drift, ...
I have found FiLM to be a good way for a model to self-learn how to handle these changing conditions.

\*\* JEPA or Joint-Embedding Predictive Architecture is a new paradigm where models are pre-trained using self-supervised learning in latent-space rather than in pixel-space.
See end of file for references.

---
---
# First up
A baseline.
- https://huggingface.co/Haifald/vit-eurosat
- https://github.com/chathumal93/EuroSat-RGB-Classifiers
Initial exploration indicates not many epochs are needed, at all, to get good accuracy. Probably because of starting from a backbone pre-trained on ImageNet.
The baseline was strong enough that the question became whether the extra complexity buys anything.

# Workflow
Initial exploration quickly showed that FiLM did not help.
While some conclusions are drawn below it was quickly dropped and the below workflow only describes *as-is* and with *JEPA pre-training*.

## 4 versions
Regarding JEPA pre-training, a matrix approach was used to compare 4 versions.
- **unscaled vs rescaled**
- **with vs without I-JEPA pre-training**

The original EuroSAT images are **64x64**, I fit classifiers both on this original resolution and on images upscaled to **224x224**, which is what ViT is designed to work with.
In both cases I tried a version where we immediately fit a classifier, and a version where I used self-supervised training, using I-JEPA, to pre-train the ViT backbones, after which I added a classifier head and did a second round of fitting for this head. Heads are kept the same throughout.
In all cases the very first step was loading a pre-trained ViT backbone fitted on ImageNet: [google/vit-base-patch16-224](https://huggingface.co/google/vit-base-patch16-224)

```mermaid
flowchart LR
    D["EuroSAT RGB data"] --> U["unscaled 64x64"]
    D --> R["rescaled 224x224"]

    U --> UC["immediate classifier"] --> L["label"]
    U --> UJ["I-JEPA"] --> UCJ["classifier after I-JEPA"] --> L

    R --> RC["immediate classifier"] --> L
    R --> RJ["I-JEPA"] --> RCJ["classifier after I-JEPA"] --> L
```


---
---
# Conclusions
## FiLM did not help
> Because Sentinel-2 captures Earth from a sun-synchronous orbit, all images share a consistent top-down viewing angle with uniform illumination geometry. Additionally, the creators filtered out heavy cloud cover using low cloud-mask thresholds so the ground remains clearly visible. The only variable is seasons.

Maybe it would help with the all-bands version of this dataset (13 spectral bands), if we leverage the extra available info.
Ideally FiLM is conditioned on external additional information to normalize across 'regimes'. I had hoped taking a snapshot view of what the input image looks like would encode some regime-dependent info but it seems not.
Again, FiLM helps if you have extra information not already present in the input images themselves.

## I-JEPA gave a (very) minor improvement
JEPA initialization gave a small validation gain and a slightly larger held-out test gain, mainly in the unscaled setting; the rescaled gain was modest. Given how minor these improvements are, this should be approached more as something novel rather than practical, given this specific problem.
On the test set this is **+0.00790 acc unscaled** and **+0.00370 acc rescaled**.

Notable elements that likely have an effect:
- starting from ImageNet, and the dataset being relatively simple means there is not much excess performance to be gained
- more gains can be made on the simpler, unscaled, 64x64 version: presumably the reduction of patches/tokens and the further dissimilarity to what a ViT model trained on ImageNet expects, make this a harder version, which does give I-JEPA pre-training the room to improve performance.

One drawback is that going the JEPA route for pre-training results in a net slower training time, when adding up the time it takes to pre-train the backbone using I-JEPA to the time it takes to fit the final classifier.

---
## Results

### Classifier

<details open>
<summary>Confusion matrix: JEPA-init, unscaled</summary>

![Confusion matrix for the JEPA-initialized unscaled classifier](assets/confusion_matrix_jepa_init_unscaled.png)

</details>

#### Methodology

The confusion matrix is for the `unscaled / jepa-init` classifier (`e9caf7ad156c49c0a85df4b10005bb76`; OOS test run `612b7ec183c7428c86c08ea5174c7a06`). Predictions were recomputed from `epoch_003.ckpt` with `data.image_mode=unscaled`, `model.pretrained=false`, and `model.init_from_checkpoint=null`, so the trained checkpoint supplied the weights. Evaluation used the fixed 70/15/15 split with seed 42, covered 4050 test images, and matched the MLflow OOS **`test/acc` of `0.95901`**.

### Validation metrics
Final epoch metrics. All classifier runs used 4 epochs.

| Image mode | Pipeline | Run ID | Train loss | Train acc | Val loss | Val acc | Val precision | Val recall | Val F1 | Val macro-F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| unscaled | immediate | `1770f2e2434147f0b77e7896bfa5b8fd` | 0.09161 | 0.97312 | 0.14634 | 0.95333 | 0.95530 | 0.95333 | 0.95362 | 0.94946 |
| unscaled | jepa-init | `e9caf7ad156c49c0a85df4b10005bb76` | 0.06720 | 0.98053 | 0.12393 | 0.95852 | 0.95969 | 0.95852 | 0.95864 | 0.95563 |
| rescaled | immediate | `7088a1b0d8764def9b6783d9c66082db` | 0.03163 | 0.99222 | 0.07360 | 0.97827 | 0.97883 | 0.97827 | 0.97829 | 0.97831 |
| rescaled | jepa-init | `28b873463c664a1f8393e8d3bfbb687e` | 0.02179 | 0.99508 | 0.07233 | 0.97852 | 0.97914 | 0.97852 | 0.97851 | 0.97954 |

### Pipeline effect: jepa-init minus immediate

Negative loss deltas and positive metric deltas are improvements.

| Image mode | Δ Train loss | Δ Val loss | Δ Val acc | Δ Val macro-F1 |
|---|---:|---:|---:|---:|
| unscaled | -0.02441 | -0.02241 | +0.00519 | +0.00617 |
| rescaled | -0.00984 | -0.00126 | +0.00025 | +0.00123 |

### Macro effect: rescaled minus unscaled

Negative loss deltas and positive metric deltas are improvements.

| Pipeline | Δ Train loss | Δ Val loss | Δ Val acc | Δ Val macro-F1 |
|---|---:|---:|---:|---:|
| immediate | -0.05997 | -0.07274 | +0.02494 | +0.02884 |
| jepa-init | -0.04540 | -0.05159 | +0.02000 | +0.02391 |

### Test metrics
> The test set mostly confirms the validation story: **rescaling matters more than JEPA**, and JEPA helps mostly on unscaled images.

Held-out test metrics from four test-only evaluations. Each evaluation loads the original epoch 3 checkpoint; `source_run_id` links the test run back to its training run.

| Image mode | Pipeline | Source run ID | OOS run ID | Test loss | Test acc | Test precision | Test recall | Test F1 | Test macro-F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| unscaled | immediate | `1770f2e2434147f0b77e7896bfa5b8fd` | `4f3f523cf94b453ca87c647ce0defe88` | 0.13534 | 0.95111 | 0.95270 | 0.95111 | 0.95112 | 0.95093 |
| unscaled | jepa-init | `e9caf7ad156c49c0a85df4b10005bb76` | `612b7ec183c7428c86c08ea5174c7a06` | 0.11519 | 0.95901 | 0.95960 | 0.95901 | 0.95895 | 0.95895 |
| rescaled | immediate | `7088a1b0d8764def9b6783d9c66082db` | `e5c3aa51e96e44baaee6b69370976313` | 0.05609 | 0.98099 | 0.98120 | 0.98099 | 0.98090 | 0.98085 |
| rescaled | jepa-init | `28b873463c664a1f8393e8d3bfbb687e` | `19e016bb373a41ec8ac50aa2da4bfe0c` | 0.04665 | 0.98469 | 0.98499 | 0.98469 | 0.98466 | 0.98438 |

#### Test pipeline effect: jepa-init minus immediate

Negative loss deltas and positive metric deltas are improvements.

| Image mode | Δ Test loss | Δ Test acc | Δ Test precision | Δ Test recall | Δ Test F1 | Δ Test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| unscaled | -0.02015 | +0.00790 | +0.00690 | +0.00790 | +0.00783 | +0.00802 |
| rescaled | -0.00944 | +0.00370 | +0.00379 | +0.00370 | +0.00376 | +0.00353 |

#### Test macro effect: rescaled minus unscaled

Negative loss deltas and positive metric deltas are improvements.

| Pipeline | Δ Test loss | Δ Test acc | Δ Test precision | Δ Test recall | Δ Test F1 | Δ Test macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| immediate | -0.07925 | +0.02988 | +0.02850 | +0.02988 | +0.02978 | +0.02993 |
| jepa-init | -0.06854 | +0.02568 | +0.02539 | +0.02568 | +0.02571 | +0.02544 |

---
---
# Tooling
- PyTorch Lightning
- litdata
- Hydra, through [template](https://github.com/ashleve/lightning-hydra-template)
- MLflow
- Modal

# References
[FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871)
[Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture (I-JEPA)](https://arxiv.org/abs/2301.08243)
[Audio-JEPA, a reference on how to fit I-jepa](https://github.com/LudovicTuncay/Audio-JEPA)

## Licenses & attribution
This section covers third-party materials actively used by this repo (not my own code). Papers/repos above are cited as references.

- **EuroSAT dataset** (Patrick Helber et al., [phelber/EuroSAT](https://github.com/phelber/EuroSAT), [Zenodo 7711810](https://zenodo.org/records/7711810)) — MIT License. Used as the dataset (`src/data/components/dataset.py`). EuroSAT notes that underlying Sentinel data is subject to the [Copernicus Sentinel Data Terms and Conditions](https://sentinel.esa.int/documents/247904/690755/Sentinel_Data_Legal_Notice).
- **`google/vit-base-patch16-224`** (Google, [Hugging Face](https://huggingface.co/google/vit-base-patch16-224)) — Apache-2.0. Used as the pretrained ViT backbone (`src/models/components/backbone.py`, model configs).
- **EuroSat-RGB-Classifiers normalization/baseline reference** ([chathumal93/EuroSat-RGB-Classifiers](https://github.com/chathumal93/EuroSat-RGB-Classifiers)) — MIT License. Used for CM93 mean/std normalization values and as a baseline reference (`src/data/components/dataset.py`).
- **lightning-hydra-template** ([ashleve/lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)) — MIT License. Used as the project scaffold/reference for training/utilities structure (`src/train.py`, `src/utils/*`).