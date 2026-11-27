# Applying VIT-base to EuroSAT-rgb
All starting from a model pre-trained on imagenet.
I want to compare:
- as-is
- with FiLM
- first pre-training through JEPA

# First up
A baseline.
- https://huggingface.co/Haifald/vit-eurosat
- https://github.com/chathumal93/EuroSat-RGB-Classifiers
It seems not many epochs are needed at al.

# Conclusions
## Film did not help
> Because Sentinel-2 captures Earth from a sun-synchronous orbit, all images share a consistent top-down viewing angle with uniform illumination geometry. Additionally, the creators filtered out heavy cloud cover using low cloud-mask thresholds so the ground remains clearly visible. The only variable is seasons.
Maybe it would help with the all-bands dataset, if we leverage the available reflectance.
Ideally film is conditioned on external extra information to normalize across 'regimes'. I had hoped taking a snapshot view of what the input image looks like would encode some regime-dependant info but it seems not.

## I-jepa gave a small validation gain
JEPA initialization gave a small validation gain and a slightly larger held-out test gain, mainly in the unscaled setting; the rescaled gain was modest. This is indicative rather than conclusive: there is one run per configuration, and the original rescaled JEPA-init run failed at test-time checkpoint loading, so its test metrics were recovered by re-evaluating the epoch 3 checkpoint.

## Results

Final epoch metrics from MLflow (epoch 3, step 1183). All classifier runs used 4 epochs. The original training runs did not log `test/*` metrics, so this table uses validation metrics. Run `28b873463c664a1f8393e8d3bfbb687e` is marked FAILED because checkpoint loading failed at test time after training/validation completed.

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

### Test metrics from the `OOS` experiment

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

# Using
- pytorch lightning
- litdata
- hydra, through [template](https://github.com/ashleve/lightning-hydra-template)

# References
[FiLM: Visual Reasoning with a General Conditioning Layer](https://arxiv.org/abs/1709.07871)
[Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture
(I-JEPA)](https://arxiv.org/abs/2301.08243)