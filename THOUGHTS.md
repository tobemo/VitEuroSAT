# Design Notes
This document records the reasoning behind the design choices in this project. It complements the README by making the decision process explicit: what was explored, why specific approaches were selected, and which limitations remain.

## Key decisions
- **Start from an ImageNet-pre-trained ViT:** In my experience starting from a pre-trained model is always better. Especially during the experimentation phase you get results faster. But this does leave less headroom to demonstrate the added value of each explored technique.
- **Establish public baselines first:** Get some contextual understanding first instead of just experimenting blindly.
- **Reuse established tooling and fitting logic:** Directs effort toward the experimental questions rather than infrastructure. Inherits assumptions and dependencies.
- **Stop experimenting with FiLM quickly:** Results were so underwhelming that this track was abandoned quickly. It was however not explored exhaustively.
- **Leverage I-JEPA pre-training:** Partly done out of interest, it is something that, as of writing, is still somewhat novel. Partly done because I know it can speed up downstream tasks.

## Starting point and reuse
The backbone is `google/vit-base-patch16-224`. Starting from ImageNet weights is deliberate: at this dataset size, transfer learning provides a stronger initialization than training from scratch and keeps the experiment focused on how the model adapts to satellite imagery.

I reused the Lightning/Hydra project template and the I-JEPA fitting logic from an earlier Audio-JEPA project rather than reimplementing them. Proven components reduce the chance that a weak result comes from an avoidable bug. The tradeoff is that those components carry their own assumptions.

`litdata` is such another tool which speeds up experimentation by speeding up the data-loading side of things.

## Limitations and open questions
- Results come from a single dataset and a single seed. The measured deltas are small, so multi-seed runs and confidence intervals would be needed before treating them as robust.
- FiLM was not tested on the 13-band multispectral version, where additional channels could make conditioning more useful.
- Starting from the excellent pre-trained backbone did not give I-JEPA the room to showcase it capabilities (fully).
- Normalization and augmentation choices were never experimented with.