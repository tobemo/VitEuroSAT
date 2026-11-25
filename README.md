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


# Using
- pytorch lightning
- litdata
- hydra, through [template](https://github.com/ashleve/lightning-hydra-template)