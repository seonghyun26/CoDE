"""Task 1: affinity regression from a frozen pretrained encoder.

    paths          where task 1 reads its data and writes its results (standard library only)
    density_match  the probe density on the encoder's pretraining scale (standard library + OmegaConf)
    encoder        load a pretraining checkpoint, forward its tokens, pool them into one vector
    voxels         the PDBbind voxel crops, laid out as the encoder's input
    cache          feature-cache names and the signature stored in each cache
    features       extract and cache the features of every complex (python -m src.features)
    data           LP-PDBBind labels and the frozen splits as train / val / test arrays
    head           the small MLP probe trained on frozen features
    evaluate       train a head per split and seed, score it on that split's test sets

main.py strings them together from configs/. Importing this package has no side effects, so
paths and density_match stay importable without torch.
"""
