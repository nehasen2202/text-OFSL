# IDEAL + frozen BERT caption features (separate experimental pipeline)

Copy `data/*.py`, `methods/*.py`, and `run_ideal_text.py` into the corresponding directories in **existing** IDEAL project. Do not replace any original files.

## Prerequisites

- Original IDEAL repository and its working `run_ideal.py` environment.
- Existing baseline++ and ConditionalSimSiam pretrained checkpoints (reused unchanged).
- Saved caption-derived BERT embeddings: `bert_features/ND0_BERT_embeddings.pt` etc. Each `.pt` must have `image_paths` and `embeddings` keys; embeddings shape `[N, 768]`.
- For OOD, one separate miniImageNet BERT `.pt` with paths exactly matching the images listed in `filelists/miniImagenet/novel.json`.
- Existing class-disjoint `base.json`, `val.json`, and `novel.json` for each ND dataset.

## Run from project root

Full 400 epochs (2-way 5-shot, 100 episodes/epoch, 600 test episodes):

```jupyter notebook
%run run_ideal_text.py --dataset ND0 --model_name Conv4 --noise_type IT --noises 0 --stop_epoch 400 --text_weight 0.7 --bert_dir ./bert_features
%run run_ideal_text.py --dataset ND0 --model_name Conv4 --noise_type IT --noises 1 --stop_epoch 400 --text_weight 0.7 --bert_dir ./bert_features
%run run_ideal_text.py --dataset ND0 --model_name Conv4 --noise_type IT --noises 2 --stop_epoch 400 --text_weight 0.7 --bert_dir ./bert_features
%run run_ideal_text.py --dataset ND0 --model_name Conv4 --noise_type OOT --noises 1 --stop_epoch 400 --text_weight 0.7 --bert_dir ./bert_features
%run run_ideal_text.py --dataset ND0 --model_name Conv4 --noise_type OOT --noises 2 --stop_epoch 400 --text_weight 0.7 --bert_dir ./bert_features
```

OOD is **evaluation only** and loads the matching text-augmented OOT checkpoint:

```bash
python run_ideal_text.py --dataset ND0 --model_name Conv4 --noise_type OOD --noises 1 --stop_epoch 400 --text_weight 0.7 --bert_dir ./bert_features --ood_bert ./bert_features/miniImageNet_BERT_embeddings.pt
```

Change ND0 to ND1/ND2/ND3 and model to ResNet12 as needed. For Jupyter, use `%run run_ideal_text.py ...` with the same arguments.


