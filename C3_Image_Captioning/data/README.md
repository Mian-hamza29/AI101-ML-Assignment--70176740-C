# C3 data

Flickr8k: 8,091 images with 5 captions each.

1. Download from Kaggle: https://www.kaggle.com/datasets/adityajn105/flickr8k, or use the mirror that also has the
   official split files: https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k
   (`Flickr8k_Dataset.zip` and `Flickr8k_text.zip`).
2. Put these files in this folder (`C3_Image_Captioning/data/`):
   - `Flicker8k_Dataset/` (the folder of 8,091 .jpg images)
   - `Flickr8k.token.txt`, `Flickr_8k.trainImages.txt`, `Flickr_8k.devImages.txt`
3. EfficientNet-B0 ImageNet weights: download
   https://github.com/lukemelas/EfficientNet-PyTorch/releases/download/1.0/efficientnet-b0-355c32eb.pth into this folder.

The notebook caches CNN features as `effb0_maps.npy` / `effb0_vecs.npy` and model checkpoints as `*_best.pt` here.
None of these files are committed (see `.gitignore`).
