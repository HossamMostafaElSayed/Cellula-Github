# Video Theft Classification (From Scratch)

This project is a full baseline for binary video classification:
- `theft` vs `no_theft`

It includes all requested model families from scratch:
- 3D CNN
- CNN + RNN (LSTM)
- Transformer (temporal encoder)

## 1) Expected Data Format

Your data should be organized as frame folders per video:

```text
dataset_root/
  no_theft/
    video_001/
      0.jpg
      1.jpg
      ...
    video_002/
      ...
  theft/
    video_101/
      0.jpg
      1.jpg
      ...
```

Each video is represented by frame images (width, height, channels, frame index).

## 2) Install

```bash
pip install -r requirements.txt
```

## 3) Preprocessing + Manifest Build

This step scans folders, validates samples, and creates train/val/test CSV files.

```bash
python prepare_dataset.py \
  --data_root path/to/dataset_root \
  --output_dir manifests \
  --val_ratio 0.15 \
  --test_ratio 0.15 \
  --min_frames 8
```

Generated files:
- `manifests/train.csv`
- `manifests/val.csv`
- `manifests/test.csv`
- `manifests/label_map.json`

## 4) Training

### Transformer

```bash
python train.py \
  --train_csv manifests/train.csv \
  --val_csv manifests/val.csv \
  --test_csv manifests/test.csv \
  --label_map manifests/label_map.json \
  --model transformer \
  --num_frames 16 \
  --image_size 128 \
  --batch_size 8 \
  --epochs 20 \
  --output_dir outputs_transformer
```

### 3D CNN

```bash
python train.py \
  --train_csv manifests/train.csv \
  --val_csv manifests/val.csv \
  --label_map manifests/label_map.json \
  --model cnn3d \
  --num_frames 16 \
  --image_size 128 \
  --output_dir outputs_cnn3d
```

### CNN + RNN

```bash
python train.py \
  --train_csv manifests/train.csv \
  --val_csv manifests/val.csv \
  --label_map manifests/label_map.json \
  --model cnn_rnn \
  --num_frames 16 \
  --image_size 128 \
  --output_dir outputs_cnn_rnn
```

## 5) Inference on One Video

```bash
python predict.py \
  --video_dir path/to/one_video_frames \
  --checkpoint outputs_transformer/best.pt \
  --label_map manifests/label_map.json \
  --model transformer \
  --num_frames 16 \
  --image_size 128
```

## 6) Notes on Preprocessing

- Frame count is unified by temporal sampling (`num_frames` per clip).
- If a video has fewer frames than required, the last frame is repeated.
- Augmentation is clip-consistent (same random transform across all frames):
  - random resized crop
  - horizontal flip
  - color jitter

## 7) Training Outputs

Each training run saves:
- `last.pt`
- `best.pt` (best validation macro-F1)

## 8) Next Improvements

- Add weighted sampling for class imbalance.
- Add optical flow branch.
- Add test-time augmentation.
- Add confusion matrix export.
