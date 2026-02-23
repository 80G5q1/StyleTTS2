# StyleTTS2 — German Fine-Tuning (Thorsten Voice)

Fine-tuned [StyleTTS2](https://github.com/yl4579/StyleTTS2) for German text-to-speech using the [Thorsten Voice](https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full) dataset (CC0 licensed).

## Audio Samples

*Coming soon*

## Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/StyleTTS2.git
cd StyleTTS2

conda create -n styletts2_de python=3.10 -y
conda activate styletts2_de

pip install -r requirements.txt --break-system-packages
pip install git+https://github.com/resemble-ai/monotonic_align.git
```

System dependency (for phonemizer):
```bash
sudo apt install espeak-ng
```

### 2. Download Required Models

**LibriTTS pretrained checkpoint** (base model):
```bash
mkdir -p Models/LibriTTS
# Download epochs_2nd_00020.pth from:
# https://huggingface.co/yl4579/StyleTTS2-LibriTTS/tree/main
# Place in Models/LibriTTS/
```

**Multilingual PL-BERT** (phoneme BERT for German):
```bash
mkdir -p Utils/PLBERT_multilingual
# Download all files from:
# https://huggingface.co/papercup-ai/multilingual-pl-bert
# Files needed: config.yml, step_1100000.t7, util.py, token_maps.pkl
```

**German fine-tuned checkpoint** (optional, to skip training):
```bash
mkdir -p Models/German_Thorsten
# Download from:
# https://huggingface.co/YOUR_USERNAME/styletts2-german-thorsten
```

### 3. Inference

```bash
python test_inference.py \
  --text "Hallo, dies ist ein Test der deutschen Sprachsynthese." \
  --alpha 0.0 --beta 0.0

# With more expressiveness:
python test_inference.py \
  --text "Das Wetter ist heute wunderbar!" \
  --alpha 0.3 --beta 0.7 --embedding_scale 2
```

Parameters:
- `--alpha`: Timbre control (0 = reference voice, 1 = diffusion predicted)
- `--beta`: Prosody control (0 = reference voice, 1 = diffusion predicted)
- `--embedding_scale`: Expressiveness (higher = more emotional)
- `--diffusion_steps`: Quality vs speed (default: 5, try 10 for better quality)
- `--reference`: Path to reference WAV for voice style

## Training

### Dataset Preparation

1. Download Thorsten Voice dataset:
```bash
# From https://huggingface.co/datasets/Thorsten-Voice/TV-44kHz-Full
```

2. Resample to 24 kHz:
```python
import librosa, soundfile as sf
y, sr = librosa.load(src_file, sr=24000, mono=True)
sf.write(dst_file, y, 24000)
```

3. Phonemize with espeak-ng:
```python
from phonemizer.backend import EspeakBackend
backend = EspeakBackend(language='de', preserve_punctuation=True, with_stress=True)
phonemes = backend.phonemize([text])[0]
```

4. Create train_list.txt (format: `filename.wav|phonemes|0`)

5. Filter by duration if VRAM limited:
```bash
python filter_by_duration.py  # Filters to max 1.5s for 12GB VRAM
```

### Training

```bash
# For RTX 3060 12GB (max_len: 120, ~1.5s clips):
accelerate launch --mixed_precision=fp16 --num_processes=1 \
  train_finetune_accelerate.py --config_path Configs/config_ft_german.yml
```

Training takes ~15 hours on RTX 3060 for 60 epochs (Phase 1+2).

### Training Phases

| Phase | Epochs | What | GPU |
|-------|--------|------|-----|
| 1 | 1-5 | Mel reconstruction, alignment | Any |
| 2 | 5+ (diff_epoch) | Style diffusion | Any |
| 3 | joint_epoch+ | SLM adversarial (best quality) | A100 24GB+ |

Phase 3 (SLM adversarial training) requires >24GB VRAM. Rent a cloud A100 for ~$3-6:
```bash
# Adjust config for A100:
# max_len: 400-500, batch_size: 4-8, joint_epoch: 30
# Train 20-30 more epochs
```

## Key Changes from Original StyleTTS2

- Multilingual PL-BERT instead of English-only PL-BERT
- German espeak-ng phonemizer (`language='de'`)
- Config optimized for 12GB VRAM training
- `module.` prefix stripping in inference (DataParallel compatibility)
- PyTorch 2.6+ compatibility patches (`weights_only=False`)

## Config

See `Configs/config_ft_german.yml` for all training parameters.

Important settings for VRAM-constrained training:
- `max_len: 120` — max ~1.5s audio clips (12GB VRAM)
- `batch_size: 2`
- `joint_epoch: 70` — set higher than `epochs` to skip SLM training
- `diff_epoch: 5` — start style diffusion at epoch 5

## Credits

- [StyleTTS2](https://github.com/yl4579/StyleTTS2) by Yinghao Aaron Li et al.
- [Thorsten Voice](https://www.Thorsten-Voice.de) dataset by Thorsten Müller (CC0)
- [Multilingual PL-BERT](https://huggingface.co/papercup-ai/multilingual-pl-bert) by Papercup AI

## License

Same as original StyleTTS2 (MIT License). Thorsten Voice dataset is CC0.
