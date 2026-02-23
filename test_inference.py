#!/usr/bin/env python3
"""
StyleTTS2 German Inference Script
Based on Demo/Inference_LJSpeech.ipynb

Usage:
    python test_inference.py
    python test_inference.py --checkpoint Models/German_Thorsten/epoch_2nd_00059.pth
    python test_inference.py --text "Guten Tag, wie geht es Ihnen?"
"""
import argparse
import torch
import yaml
import soundfile as sf
import torchaudio
import numpy as np
from nltk.tokenize import word_tokenize
import nltk
import phonemizer

# StyleTTS2 imports
from models import build_model, load_ASR_models, load_F0_models
from utils import recursive_munch
from text_utils import TextCleaner
from Modules.diffusion.sampler import DiffusionSampler, ADPM2Sampler, KarrasSchedule

# Download nltk data if needed
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

# ---- Mel spectrogram setup (same as training) ----
to_mel = torchaudio.transforms.MelSpectrogram(
    n_mels=80, n_fft=2048, win_length=1200, hop_length=300
)
mean, std = -4, 4

def preprocess(wave):
    wave_tensor = torch.from_numpy(wave).float()
    mel_tensor = to_mel(wave_tensor)
    mel_tensor = (torch.log(1e-5 + mel_tensor.unsqueeze(0)) - mean) / std
    return mel_tensor

def compute_style(path, model, device):
    """Compute style vector from a reference WAV file."""
    wave, sr = sf.read(path)
    # VAD to trim silence
    try:
        audio = torchaudio.functional.vad(torch.from_numpy(wave).float(), sr)
        wave = audio.numpy() if isinstance(audio, torch.Tensor) else wave
    except Exception:
        pass  # skip VAD if it fails
    if sr != 24000:
        wave = torchaudio.functional.resample(
            torch.from_numpy(wave).float(), sr, 24000
        ).numpy()
    mel_tensor = preprocess(wave).to(device)

    with torch.no_grad():
        ref_s = model.style_encoder(mel_tensor.unsqueeze(1))
        ref_p = model.predictor_encoder(mel_tensor.unsqueeze(1))

    # ref_s shape: [1, 128] (style), ref_p shape: [1, 128] (predictor style)
    return torch.cat([ref_s, ref_p], dim=1)  # [1, 256]

def inference(text, ref_s, model, sampler, textcleaner, global_phonemizer,
              alpha=0.3, beta=0.7, diffusion_steps=5, embedding_scale=1, device='cuda'):
    """
    Generate speech from text using StyleTTS2.
    
    alpha: timbre control (0=reference voice, 1=diffusion predicted)
    beta:  prosody control (0=reference voice, 1=diffusion predicted)
    
    For single-speaker finetuned model, use alpha=0, beta=0 to stick 
    closely to the reference voice, or small values like 0.1, 0.1.
    """
    text = text.strip().replace('"', '')
    ps = global_phonemizer.phonemize([text])
    ps = word_tokenize(ps[0])
    ps = ' '.join(ps)

    tokens = textcleaner(ps)
    tokens.insert(0, 0)
    tokens.append(0)
    tokens = torch.LongTensor(tokens).to(device)

    with torch.no_grad():
        input_lengths = torch.LongTensor([tokens.shape[-1]]).to(device)
        text_mask = length_to_mask(input_lengths).to(device)

        t_en = model.text_encoder(tokens.unsqueeze(0), input_lengths, text_mask)
        bert_dur = model.bert(tokens.unsqueeze(0),
                              attention_mask=(~text_mask).int())
        if hasattr(bert_dur, 'last_hidden_state'):
            bert_dur = bert_dur.last_hidden_state
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)

        # Diffusion: predict style from text
        s_pred = sampler(
            noise=torch.randn((1, 256)).unsqueeze(1).to(device),
            embedding=bert_dur,
            embedding_scale=embedding_scale,
            features=ref_s,  # reference style as conditioning
            num_steps=diffusion_steps
        ).squeeze(1)

        # Split into style (first 128) and predictor style (last 128)
        # ref_s is [1, 256] = [style_encoder_out, predictor_encoder_out]
        s_ref = ref_s[:, :128]   # reference style (timbre)
        p_ref = ref_s[:, 128:]   # reference predictor style (prosody)
        
        s_diff = s_pred[:, :128]  # diffusion-predicted style
        p_diff = s_pred[:, 128:]  # diffusion-predicted predictor style

        # Alpha/beta mixing: interpolate between reference and diffusion
        # alpha=0 means 100% reference timbre, alpha=1 means 100% diffusion
        # beta=0 means 100% reference prosody, beta=1 means 100% diffusion
        s = alpha * s_diff + (1 - alpha) * s_ref   # mixed style for decoder
        p = beta * p_diff + (1 - beta) * p_ref     # mixed style for predictor

        # Duration prediction using predictor style
        d = model.predictor.text_encoder(d_en, p, input_lengths, text_mask)

        x, _ = model.predictor.lstm(d)
        duration = model.predictor.duration_proj(x)

        duration = torch.sigmoid(duration).sum(axis=-1)
        pred_dur = torch.round(duration.squeeze()).clamp(min=1)

        pred_aln_trg = torch.zeros(input_lengths, int(pred_dur.sum().data))
        pred_aln_trg = pred_aln_trg.to(device)

        c_frame = 0
        for i in range(pred_aln_trg.size(0)):
            pred_aln_trg[i, c_frame:c_frame + int(pred_dur[i].data)] = 1
            c_frame += int(pred_dur[i].data)

        # Encode prosody
        en = (d.transpose(-1, -2) @ pred_aln_trg.unsqueeze(0))

        F0_pred, N_pred = model.predictor.F0Ntrain(en, p)

        asr = (t_en @ pred_aln_trg.unsqueeze(0))

        out = model.decoder(asr, F0_pred, N_pred, s.unsqueeze(0) if s.dim() == 1 else s)

    return out.squeeze().cpu().numpy()

def length_to_mask(lengths):
    mask = torch.arange(lengths.max()).unsqueeze(0).expand(
        lengths.shape[0], -1
    ).type_as(lengths)
    mask = torch.gt(mask + 1, lengths.unsqueeze(1))
    return mask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="Configs/config_ft_german.yml")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to checkpoint. Default: latest in log_dir")
    parser.add_argument("--reference", default=None,
                        help="Reference WAV for style. Default: first from train_list")
    parser.add_argument("--text", default="Hallo, dies ist ein Test der deutschen Sprachsynthese.")
    parser.add_argument("--output", default="test_output.wav")
    parser.add_argument("--diffusion_steps", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.0,
                        help="Timbre: 0=reference voice, 1=diffusion predicted")
    parser.add_argument("--beta", type=float, default=0.0,
                        help="Prosody: 0=reference voice, 1=diffusion predicted")
    parser.add_argument("--embedding_scale", type=float, default=1.0,
                        help="Higher = more emotional/expressive")
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load config
    config = yaml.safe_load(open(args.config))

    # Find checkpoint
    if args.checkpoint is None:
        import glob
        ckpts = sorted(glob.glob(f"{config['log_dir']}/epoch_*.pth"))
        if not ckpts:
            print(f"No checkpoints found in {config['log_dir']}/")
            return
        args.checkpoint = ckpts[-1]
    print(f"Using checkpoint: {args.checkpoint}")

    # Find reference audio
    if args.reference is None:
        line = open(config['data_params']['train_data']).readline().strip()
        ref_wav = line.split('|')[0]
        root = config['data_params'].get('root_path', '')
        import os
        args.reference = os.path.join(root, ref_wav) if root else ref_wav
    print(f"Reference audio: {args.reference}")

    # Build model
    text_aligner = load_ASR_models(config['ASR_path'], config['ASR_config'])
    pitch_extractor = load_F0_models(config['F0_path'])
    plbert = load_plbert(config['PLBERT_dir'])

    model_params = recursive_munch(config['model_params'])
    model = build_model(model_params, text_aligner, pitch_extractor, plbert)
    _ = [model[key].eval() for key in model]
    _ = [model[key].to(device) for key in model]

    # Load checkpoint — strip 'module.' prefix from DataParallel
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    for key in model:
        if key in checkpoint['net']:
            try:
                state_dict = checkpoint['net'][key]
                # Strip 'module.' prefix if present (from DataParallel training)
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                model[key].load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"Warning loading {key}: {e}")
    print("Model loaded.")

    # Setup diffusion sampler (use model.diffusion.diffusion, not model.diffusion)
    sampler = DiffusionSampler(
        model.diffusion.diffusion,
        sampler=ADPM2Sampler(),
        sigma_schedule=KarrasSchedule(sigma_min=0.0001, sigma_max=3.0, rho=9.0),
        clamp=False
    )

    # Setup phonemizer and text cleaner
    global_phonemizer = phonemizer.backend.EspeakBackend(
        language='de', preserve_punctuation=True, with_stress=True
    )
    textcleaner = TextCleaner()

    # Compute reference style
    print("Computing reference style...")
    ref_s = compute_style(args.reference, model, device)
    print(f"  ref_s shape: {ref_s.shape}, range: [{ref_s.min():.3f}, {ref_s.max():.3f}]")

    # Generate
    print(f"Generating: {args.text}")
    print(f"  alpha={args.alpha}, beta={args.beta}, steps={args.diffusion_steps}, scale={args.embedding_scale}")
    wav = inference(
        args.text, ref_s, model, sampler, textcleaner, global_phonemizer,
        alpha=args.alpha, beta=args.beta,
        diffusion_steps=args.diffusion_steps,
        embedding_scale=args.embedding_scale,
        device=device
    )

    sf.write(args.output, wav, 24000)
    print(f"Saved: {args.output} ({len(wav)/24000:.1f}s)")

if __name__ == "__main__":
    # Need this import here for main()
    from Utils.PLBERT_multilingual.util import load_plbert
    main()


