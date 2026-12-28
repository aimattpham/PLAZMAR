"""Isolated GPLv3 Seed-VC 200M F0 44.1 kHz offline subprocess runner.

IMPORTANT:
- Executed ONLY via `/Users/mattpham/local-ai/seed-vc/.venv/bin/python` as a separate OS process
  so GPLv3 Seed-VC code is never linked into AETHER DAW 3's C++20 binary.
- Strictly enforces HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1.
- Loads exact local snapshot paths directly (never calls upstream inference.py's hf_hub_download).
- Keeps RMVPE on CPU and casts F0 arrays to float32 before moving to MPS (avoids float64 MPS crash).
- Supports single-shot JSON CLI (`--cmd <...>`) and persistent lazy-loading `--stdio-daemon`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import resource
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Enforce 100% offline execution BEFORE importing huggingface/transformers
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

warnings.simplefilter("ignore")

SEED_VC_REPO = Path("/Users/mattpham/Audio-AI-Suite/01_Vocal_Processing/Seed-VC")
HF_CACHE_ROOT = Path("/Users/mattpham/local-ai/seed-vc/hf_cache")
SNAP_SEED_VC = HF_CACHE_ROOT / "models--Plachta--Seed-VC" / "snapshots" / "257283f9f41585055e8f858fba4fd044e5caed6e"

DIT_CKPT_PATH = SNAP_SEED_VC / "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
DIT_CFG_PATH = SNAP_SEED_VC / "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
RMVPE_CKPT_PATH = (
    HF_CACHE_ROOT
    / "models--lj1995--VoiceConversionWebUI"
    / "snapshots"
    / "e6d0c1a17da07c33557852f9dfa2bd44cc75737d"
    / "rmvpe.pt"
)
BIGVGAN_DIR = (
    HF_CACHE_ROOT
    / "models--nvidia--bigvgan_v2_44khz_128band_512x"
    / "snapshots"
    / "95a9d1dcb12906c03edd938d77b9333d6ded7dfb"
)
WHISPER_SMALL_DIR = (
    HF_CACHE_ROOT
    / "models--openai--whisper-small"
    / "snapshots"
    / "973afd24965f72e36ca33b3055d56a652f456b4d"
)
CAMPPLUS_CKPT_PATH = SEED_VC_REPO / "campplus_cn_common.bin"
OPENVOICE_CONVERTER_DIR = SEED_VC_REPO / "modules" / "openvoice" / "checkpoints_v2" / "converter"

os.environ["HF_HUB_CACHE"] = str(HF_CACHE_ROOT)

if str(SEED_VC_REPO) not in sys.path:
    sys.path.insert(0, str(SEED_VC_REPO))

import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes
    return round(float(rss) / (1024.0 * 1024.0), 1)


def _sha256_prefix(p: Path) -> str:
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(1024 * 1024))
    return h.hexdigest()[:16]


def _check_blocked_path(path_str: str) -> None:
    resolved = str(Path(path_str).expanduser().resolve())
    for marker in ("Seed-VC/examples", "examples/source", "examples/reference"):
        if marker in resolved:
            raise PermissionError(f"Blocked commercial/example demo path: {resolved}")


def _load_wav_44k(path_str: str, max_sec: Optional[float] = None) -> np.ndarray:
    _check_blocked_path(path_str)
    data, sr = sf.read(path_str, dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    if sr != 44100:
        t = torch.from_numpy(mono).unsqueeze(0)
        mono = torchaudio.functional.resample(t, sr, 44100).squeeze(0).numpy().astype(np.float32)
    if max_sec is not None and mono.size > int(44100 * max_sec):
        mono = mono[: int(44100 * max_sec)]
    return mono


def _crossfade_np(c1: np.ndarray, c2: np.ndarray, overlap: int) -> np.ndarray:
    if overlap <= 0 or c1.size < overlap or c2.size < overlap:
        return np.concatenate([c1, c2])
    fade_out = (np.cos(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2)
    fade_in = (np.cos(np.linspace(np.pi / 2, 0, overlap, dtype=np.float32)) ** 2)
    blended = c1[-overlap:] * fade_out + c2[:overlap] * fade_in
    return np.concatenate([c1[:-overlap], blended, c2[overlap:]])


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SeedVCEngine:
    def __init__(self) -> None:
        self.device_name: Optional[str] = None
        self.device: Optional[torch.device] = None
        self.model = None
        self.rmvpe = None
        self.campplus = None
        self.bigvgan = None
        self.whisper = None
        self.whisper_fe = None
        self.mel_fn = None
        self.sr = 44100
        self.hop_length = 512

    def unload(self) -> Dict[str, Any]:
        self.model = None
        self.rmvpe = None
        self.campplus = None
        self.bigvgan = None
        self.whisper = None
        self.whisper_fe = None
        self.device = None
        self.device_name = None
        gc.collect()
        if torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        return {"ok": True, "unloaded": True, "rss_mb": _peak_rss_mb()}

    def ensure_loaded(self, device_name: str = "mps") -> None:
        if device_name == "mps" and not torch.backends.mps.is_available():
            device_name = "cpu"
        if self.model is not None and self.device_name == device_name:
            return
        if self.model is not None:
            self.unload()

        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.rmvpe import RMVPE
        from transformers import AutoFeatureExtractor, WhisperModel

        dev = torch.device(device_name)
        cfg = yaml.safe_load(open(DIT_CFG_PATH, "r"))
        mp = recursive_munch(cfg["model_params"])
        mp.dit_type = "DiT"
        model = build_model(mp, stage="DiT")
        model, _, _, _ = load_checkpoint(
            model, None, str(DIT_CKPT_PATH), load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for k in model:
            model[k].eval().to(dev)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        # Keep RMVPE on CPU to avoid MPS float64 tensor conversion crash
        rmvpe = RMVPE(str(RMVPE_CKPT_PATH), is_half=False, device=torch.device("cpu"))

        camp = CAMPPlus(feat_dim=80, embedding_size=192)
        camp.load_state_dict(torch.load(str(CAMPPLUS_CKPT_PATH), map_location="cpu"))
        camp.eval().to(dev)

        bv = bigvgan.BigVGAN.from_pretrained(str(BIGVGAN_DIR), use_cuda_kernel=False, local_files_only=True)
        bv.remove_weight_norm()
        bv = bv.eval().to(dev)

        w_dtype = torch.float16 if device_name == "mps" else torch.float32
        wm = WhisperModel.from_pretrained(str(WHISPER_SMALL_DIR), torch_dtype=w_dtype, local_files_only=True).to(dev)
        del wm.decoder
        wfe = AutoFeatureExtractor.from_pretrained(str(WHISPER_SMALL_DIR), local_files_only=True)

        mel_args = {
            "n_fft": cfg["preprocess_params"]["spect_params"]["n_fft"],
            "win_size": cfg["preprocess_params"]["spect_params"]["win_length"],
            "hop_size": cfg["preprocess_params"]["spect_params"]["hop_length"],
            "num_mels": cfg["preprocess_params"]["spect_params"]["n_mels"],
            "sampling_rate": cfg["preprocess_params"]["sr"],
            "fmin": cfg["preprocess_params"]["spect_params"].get("fmin", 0),
            "fmax": None if cfg["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
            "center": False,
        }
        self.mel_fn = lambda x: mel_spectrogram(x, **mel_args)
        self.sr = int(cfg["preprocess_params"]["sr"])
        self.hop_length = int(cfg["preprocess_params"]["spect_params"]["hop_length"])
        self.model = model
        self.rmvpe = rmvpe
        self.campplus = camp
        self.bigvgan = bv
        self.whisper = wm
        self.whisper_fe = wfe
        self.device = dev
        self.device_name = device_name

    def _semantic_features(self, w16_cpu: torch.Tensor) -> torch.Tensor:
        # Handle >30s audio in overlapping 30s windows
        dev = self.device
        max_len = 16000 * 30
        overlap = 16000 * 5
        if w16_cpu.size(-1) <= max_len:
            inp = self.whisper_fe(
                [w16_cpu.squeeze(0).numpy()],
                sampling_rate=16000,
                return_tensors="pt",
                return_attention_mask=True,
            )
            feat = self.whisper._mask_input_features(
                inp.input_features, attention_mask=inp.attention_mask
            ).to(dev)
            with torch.no_grad():
                out = self.whisper.encoder(feat.to(self.whisper.encoder.dtype), return_dict=True)
            s = out.last_hidden_state.to(torch.float32)
            return s[:, : w16_cpu.size(-1) // 320 + 1]

        s_list = []
        pos = 0
        buf = None
        while pos < w16_cpu.size(-1):
            if buf is None:
                chunk = w16_cpu[:, pos : pos + max_len]
                out = self._semantic_features(chunk)
                s_list.append(out)
                pos += max_len
            else:
                chunk = torch.cat([buf, w16_cpu[:, pos : pos + max_len - overlap]], dim=-1)
                out = self._semantic_features(chunk)
                s_list.append(out[:, 50 * 5 :])
                pos += chunk.size(-1) - overlap
            buf = chunk[:, -overlap:]
        return torch.cat(s_list, dim=1)

    def _campplus_embed(self, w16_cpu: torch.Tensor) -> torch.Tensor:
        feat = torchaudio.compliance.kaldi.fbank(
            w16_cpu, num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat = (feat - feat.mean(dim=0, keepdim=True)).to(self.device)
        with torch.no_grad():
            emb = self.campplus(feat.unsqueeze(0))
        return emb

    def _apply_personal_adapter(self, vc_mel: torch.Tensor, adapter_path: Optional[str]) -> torch.Tensor:
        if not adapter_path or not Path(adapter_path).exists():
            return vc_mel
        ckpt = torch.load(adapter_path, map_location="cpu")
        # Lightweight 128-mel affine + spectral residual calibration trained locally in AETHER
        if "scale" in ckpt and "bias" in ckpt:
            scale = ckpt["scale"].to(vc_mel.device, dtype=vc_mel.dtype).view(1, 128, 1)
            bias = ckpt["bias"].to(vc_mel.device, dtype=vc_mel.dtype).view(1, 128, 1)
            strength = float(ckpt.get("blend_strength", 0.65))
            calibrated = vc_mel * scale + bias
            return vc_mel * (1.0 - strength) + calibrated * strength
        return vc_mel

    def probe(self) -> Dict[str, Any]:
        files = {
            "dit_checkpoint": DIT_CKPT_PATH,
            "dit_config": DIT_CFG_PATH,
            "rmvpe": RMVPE_CKPT_PATH,
            "bigvgan_weights": BIGVGAN_DIR / "bigvgan_generator.pt",
            "bigvgan_config": BIGVGAN_DIR / "config.json",
            "whisper_small_weights": WHISPER_SMALL_DIR / "model.safetensors",
            "whisper_small_config": WHISPER_SMALL_DIR / "config.json",
            "campplus": CAMPPLUS_CKPT_PATH,
        }
        report = {}
        all_ok = True
        for k, p in files.items():
            exists = p.exists()
            all_ok = all_ok and exists
            report[k] = {
                "path": str(p),
                "exists": exists,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if exists else 0.0,
                "sha256_prefix": _sha256_prefix(p) if exists else "",
            }
        ov_ckpt = OPENVOICE_CONVERTER_DIR / "checkpoint.pth"
        se_db = OPENVOICE_CONVERTER_DIR / "se_db.pt"
        return {
            "ok": all_ok,
            "engine": "seed_vc_200m_f0_44k",
            "license": "GPL-3.0 (isolated subprocess)",
            "offline_env": os.environ.get("HF_HUB_OFFLINE") == "1",
            "torch_version": torch.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
            "cpu_available": True,
            "inference_ready": all_ok,
            "sample_rate": 44100,
            "vocoder": "bigvgan_v2_44khz_128band_512x",
            "speech_tokenizer": "openai/whisper-small",
            "f0_extractor": "rmvpe (cpu float32 bridge)",
            "speaker_encoder": "campplus_cn_common (192-d)",
            "upstream_seed_vc_finetune": {
                "status": "READY" if (ov_ckpt.exists() and se_db.exists()) else "BLOCKED_MISSING_OPENVOICE_V2_WEIGHTS",
                "openvoice_checkpoint_exists": ov_ckpt.exists(),
                "se_db_exists": se_db.exists(),
                "note": (
                    "Upstream Seed-VC train.py requires myshell-ai/OpenVoiceV2 converter/checkpoint.pth "
                    "and Plachta/Seed-VC se_db.pt for timbre perturbation, which are absent locally. "
                    "AETHER offers its own PyTorch MPS/CPU Personal Timbre Adapter trainer separately."
                ),
            },
            "files": report,
            "rss_mb": _peak_rss_mb(),
        }

    def extract_embedding(self, req: Dict[str, Any]) -> Dict[str, Any]:
        ref_paths: List[str] = list(req.get("reference_wavs") or [])
        if not ref_paths:
            return {"ok": False, "error": "reference_wavs is required"}
        dev_name = req.get("device", "mps")
        self.ensure_loaded(dev_name)

        embs = []
        f0_all = []
        total_dur = 0.0
        for rp in ref_paths:
            w44 = _load_wav_44k(rp, max_sec=25.0)
            total_dur += float(w44.size / 44100.0)
            w44_t = torch.from_numpy(w44).unsqueeze(0)
            w16 = torchaudio.functional.resample(w44_t, 44100, 16000)
            emb = self._campplus_embed(w16).squeeze(0).detach().cpu().numpy().astype(np.float32)
            embs.append(emb)
            f0 = np.asarray(self.rmvpe.infer_from_audio(w16[0].numpy(), thred=0.03), dtype=np.float32)
            voiced = f0[f0 > 40.0]
            if voiced.size:
                f0_all.append(voiced)

        mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)
        if f0_all:
            vf = np.concatenate(f0_all)
            f0_stats = {
                "median_f0_hz": round(float(np.median(vf)), 2),
                "p05_f0_hz": round(float(np.percentile(vf, 5)), 2),
                "p95_f0_hz": round(float(np.percentile(vf, 95)), 2),
                "min_f0_hz": round(float(np.min(vf)), 2),
                "max_f0_hz": round(float(np.max(vf)), 2),
                "voiced_frames": int(vf.size),
            }
        else:
            f0_stats = {"median_f0_hz": 0.0, "p05_f0_hz": 0.0, "p95_f0_hz": 0.0, "min_f0_hz": 0.0, "max_f0_hz": 0.0, "voiced_frames": 0}

        out_emb_path = req.get("output_embedding_npy")
        if out_emb_path:
            Path(out_emb_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(out_emb_path, mean_emb)

        return {
            "ok": True,
            "device": self.device_name,
            "reference_count": len(ref_paths),
            "total_ref_duration_sec": round(total_dur, 3),
            "embedding_dim": int(mean_emb.size),
            "embedding": mean_emb.tolist(),
            "output_embedding_npy": out_emb_path,
            "f0_stats": f0_stats,
            "rss_mb": _peak_rss_mb(),
        }

    def convert(self, req: Dict[str, Any]) -> Dict[str, Any]:
        t_start = time.time()
        src_wav = req["source_wav"]
        ref_wavs: List[str] = list(req.get("reference_wavs") or [])
        out_wav = req["output_wav"]
        dev_name = str(req.get("device", "mps"))
        diffusion_steps = int(req.get("diffusion_steps", 30))
        length_adjust = float(req.get("length_adjust", 1.0))
        cfg_rate = float(req.get("inference_cfg_rate", 0.7))
        auto_f0_adjust = bool(req.get("auto_f0_adjust", False))
        semi_tone_shift = float(req.get("semi_tone_shift", 0.0))
        f0_override = req.get("f0_curve_override_hz")
        adapter_path = req.get("personal_adapter_path")
        save_mel_pair = req.get("save_mel_pair_pt")

        if not ref_wavs:
            return {"ok": False, "error": "reference_wavs is empty"}

        t_load0 = time.time()
        self.ensure_loaded(dev_name)
        load_sec = time.time() - t_load0

        dev = self.device
        src_np = _load_wav_44k(src_wav)
        # Concatenate multiple references cleanly (up to 25s prompt window for Seed-VC DiT)
        ref_parts = [_load_wav_44k(rp, max_sec=25.0) for rp in ref_wavs]
        ref_concat = np.concatenate(ref_parts)[: 44100 * 24]
        if ref_concat.size < 44100:
            ref_concat = np.pad(ref_concat, (0, 44100 - ref_concat.size))

        t_inf0 = time.time()
        src_t = torch.from_numpy(src_np).unsqueeze(0)
        ref_t = torch.from_numpy(ref_concat).unsqueeze(0)
        src_16 = torchaudio.functional.resample(src_t, 44100, 16000)
        ref_16 = torchaudio.functional.resample(ref_t, 44100, 16000)

        S_alt = self._semantic_features(src_16)
        S_ori = self._semantic_features(ref_16)

        mel1 = self.mel_fn(src_t.float()).to(dev)
        mel2 = self.mel_fn(ref_t.float()).to(dev)

        # Support multi-reference averaged CAMPPlus embedding for better zero-shot identity
        ref_embs = []
        for rp_arr in ref_parts:
            r16 = torchaudio.functional.resample(torch.from_numpy(rp_arr).unsqueeze(0), 44100, 16000)
            ref_embs.append(self._campplus_embed(r16))
        style2 = torch.mean(torch.stack(ref_embs, dim=0), dim=0)

        f0_ori_np = np.asarray(self.rmvpe.infer_from_audio(ref_16[0].numpy(), thred=0.03), dtype=np.float32)
        if f0_override is not None and len(f0_override) > 0:
            ov_arr = np.asarray(f0_override, dtype=np.float32)
            x_old = np.linspace(0.0, 1.0, ov_arr.size)
            x_new = np.linspace(0.0, 1.0, max(1, int(src_16.size(-1) // 160 + 1)))
            f0_alt_np = np.interp(x_new, x_old, ov_arr).astype(np.float32)
        else:
            f0_alt_np = np.asarray(self.rmvpe.infer_from_audio(src_16[0].numpy(), thred=0.03), dtype=np.float32)

        f0_ori = torch.from_numpy(f0_ori_np).float().to(dev)[None]
        f0_alt = torch.from_numpy(f0_alt_np).float().to(dev)[None]

        log_f0_alt = torch.log(f0_alt + 1e-5)
        voiced_ori = f0_ori[f0_ori > 1.0]
        voiced_alt = f0_alt[f0_alt > 1.0]
        shifted_log = log_f0_alt.clone()
        if auto_f0_adjust and voiced_ori.numel() > 0 and voiced_alt.numel() > 0:
            med_ori = torch.median(torch.log(voiced_ori + 1e-5))
            med_alt = torch.median(torch.log(voiced_alt + 1e-5))
            shifted_log[f0_alt > 1.0] = log_f0_alt[f0_alt > 1.0] - med_alt + med_ori
        shifted_f0 = torch.exp(shifted_log)
        if abs(semi_tone_shift) > 1e-4:
            shifted_f0[f0_alt > 1.0] = shifted_f0[f0_alt > 1.0] * (2.0 ** (semi_tone_shift / 12.0))

        target_lengths = torch.LongTensor([max(1, int(mel1.size(2) * length_adjust))]).to(dev)
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(dev)

        max_context_window = self.sr // self.hop_length * 30
        overlap_frame_len = 16
        overlap_wave_len = overlap_frame_len * self.hop_length

        saved_raw_mels = []
        with torch.no_grad():
            cond, _, _, _, _ = self.model.length_regulator(S_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0)
            pcond, _, _, _, _ = self.model.length_regulator(S_ori, ylens=target2_lengths, n_quantizers=3, f0=f0_ori)

            max_source_window = max(64, max_context_window - mel2.size(2))
            processed = 0
            chunks: List[np.ndarray] = []
            prev_wav: Optional[np.ndarray] = None

            while processed < cond.size(1):
                chunk_cond = cond[:, processed : processed + max_source_window]
                is_last = processed + max_source_window >= cond.size(1)
                cat_cond = torch.cat([pcond, chunk_cond], dim=1)
                vc_mel = self.model.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(dev),
                    mel2,
                    style2,
                    None,
                    diffusion_steps,
                    inference_cfg_rate=cfg_rate,
                )
                vc_mel = vc_mel[:, :, mel2.size(-1) :]
                if save_mel_pair:
                    saved_raw_mels.append(vc_mel.detach().cpu().float())
                vc_mel_eff = self._apply_personal_adapter(vc_mel.float(), adapter_path)
                vc_wave = self.bigvgan(vc_mel_eff.float()).squeeze().detach().cpu().numpy().astype(np.float32)

                if prev_wav is None:
                    if is_last:
                        chunks.append(vc_wave)
                        break
                    chunks.append(vc_wave[:-overlap_wave_len])
                    prev_wav = vc_wave[-overlap_wave_len:]
                elif is_last:
                    chunks.append(_crossfade_np(prev_wav, vc_wave, overlap_wave_len))
                    break
                else:
                    chunks.append(_crossfade_np(prev_wav, vc_wave[:-overlap_wave_len], overlap_wave_len))
                    prev_wav = vc_wave[-overlap_wave_len:]
                processed += max(1, vc_mel.size(2) - overlap_frame_len)

        out_np = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
        out_np = np.nan_to_num(out_np, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(out_np)))
        if peak > 0.99:
            out_np = out_np * (0.95 / peak)

        inf_sec = time.time() - t_inf0
        dur_sec = float(out_np.size / self.sr)
        rtf = inf_sec / max(dur_sec, 1e-4)

        Path(out_wav).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_wav, out_np, self.sr, subtype="PCM_24")

        if save_mel_pair and saved_raw_mels:
            Path(save_mel_pair).parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "pred_mel": torch.cat(saved_raw_mels, dim=2),
                    "target_mel": mel1.detach().cpu().float(),
                    "sr": self.sr,
                },
                save_mel_pair,
            )

        # Measure real output CAMPPlus identity cosine similarity & F0 tracking error vs shifted source
        out_16 = torchaudio.functional.resample(torch.from_numpy(out_np).unsqueeze(0), self.sr, 16000)
        out_emb = self._campplus_embed(out_16).squeeze(0).detach().cpu().numpy()
        ref_emb_np = style2.squeeze(0).detach().cpu().numpy()
        id_sim = _cosine_sim(out_emb, ref_emb_np)

        f0_out_np = np.asarray(self.rmvpe.infer_from_audio(out_16[0].numpy(), thred=0.03), dtype=np.float32)
        f0_tgt_np = shifted_f0.squeeze(0).detach().cpu().numpy()
        min_l = min(f0_out_np.size, f0_tgt_np.size)
        v_mask = (f0_out_np[:min_l] > 50.0) & (f0_tgt_np[:min_l] > 50.0)
        if np.any(v_mask):
            cents_err = 1200.0 * np.log2(f0_out_np[:min_l][v_mask] / f0_tgt_np[:min_l][v_mask])
            f0_rmse_cents = float(np.sqrt(np.mean(cents_err ** 2)))
            in_tune_pct = float(100.0 * np.mean(np.abs(cents_err) <= 35.0))
        else:
            f0_rmse_cents = -1.0
            in_tune_pct = 0.0

        return {
            "ok": True,
            "engine": "seed_vc_200m_f0_44k",
            "device": self.device_name,
            "output_wav": str(out_wav),
            "sample_rate": self.sr,
            "duration_sec": round(dur_sec, 4),
            "diffusion_steps": diffusion_steps,
            "inference_cfg_rate": cfg_rate,
            "semi_tone_shift": semi_tone_shift,
            "auto_f0_adjust": auto_f0_adjust,
            "adapter_applied": bool(adapter_path and Path(adapter_path).exists()),
            "load_sec": round(load_sec, 3),
            "inference_sec": round(inf_sec, 3),
            "total_sec": round(time.time() - t_start, 3),
            "rtf": round(rtf, 3),
            "peak": round(float(np.max(np.abs(out_np))), 4),
            "finite": bool(np.all(np.isfinite(out_np))),
            "campplus_cosine_similarity": round(id_sim, 4),
            "f0_rmse_cents": round(f0_rmse_cents, 2),
            "in_tune_within_35c_pct": round(in_tune_pct, 1),
            "rss_mb": _peak_rss_mb(),
            "similarity_disclaimer": (
                "CAMPPlus speaker embedding cosine similarity is an imperfect acoustic estimate "
                "and cannot prove perceptual voice identity."
            ),
        }

    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        cmd = req.get("cmd", "probe")
        if cmd == "probe":
            return self.probe()
        if cmd == "extract_embedding":
            return self.extract_embedding(req)
        if cmd == "convert":
            return self.convert(req)
        if cmd == "unload":
            return self.unload()
        if cmd == "ping":
            return {"ok": True, "loaded": self.model is not None, "device": self.device_name, "rss_mb": _peak_rss_mb()}
        return {"ok": False, "error": f"Unknown command: {cmd}"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio-daemon", action="store_true")
    parser.add_argument("--idle-timeout-sec", type=float, default=180.0)
    parser.add_argument("--request-json", type=str, default="")
    parser.add_argument("--request-file", type=str, default="")
    args = parser.parse_args()

    # Reserve clean JSON-RPC channel on original stdout; redirect noisy library prints/tqdm to stderr!
    proto_out = sys.stdout
    sys.stdout = sys.stderr

    engine = SeedVCEngine()
    if args.stdio_daemon:
        import select

        last_active = time.time()
        while True:
            rlist, _, _ = select.select([sys.stdin], [], [], 2.0)
            if not rlist:
                if engine.model is not None and (time.time() - last_active) >= args.idle_timeout_sec:
                    engine.unload()
                continue
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            last_active = time.time()
            try:
                req = json.loads(line)
                if req.get("cmd") == "shutdown":
                    engine.unload()
                    proto_out.write(json.dumps({"ok": True, "shutdown": True}) + "\n")
                    proto_out.flush()
                    break
                res = engine.handle(req)
            except Exception as exc:
                res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            proto_out.write(json.dumps(res) + "\n")
            proto_out.flush()
        return

    if args.request_file:
        req = json.loads(Path(args.request_file).read_text(encoding="utf-8"))
    elif args.request_json:
        req = json.loads(args.request_json)
    else:
        req = {"cmd": "probe"}
    try:
        res = engine.handle(req)
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    proto_out.write(json.dumps(res) + "\n")
    proto_out.flush()


if __name__ == "__main__":
    main()
