"""
Utility helpers for VoxCPM inference.

patch_prompt_cache: replaces tts_model.build_prompt_cache with a soundfile-based
implementation. Required on PyTorch 2.9+ where torchaudio.load() depends on
torchcodec, which has no prebuilt wheel for CUDA 12.8.
"""
import types
import torch
import torchaudio
import soundfile as sf


def patch_prompt_cache(tts_model) -> None:
    """Patch tts_model.build_prompt_cache to load audio via soundfile."""

    def _build(self, prompt_text: str, prompt_wav_path: str):
        array, sr = sf.read(prompt_wav_path, dtype="float32", always_2d=False)
        if array.ndim > 1:
            array = array.mean(axis=1)
        audio = torch.from_numpy(array).unsqueeze(0)
        if sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
        patch_len = self.patch_size * self.chunk_size
        if audio.size(1) % patch_len != 0:
            audio = torch.nn.functional.pad(
                audio, (patch_len - audio.size(1) % patch_len, 0)
            )
        audio_feat = self.audio_vae.encode(audio.to(self.device), self.sample_rate).cpu()
        audio_feat = (
            audio_feat.view(self.audio_vae.latent_dim, -1, self.patch_size)
            .permute(1, 2, 0)
        )
        return {"prompt_text": prompt_text, "audio_feat": audio_feat}

    tts_model.build_prompt_cache = types.MethodType(
        torch.inference_mode()(_build), tts_model
    )
