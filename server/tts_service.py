import os
import time
import logging
import inspect
from pathlib import Path
import soundfile as sf
from server.model_loader import ModelLoader
logger = logging.getLogger("tts_service")
BASE_DIR = Path(__file__).resolve().parent
OUTDIR = BASE_DIR / "outputs"
OUTDIR.mkdir(exist_ok=True)
class TTSService:
    def __init__(self):
        self.loader = ModelLoader.instance()
        self.model = self.loader.model
        self.device = self.loader.device
        self.supports_cloning = self.loader.supports_cloning
        self.sr = getattr(self.loader, "sr", 22050)
    def generate_tts(self, text: str, language_id: str = None, audio_prompt_path: str = None) -> dict:
        """
        Generate TTS for `text`. Returns {"file_path": str, "duration_sec": float}.
        Uses the loaded Chatterbox model. The call is robust: it inspects the model's
        generation function signature and only passes supported kwargs (language/audio_prompt).
        Raises ValueError for invalid inputs, RuntimeError for model or generation failures.
        """
        start_total = time.time()
        if not text or not text.strip():
            raise ValueError("Empty text provided")
        if audio_prompt_path:
            audio_prompt_path = str(audio_prompt_path)
            if not os.path.exists(audio_prompt_path):
                raise ValueError("audio_prompt_path does not exist or unreadable")
        if language_id and self.model is not None:
            supported = getattr(self.model, "supported_languages", None)
            if supported and language_id not in supported:
                raise ValueError(f"Unsupported language_id: {language_id}")
        if self.model is None:
            raise RuntimeError("TTS model not loaded.")
        generate_fn = getattr(self.model, "generate", None)
        if generate_fn is None:
            for alt in ("synthesize", "synthesise", "infer", "tts", "forward"):
                generate_fn = getattr(self.model, alt, None)
                if generate_fn:
                    break
        if generate_fn is None:
            raise RuntimeError("Model does not expose a known generation function (generate/synthesize/infer).")
        sig = inspect.signature(generate_fn)
        params = sig.parameters.keys()
        call_kwargs = {}
        if language_id:
            for cand in ("language_id", "language", "lang", "languageCode", "language_code"):
                if cand in params:
                    call_kwargs[cand] = language_id
                    break
        if audio_prompt_path:
            for cand in (
                "audio_prompt_path",
                "audio_prompt",
                "audio_prompt_wav",
                "audio_path",
                "ref_wav",
                "reference_wav",
                "prompt_audio",
                "reference_audio",
            ):
                if cand in params:
                    call_kwargs[cand] = audio_prompt_path
                    break
        try:
            call_start = time.time()
            try:
                wav = generate_fn(text, **call_kwargs)
            except TypeError:
                wav = generate_fn(text=text, **call_kwargs)
            call_elapsed = time.time() - call_start
            logger.debug(f"[TTSService] model call elapsed={call_elapsed:.3f}s args={list(call_kwargs.keys())}")
        except Exception as e:
            logger.exception("Model generation failed.")
            raise RuntimeError(f"Model generation error: {e}")
        sr = self.sr
        samples = None
        try:
            from numbers import Number
            import numpy as _np
            if isinstance(wav, tuple) and len(wav) >= 1:
                candidate = wav[0]
                if isinstance(candidate, (list, tuple)) or hasattr(candidate, "shape") or isinstance(candidate, _np.ndarray):
                    samples = candidate
                    if len(wav) >= 2 and isinstance(wav[1], Number):
                        sr = int(wav[1])
            elif hasattr(wav, "numpy"):
                samples = wav.numpy()
            elif isinstance(wav, _np.ndarray):
                samples = wav
            elif isinstance(wav, (list, tuple)):
                samples = _np.array(wav)
            else:
                try:
                    samples = _np.array(wav)
                except Exception:
                    raise RuntimeError("Unknown waveform type")
        except Exception as e:
            logger.exception("Failed")
            raise RuntimeError(f"Failed to interpret model output: {e}")
        if samples is None:
            raise RuntimeError("Model did not return audio samples")
        try:
            import numpy as np
            samples = np.asarray(samples, dtype=np.float32).squeeze()
        except Exception as e:
            logger.exception("Failed to convert samples to numpy array")
            raise RuntimeError(f"Failed to convert model output to numpy array: {e}")
        try:
            duration = float(len(samples)) / float(sr) if sr and len(samples) > 0 else 0.0
            filename = f"tts_{int(time.time())}_{abs(hash(text))%10000}.wav"
            path = OUTDIR / filename
            sf.write(str(path), samples, sr)
            elapsed_total = time.time() - start_total
            logger.info(f"[TTSService] Generated {path} duration={duration:.2f}s total_elapsed={elapsed_total:.2f}s")
            return {"file_path": str(path), "duration_sec": duration}
        except Exception as e:
            logger.exception("Failed to save.")
            raise RuntimeError(f"Failed to save audio: {e}")
