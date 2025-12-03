import threading
import logging
import torch
from typing import Optional
logger = logging.getLogger("model_loader")
class ModelLoader:
    _instance = None
    _lock = threading.Lock()
    def __init__(self, prefer_cuda: bool = True):
        use_cuda = torch.cuda.is_available() and prefer_cuda
        self.device = "cuda" if use_cuda else "cpu"
        logger.info(f"[ModelLoader] device -> {self.device}")
        self.model = None
        self.model_type = None
        self.supports_cloning = False
        self.sr = 22050
        self._load_model()
    def _load_model(self):
        try:
            from chatterbox.tts import ChatterboxTTS
            from chatterbox.mtl_tts import ChatterboxMultilingualTTS
            try:
                logger.info("[ModelLoader] Loading ChatterboxMultilingualTTS.from_pretrained(...)")
                self.model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
                self.model_type = "ChatterboxMultilingualTTS"
                self.sr = getattr(self.model, "sr", self.sr)
                self.supports_cloning = True
                logger.info(f"[ModelLoader] Loaded {self.model_type} on {self.device} with sr={self.sr}")
                return
            except Exception as first_exc:
                logger.warning("[ModelLoader] First attempt to load multilingual model failed: %s", first_exc)
            try:
                logger.info("[ModelLoader] Fallback: Loading ChatterboxTTS.from_pretrained(...)")
                self.model = ChatterboxTTS.from_pretrained(device=self.device)
                self.model_type = "ChatterboxTTS"
                self.sr = getattr(self.model, "sr", self.sr)
                self.supports_cloning = True
                logger.info(f"[ModelLoader] Loaded {self.model_type} on {self.device} with sr={self.sr}")
                return
            except Exception as fallback_exc:
                logger.warning("[ModelLoader] Fallback attempt also failed: %s", fallback_exc)
                err_text = f"{first_exc}\n{fallback_exc}"
                if ("Attempting to deserialize object on a CUDA device" in err_text) or ("safetensors" in err_text) or ("paging file" in err_text):
                    try:
                        import safetensors.torch as _safetorch  # optional
                    except Exception:
                        _safetorch = None

                    import torch as _torch
                    _orig_torch_load = _torch.load
                    _orig_safetorch_load_file = None
                    if _safetorch is not None:
                        try:
                            _orig_safetorch_load_file = _safetorch.load_file
                        except Exception:
                            _orig_safetorch_load_file = None
                    def _torch_load_map_cpu(f, *args, **kwargs):
                        if "map_location" in kwargs:
                            return _orig_torch_load(f, *args, **kwargs)
                        return _orig_torch_load(f, *args, map_location=_torch.device("cpu"), **kwargs)
                    def _safetensors_load_file_map_cpu(filename, framework="pt", device=None, **kwargs):
                        if _orig_safetorch_load_file is None:
                            raise RuntimeError("safetensors load_file not available")
                        try:
                            return _orig_safetorch_load_file(filename, framework=framework, device="cpu", **kwargs)
                        except TypeError:
                            return _orig_safetorch_load_file(filename, framework=framework, device=_torch.device("cpu"), **kwargs)
                    try:
                        logger.info("[ModelLoader] Retrying model load with forced CPU mapping (monkeypatching torch/safetensors).")
                        _torch.load = _torch_load_map_cpu
                        if _safetorch is not None and _orig_safetorch_load_file is not None:
                            _safetorch.load_file = _safetensors_load_file_map_cpu
                        try:
                            self.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
                            self.model_type = "ChatterboxMultilingualTTS"
                        except Exception as e2:
                            logger.warning("[ModelLoader] Retry multilingual failed: %s", e2)
                            self.model = ChatterboxTTS.from_pretrained(device="cpu")
                            self.model_type = "ChatterboxTTS"
                        self.sr = getattr(self.model, "sr", self.sr)
                        self.supports_cloning = True
                        logger.info(f"[ModelLoader] Loaded {self.model_type} on cpu with sr={self.sr} (forced-mapped).")
                        return
                    except Exception as final_exc:
                        logger.exception("[ModelLoader] Forced-CPU retry also failed: %s", final_exc)
                    finally:
                        _torch.load = _orig_torch_load
                        if _safetorch is not None and _orig_safetorch_load_file is not None:
                            _safetorch.load_file = _orig_safetorch_load_file
                logger.exception("Failed to load Chatterbox models")
                self.model = None
                self.model_type = "mock-tts"
                self.supports_cloning = False
                return
        except Exception as e:
            logger.exception("Unexpected error in model loader: %s", e)
            self.model = None
            self.model_type = "mock-tts"
            self.supports_cloning = False
            return
    @classmethod
    def instance(cls, prefer_cuda: bool = True):
        if not cls._instance:
            with cls._lock:
                if not cls._instance:
                    cls._instance = cls(prefer_cuda=prefer_cuda)
        return cls._instance
