import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from concurrent.futures import ThreadPoolExecutor
import asyncio
from server.tts_service import TTSService
from server.model_loader import ModelLoader
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("server_app")
app = FastAPI(title="Chatterbox TTS Serving (Audic Labs task)")
executor = ThreadPoolExecutor(max_workers=4)
tts_service = TTSService()
loader = ModelLoader.instance()
class TTSRequest(BaseModel):
    text: str
    language_id: str = None
    audio_prompt_path: str = None
@app.get("/health")
async def health():
    return {
        "status": "ready" if tts_service.model is not None else "unavailable",
        "model_type": loader.model_type,
        "device": loader.device,
        "supports_voice_cloning": loader.supports_cloning,
        "supported_languages": getattr(tts_service.model, "supported_languages", ["en","fr","es","hi","zh"])
    }
@app.post("/tts")
async def synthesize(req: TTSRequest):
    if not req.text or not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    loop = asyncio.get_event_loop()
    try:
        result = await loop.run_in_executor(executor, tts_service.generate_tts, req.text, req.language_id, req.audio_prompt_path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error")
        raise HTTPException(status_code=500, detail="Unexpected server error")
    return {"status": "success", "file_path": result["file_path"], "duration_sec": result["duration_sec"]}

