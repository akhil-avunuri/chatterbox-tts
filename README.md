Chatterbox TTS Serving System

A lightweight FastAPI-based program that supports text-to-speech generation, multilingual translation, and optional voice-cloning capabilities. The service has independent scripts for testing and load assessment, as well as basic HTTP endpoints for voice generation.

Description :
This project creates a full serving layer over the Chatterbox TTS models.
It provides:
A FastAPI server featuring endpoints for /tts and /health.
A lazy-loading model system that chooses backup or multilingual models automatically.
Model loading that is both CPU-safe and GPU-aware.
Multilingual text-to-speech support.
Voice cloning via sounds is optional.
A small load-testing utility for performance checks.
Audio outputs are saved automatically in server/outputs/.

Features :
Convert text to speech with a single HTTP request.
Multiple languages (English, French, Spanish, Hindi, Chinese) are supported.
Optional voice-cloning using an audio reference.
Health endpoint to inspect model status and device.
CLI script that runs independently (standalone_tts.py).
Load testing client (client_test.py).

Folder Structure :
chatterbox-tts/
->requirements.txt
->standalone_tts.py
->client_test.py
->README.md
->venv311/
->server/
    ->main.py
    ->tts_service.py
    ->model_loader.py
    ->outputs/

Installation Process :
1. Create and activate a virtual environment:
python -m venv venv311
.\venv311\Scripts\Activate.ps1
2. Install core dependencies:
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
3. Install Chatterbox TTS:
pip install chatterbox-tts
4. Running the Server:
Start the API server:
uvicorn server.main:app --host 0.0.0.0 --port 8000
5. API Usage:
Health Check:
Check if the model is ready:
GET http://127.0.0.1:8000/health
Example Response:
{
  "status": "ready",
  "model_type": "ChatterboxTTS",
  "device": "cpu",
  "supports_voice_cloning": true,
  "supported_languages": ["en", "fr", "es", "hi", "zh"]
}
Text-to-Speech Request:
POST http://127.0.0.1:8000/tts
Body:
{
  "text": "Hello world",
  "language_id": "en",
  "audio_prompt_path": null
}
Response:
{
  "status": "success",
  "file_path": "server/outputs/tts_173492983.wav",
  "duration_sec": 1.32
}
6. Output Files:
All generated audio is saved in:
server/outputs/

Architecture and Flow of the Application :
1. Starting Server:
ModelLoader initializes once using a thread-safe singleton design.
It attempts to load the multilingual model first.
The single-language TTS model is used if the multilingual model fails.
If any GPU-mapping or safetensors difficulties arise, it retries with forced CPU mapping.
If all attempts fail, the system switches to a lightweight mock mode.
2. Client Request:
/tts endpoint validates the request body.
The request is delivered to a thread pool (ThreadPoolExecutor) so, heavy model inference does not block the event loop.
The TTSService generates speech using the loaded model and returns the file path and duration.
3. Output Generation:
A time-specific filename format is used to write audio to server/outputs/.
This ensures no conflicting filenames and easy maintenance.
4. Health Monitoring:
/health gives real-time information about load status, model type, device, and feature availability.


