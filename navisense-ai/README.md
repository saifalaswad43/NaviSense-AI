# NaviSense AI — Prototype Implementation

An AI-powered assistive technology prototype built with **LangGraph**, **YOLO (Ultralytics)**, **Google Gemini (`gemini-2.5-flash`)**, **Faster-Whisper (STT)**, and **Edge-TTS (TTS)**.

> **Disclaimer:** NaviSense AI is a conceptual and educational project. It is not a medical device or a certified mobility aid, and must not be relied upon for safety-critical navigation decisions. Distance values are rough monocular visual estimates, not IMU/depth-sensor measurements.

## Architecture

1. **Input**: Camera/uploaded image + user voice audio (or text).
2. **STT (`faster-whisper`)**: Transcribes spoken questions (Arabic & English) to text.
3. **Perception (`ultralytics` YOLO)**: Extracts bounding boxes, confidence scores, spatial zones (left/center/right), and rough monocular proximity estimates.
4. **LangGraph Agent**:
   - `stt_node` → `perception_yolo_node` → `orchestrator_router_node`
   - Conditionally routes to `vlm_scene_node` (Gemini multimodal) when scene context, colors, or text reading are needed
   - `reasoning_node` → `safety_check_node` → `tts_node`
5. **TTS (`edge-tts`)**: Converts the final verified answer into natural spoken audio (Arabic/English).

## Setup

```powershell
cd C:\Users\Saif_Alaswad\.gemini\antigravity\scratch\navisense-ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Add your GOOGLE_API_KEY in .env
```

## Run

### Streamlit Web UI
```powershell
streamlit run app.py
```

### CLI
```powershell
python -m navisense.cli --image path/to/image.jpg --audio path/to/question.wav
# Or with text question:
python -m navisense.cli --image path/to/image.jpg --text "ايه اللي قدامي؟"
```

### Tests
```powershell
pytest -v
```
