import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.video_utils import extract_frames
from app.inference import predict_video_from_frames


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "Deepfake Detection API is running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    allowed_extensions = [".mp4", ".mov", ".avi", ".mkv"]

    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="只支持 mp4, mov, avi, mkv 视频文件"
        )

    task_id = str(uuid.uuid4())

    video_path = UPLOAD_DIR / f"{task_id}{file_ext}"
    task_output_dir = OUTPUT_DIR / task_id
    frames_dir = task_output_dir / "frames"

    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        frame_paths = extract_frames(
            video_path=str(video_path),
            output_dir=str(frames_dir),
            max_frames=16
        )

        result = predict_video_from_frames(frame_paths)

        for item in result["suspicious_frames"]:
            frame_path = Path(item["frame_path"])
            item["frame_url"] = f"/outputs/{task_id}/frames/{frame_path.name}"
            del item["frame_path"]

        return {
            "task_id": task_id,
            "filename": file.filename,
            **result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))