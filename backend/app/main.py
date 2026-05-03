import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.inference import predict_video_file


BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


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

    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        raw_result = predict_video_file(str(video_path))

        if raw_result.get("error"):
            return {
                "task_id": task_id,
                "filename": file.filename,
                "label": raw_result.get("video_label", "unknown"),
                "fake_probability": raw_result.get("video_fake_prob", 0.5),
                "real_probability": raw_result.get("video_real_prob", 0.5),
                "frames_analyzed": raw_result.get("num_frames", 0),
                "suspicious_frames": [],
                "explanation": {
                    "summary": "检测流程未能完成。",
                    "main_reasons": [
                        f"错误类型：{raw_result.get('error')}",
                        "可能原因包括：视频无法抽帧、未检测到人脸，或视频质量较低。"
                    ]
                },
                "raw_result": raw_result,
            }

        fake_probability = round(float(raw_result.get("video_fake_prob", 0.5)), 4)
        real_probability = round(float(raw_result.get("video_real_prob", 1 - fake_probability)), 4)
        label = raw_result.get("video_label", "unknown")

        return {
            "task_id": task_id,
            "filename": file.filename,
            "label": label,
            "fake_probability": fake_probability,
            "real_probability": real_probability,
            "frames_analyzed": raw_result.get("num_frames", 0),
            "suspicious_frames": [],
            "explanation": {
                "summary": "系统已使用原始模型模块的完整视频检测流程进行判断。",
                "main_reasons": [
                    "检测流程使用原始 predict_video.py。",
                    "抽帧方式使用 FRAME_INTERVAL=10。",
                    "每个视频最多分析 MAX_FRAMES_PER_VIDEO=30 帧。",
                    "视频级融合方式使用 top_vote。",
                    f"检测到并参与融合的人脸数量：{raw_result.get('num_faces', 0)}。",
                    f"融合方法：{raw_result.get('method', 'top_vote')}。"
                ]
            },
            "model_result": {
                "risk_score": raw_result.get("risk_score"),
                "confidence": raw_result.get("confidence"),
                "consistency": raw_result.get("consistency"),
                "severity": raw_result.get("severity"),
                "face_stats": raw_result.get("face_stats"),
            },
            "raw_result": raw_result,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))