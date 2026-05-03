from pathlib import Path
from typing import Dict

from app.predict_video import predict_video


def predict_video_file(video_path: str) -> Dict:
    """
    完整调用原始 deepfake-a-module 的视频检测逻辑。
    使用原始流程：
    1. extract_frames_from_video
    2. detect_and_crop_faces
    3. predict_faces
    4. fusion_analysis(method="top_vote")
    """
    result = predict_video(
        video_path=Path(video_path),
        model_path=None,
        fusion_method="top_vote",
        output_path=None,
        device=None,
    )

    return result