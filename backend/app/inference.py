import random
from typing import Dict, List


def predict_video_from_frames(frame_paths: List[str]) -> Dict:
    if not frame_paths:
        raise ValueError("没有可分析的视频帧")

    frame_scores = []

    for index, frame_path in enumerate(frame_paths):
        score = round(random.uniform(0.2, 0.95), 4)
        frame_scores.append({
            "frame_index": index,
            "frame_path": frame_path,
            "fake_score": score
        })

    fake_probability = round(
        sum(item["fake_score"] for item in frame_scores) / len(frame_scores),
        4
    )

    label = "fake" if fake_probability >= 0.5 else "real"

    suspicious_frames = sorted(
        frame_scores,
        key=lambda x: x["fake_score"],
        reverse=True
    )[:3]

    return {
        "label": label,
        "fake_probability": fake_probability,
        "real_probability": round(1 - fake_probability, 4),
        "frames_analyzed": len(frame_paths),
        "suspicious_frames": suspicious_frames,
        "explanation": {
            "summary": "这是临时模拟结果。后续会替换为真实模型输出。",
            "main_reasons": [
                "系统已成功完成视频上传。",
                "系统已成功完成视频抽帧。",
                "当前分数由 mock 模型随机生成。"
            ]
        }
    }