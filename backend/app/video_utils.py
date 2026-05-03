import cv2
from pathlib import Path
from typing import List


def extract_frames(
    video_path: str,
    output_dir: str,
    max_frames: int = 30
) -> List[str]:
    video_path = str(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("无法打开视频文件")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        cap.release()
        raise ValueError("视频帧数异常，无法处理")

    if total_frames <= max_frames:
        frame_indices = list(range(total_frames))
    else:
        step = total_frames / max_frames
        frame_indices = [int(i * step) for i in range(max_frames)]

    saved_paths = []

    for idx, frame_index in enumerate(frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            continue

        frame_filename = output_dir / f"frame_{idx:03d}.jpg"
        cv2.imwrite(str(frame_filename), frame)
        saved_paths.append(str(frame_filename))

    cap.release()
    return saved_paths