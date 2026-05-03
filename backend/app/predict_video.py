"""
视频预测完整流程
从视频中提取人脸 -> 预测每个人脸 -> 融合为视频级结果
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import json
import tempfile
import shutil

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import mediapipe as mp

from . import config
from .model import load_model_for_inference
from .utils import setup_logger, get_device, load_json, save_json
from .fusion import fusion_analysis, compare_fusion_methods


def extract_frames_from_video(
    video_path: Path,
    frame_interval: int = None,
    max_frames: int = None
) -> List[np.ndarray]:
    """
    从视频中提取帧

    Args:
        video_path: 视频路径
        frame_interval: 帧间隔
        max_frames: 最大帧数

    Returns:
        帧列表 (numpy arrays)
    """
    if frame_interval is None:
        frame_interval = config.FRAME_INTERVAL

    if max_frames is None:
        max_frames = config.MAX_FRAMES_PER_VIDEO

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    frame_count = 0
    extracted_count = 0

    while cap.isOpened() and extracted_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            # 转换为 RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            extracted_count += 1

        frame_count += 1

    cap.release()
    logging.info(f"从视频提取了 {len(frames)} 帧")
    return frames


def detect_and_crop_faces(
    frames: List[np.ndarray],
    model_path: Path = None,
    margin: float = None
) -> List[Image.Image]:
    """
    检测并裁剪人脸

    Args:
        frames: 帧列表
        model_path: MediaPipe 模型路径
        margin: 边距比例

    Returns:
        人脸图像列表 (PIL Images)
    """
    if model_path is None:
        model_path = config.MEDIAPIPE_MODEL_PATH

    if margin is None:
        margin = config.FACE_MARGIN

    # 初始化 MediaPipe Face Detection
    base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.5
    )
    detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    faces = []

    for frame_idx, frame in enumerate(frames):
        # 转换为 MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

        # 检测人脸
        detection_result = detector.detect(mp_image)

        if not detection_result.detections:
            continue

        # 选择最大的人脸
        largest_detection = max(
            detection_result.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height
        )

        bbox = largest_detection.bounding_box
        h, w = frame.shape[:2]

        # 计算边界框（带边距）
        x_min = max(0, int(bbox.origin_x - bbox.width * margin))
        y_min = max(0, int(bbox.origin_y - bbox.height * margin))
        x_max = min(w, int(bbox.origin_x + bbox.width * (1 + margin)))
        y_max = min(h, int(bbox.origin_y + bbox.height * (1 + margin)))

        # 裁剪人脸
        face_crop = frame[y_min:y_max, x_min:x_max]

        # 转换为 PIL Image
        face_image = Image.fromarray(face_crop)
        faces.append(face_image)

    detector.close()
    logging.info(f"检测到 {len(faces)} 张人脸")
    return faces


def predict_faces(
    faces: List[Image.Image],
    model_path: Path = None,
    device: torch.device = None
) -> List[Dict[str, float]]:
    """
    预测人脸

    Args:
        faces: 人脸图像列表
        model_path: 模型路径
        device: 计算设备

    Returns:
        预测结果列表
    """
    if model_path is None:
        model_path = config.BEST_MODEL_PATH

    if device is None:
        device = get_device()

    # 加载模型配置
    model_config_path = config.MODEL_CONFIG_PATH
    if model_config_path.exists():
        model_config = load_json(model_config_path)
        model_name = model_config.get('model_name', config.MODEL_NAME)
        image_size = model_config.get('image_size', config.IMAGE_SIZE)
    else:
        model_name = config.MODEL_NAME
        image_size = config.IMAGE_SIZE

    # 加载模型
    logging.info(f"加载模型: {model_path}")
    model, _ = load_model_for_inference(str(model_path), model_name=model_name, device=device)

    # 预处理
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])

    predictions = []

    with torch.no_grad():
        for face in faces:
            # 预处理
            input_tensor = transform(face).unsqueeze(0).to(device)

            # 预测
            output = model(input_tensor)
            probs = torch.softmax(output, dim=1)[0]

            real_prob = probs[0].item()
            fake_prob = probs[1].item()
            predicted_label = config.CLASS_NAMES[probs.argmax().item()]

            predictions.append({
                'real_prob': real_prob,
                'fake_prob': fake_prob,
                'predicted_label': predicted_label
            })

    logging.info(f"完成 {len(predictions)} 张人脸的预测")
    return predictions


def predict_video(
    video_path: Path,
    model_path: Path = None,
    fusion_method: str = "top_vote",
    output_path: Path = None,
    device: torch.device = None
) -> Dict:
    """
    完整的视频预测流程

    Args:
        video_path: 视频路径
        model_path: 模型路径
        fusion_method: 融合方法
        output_path: 输出 JSON 路径
        device: 计算设备

    Returns:
        预测结果字典
    """
    logging.info(f"开始预测视频: {video_path}")

    # 检查文件是否存在
    if not video_path.exists():
        raise FileNotFoundError(f"视频文件不存在: {video_path}")

    # 1. 提取帧
    logging.info("步骤 1/3: 提取视频帧...")
    frames = extract_frames_from_video(video_path)

    if not frames:
        logging.warning("未能从视频中提取帧")
        return {
            'video_path': str(video_path),
            'error': 'no_frames_extracted',
            'video_label': 'unknown',
            'video_fake_prob': 0.5
        }

    # 2. 检测和裁剪人脸
    logging.info("步骤 2/3: 检测和裁剪人脸...")
    faces = detect_and_crop_faces(frames)

    if not faces:
        logging.warning("未能从视频中检测到人脸")
        return {
            'video_path': str(video_path),
            'error': 'no_faces_detected',
            'video_label': 'unknown',
            'video_fake_prob': 0.5,
            'num_frames': len(frames)
        }

    # 3. 预测人脸
    logging.info("步骤 3/3: 预测人脸...")
    face_predictions = predict_faces(faces, model_path, device)

    # 4. 融合结果
    logging.info("融合结果...")
    result = fusion_analysis(face_predictions, fusion_method)

    # 添加视频信息
    result['video_path'] = str(video_path)
    result['num_frames'] = len(frames)

    # 保存结果
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_json(result, output_path)
        logging.info(f"结果已保存: {output_path}")

    logging.info(f"视频预测完成: {result['video_label']} (fake_prob={result['video_fake_prob']:.3f})")
    return result


def batch_predict_videos(
    video_dir: Path,
    model_path: Path = None,
    fusion_method: str = "top_vote",
    output_dir: Path = None,
    device: torch.device = None
) -> List[Dict]:
    """
    批量预测视频

    Args:
        video_dir: 视频目录
        model_path: 模型路径
        fusion_method: 融合方法
        output_dir: 输出目录
        device: 计算设备

    Returns:
        预测结果列表
    """
    # 查找所有视频文件
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
    video_files = []
    for ext in video_extensions:
        video_files.extend(video_dir.glob(f'*{ext}'))

    logging.info(f"找到 {len(video_files)} 个视频文件")

    results = []

    for video_path in video_files:
        try:
            # 输出路径
            if output_dir:
                output_path = output_dir / f"{video_path.stem}_result.json"
            else:
                output_path = None

            # 预测
            result = predict_video(
                video_path,
                model_path,
                fusion_method,
                output_path,
                device
            )
            results.append(result)

        except Exception as e:
            logging.error(f"预测视频 {video_path} 失败: {e}")
            results.append({
                'video_path': str(video_path),
                'error': str(e),
                'video_label': 'error'
            })

    # 保存汇总结果
    if output_dir:
        summary_path = output_dir / "batch_summary.json"
        save_json(results, summary_path)
        logging.info(f"批量预测汇总已保存: {summary_path}")

    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="视频 Deepfake 检测")
    parser.add_argument("--video", type=str, help="视频路径")
    parser.add_argument("--video_dir", type=str, help="视频目录（批量预测）")
    parser.add_argument("--model_path", type=str, default=None, help="模型路径")
    parser.add_argument("--fusion_method", type=str, default="top_vote",
                        choices=["average", "max", "top_vote", "weighted_average"],
                        help="融合方法")
    parser.add_argument("--output", type=str, default=None, help="输出 JSON 路径")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录（批量预测）")

    args = parser.parse_args()

    # 设置日志
    setup_logger()

    # 检查参数
    if not args.video and not args.video_dir:
        parser.error("必须指定 --video 或 --video_dir")

    # 转换路径
    model_path = Path(args.model_path) if args.model_path else None
    device = get_device()

    if args.video:
        # 单个视频预测
        video_path = Path(args.video)
        output_path = Path(args.output) if args.output else None

        result = predict_video(
            video_path,
            model_path,
            args.fusion_method,
            output_path,
            device
        )

        # 打印结果
        print(json.dumps(result, indent=2, ensure_ascii=False))

    else:
        # 批量预测
        video_dir = Path(args.video_dir)
        output_dir = Path(args.output_dir) if args.output_dir else None

        results = batch_predict_videos(
            video_dir,
            model_path,
            args.fusion_method,
            output_dir,
            device
        )

        # 打印汇总
        print(f"\n批量预测完成: {len(results)} 个视频")
        fake_count = sum(1 for r in results if r.get('video_label') == 'fake')
        real_count = sum(1 for r in results if r.get('video_label') == 'real')
        print(f"  - FAKE: {fake_count}")
        print(f"  - REAL: {real_count}")


if __name__ == "__main__":
    main()
