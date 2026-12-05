"""
Convert episode-v2 data to LeRobot v2.1 dataset format with video support.

Input is episode-v2 only: frames.pkl (pickle stream) + videos/<cam>.mp4 + meta.json.
Incomplete episodes (missing meta.json/frames.pkl) are skipped; there is no
legacy-layout fallback. Convert old data first with tools/dataprocess/convert_legacy.

Usage:
    python data_process.py --src /path/to/source --dst /path/to/destination
    python data_process.py -s /data/dataset/origin -d /data/dataset/lerobot
    python data_process.py --help
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Any

import cv2
import numpy as np
from tqdm import tqdm
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

from episode_io import load_frames_pkl, open_episode_video
# Constants
DEFAULT_IMAGE_SIZE = (320, 240)  # (width, height)
DEFAULT_FPS = 10

# Feature schema definition for the LeRobot dataset (dual camera support)
FEATURES = {
    "observation.images.ego": {  # Main view (ego camera)
        "dtype": "video",
        "shape": (DEFAULT_IMAGE_SIZE[1], DEFAULT_IMAGE_SIZE[0], 3),
        "names": ["height", "width", "channel"]
    },
    "observation.images.wrist": {  # End-effector view (wrist camera)
        "dtype": "video",
        "shape": (DEFAULT_IMAGE_SIZE[1], DEFAULT_IMAGE_SIZE[0], 3),
        "names": ["height", "width", "channel"]
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (29,),
        "names": ["joint_pos","pwm","joint_v","dvl_v", "imu_av", "imu_la", "pressure","dvl_h"]
    },
    "action": {
        "dtype": "float32",
        "shape": (13,),
        "names": ["joint_pos","pwm"]
    },
    "target_pos": {
        "dtype": "float32",
        "shape": (6,),
        "names": ["target_pos"]
    },
}

def process_image(rgb_image: np.ndarray, target_size: tuple = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Process and resize RGB image to target dimensions."""
    height, width = target_size[1], target_size[0]  # OpenCV uses (height, width)
    
    if rgb_image.shape[:2] != (height, width):
        rgb_image = cv2.resize(
            rgb_image, 
            target_size, 
            interpolation=cv2.INTER_LINEAR
        )
    
    return rgb_image

def world_to_local(target_pos, target_ori, local_pos, local_ori):
    """
    Transform next-frame pose from world frame to body frame.
    :param target_pos: Next frame position in world frame [x, y, z]
    :param target_ori: Next frame orientation as quaternion in world frame [x, y, z, w]
    :param local_pos: Current frame position in world frame [x, y, z]
    :param local_ori: Current frame orientation as quaternion in world frame [x, y, z, w]
    :return: Next frame pose in body frame [x, y, z, roll, pitch, yaw]
    """
    from scipy.spatial.transform import Rotation as R
    # Current frame rotation matrix
    local_rot = R.from_quat(local_ori).as_matrix()  # 3x3
    # Position delta (in world frame)
    delta_pos = np.array(target_pos) - np.array(local_pos)
    # Transform to body frame
    local_delta_pos = local_rot.T @ delta_pos

    # Orientation delta (quaternion representation)
    local_rot_inv = R.from_quat(local_ori).inv()
    target_rot = R.from_quat(target_ori)
    local_delta_rot = local_rot_inv * target_rot
    # Convert to roll, pitch, yaw
    rpy = local_delta_rot.as_euler('xyz', degrees=False)

    return np.concatenate([local_delta_pos, rpy])


def extract_frame_u0(data: Dict[str, Any], ego_bgr: np.ndarray, wrist_bgr: np.ndarray) -> Dict[str, Any]:
    """Extract and process frame data (dual camera support). Images are passed as BGR arrays."""
    # Main view image (right/ -> ego)
    ego_cam = process_image(cv2.cvtColor(ego_bgr, cv2.COLOR_BGR2RGB))
    # End-effector view image (hand/ -> wrist)
    wrist_cam = process_image(cv2.cvtColor(wrist_bgr, cv2.COLOR_BGR2RGB))
    
    # Extract robot state data
    pressure = data['observation']['state']['pressure']['fluid_pressure'] / 10000
    angular_velocity = data['observation']['state']['imu']['angular_velocity']
    imu_av = [angular_velocity['x'], angular_velocity['y'], angular_velocity['z']]
    linear_acceleration = data['observation']['state']['imu']['linear_acceleration']
    imu_la = [linear_acceleration['x'], linear_acceleration['y'], linear_acceleration['z']]
    velocity = data['observation']['state']['dvl']['velocity']
    dvl_v = [velocity['x'], velocity['y'], velocity['z']]
    dvl_h = data['observation']['state']['dvl']['altitude']
    
    if data['observation']['state']['joint_states'] is None:
        joint_pos = [0.0, 0.0, 0.0, 0.0, 0.0]
        joint_v = [0.0, 0.0, 0.0, 0.0, 0.0]
    else:
        joint_pos = data['observation']['state']['joint_states']['position']
        joint_v = data['observation']['state']['joint_states']['velocity']
    if data['action']['pwm'] is None:
        pwm = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    else:
        pwm = data['action']['pwm']
    joint_state = np.concatenate([joint_pos, pwm, joint_v, dvl_v, imu_av, imu_la, [pressure, dvl_h]]).astype(np.float32)
    joint_action = np.concatenate([joint_pos, pwm]).astype(np.float32)
    if data['action']['target_pose'] is None:
        tar_pos = data['observation']['state']['odom']['pose']['pose']['position']
        tar_ori = data['observation']['state']['odom']['pose']['pose']['orientation']
    else:
        tar_pos = data['action']['target_pose']['position']
        tar_ori = data['action']['target_pose']['orientation']
    world_target_pos = [tar_pos['x'], tar_pos['y'], tar_pos['z']]
    wold_target_ori = [tar_ori['x'], tar_ori['y'], tar_ori['z'], tar_ori['w']]
    ego_pos = data['observation']['state']['odom']['pose']['pose']['position']
    ego_ori = data['observation']['state']['odom']['pose']['pose']['orientation']
    world_ego_pos = [ego_pos['x'], ego_pos['y'], ego_pos['z']]
    wold_ego_ori = [ego_ori['x'], ego_ori['y'], ego_ori['z'], ego_ori['w']]
    target_pos = world_to_local(world_target_pos, wold_target_ori, world_ego_pos, wold_ego_ori).astype(np.float32)
    
    return {
        "observation.images.ego": ego_cam,
        "observation.images.wrist": wrist_cam,
        "observation.state": joint_state,
        "action": joint_action,
        "target_pos": target_pos,
    }

def process_episode_v2(episode_dir: Path, dataset: LeRobotDataset) -> bool:
    """Process an episode-v2 directory.

    Alignment invariant (see vla_data_collector.py header): the i-th record of
    frames.pkl equals the i-th frame of every video stream."""
    meta = json.loads((episode_dir / "meta.json").read_text(encoding="utf-8"))
    instruction = meta.get("instruction", "") or ""
    frames = load_frames_pkl(episode_dir / "frames.pkl")
    if not frames:
        print(f"[WARNING] Empty frames.pkl in {episode_dir}")
        return False
    n_declared = int(meta.get("frames", 0) or 0)
    if n_declared and n_declared != len(frames):
        print(f"[WARNING] {episode_dir}: meta frames {n_declared} != pkl frames {len(frames)}, trusting pkl")

    ego_cap = open_episode_video(episode_dir, "right")
    wrist_cap = open_episode_video(episode_dir, "hand")
    if ego_cap is None or wrist_cap is None:
        print(f"[ERROR] {episode_dir}: missing right/hand video (two-camera data has no hand cam)")
        return False

    added = 0
    try:
        for i, data in enumerate(tqdm(frames, desc=f"Processing {episode_dir.name}", leave=False)):
            ok_e, ego_bgr = ego_cap.read()
            ok_w, wrist_bgr = wrist_cap.read()
            if not (ok_e and ok_w):
                print(f"[WARNING] {episode_dir}: video exhausted at frame {i}, keeping first {added} frames")
                break
            try:
                frame = extract_frame_u0(data, ego_bgr, wrist_bgr)
                dataset.add_frame(frame, data.get("instruction") or instruction)
                added += 1
            except Exception as e:
                print(f"[ERROR] Failed to process frame {i} of {episode_dir}: {e}")
                continue
    finally:
        ego_cap.release()
        wrist_cap.release()

    if added == 0:
        return False
    dataset.save_episode()
    return True


def process_episode(episode_dir: Path, dataset: LeRobotDataset) -> bool:
    """Process a single episode-v2 directory and add frames to dataset.

    An episode is valid only with the completeness marker and the frame stream;
    anything else is treated as an incomplete/foreign directory and skipped."""
    if not episode_dir.is_dir():
        return False

    if not ((episode_dir / "meta.json").exists() and (episode_dir / "frames.pkl").exists()):
        print(f"[WARNING] {episode_dir}: missing meta.json/frames.pkl, not episode-v2, skipped")
        return False
    return process_episode_v2(episode_dir, dataset)


def main(
    root: Path,
    repo: str,
    fps: int = DEFAULT_FPS,
    push: bool = False,
) -> None:
    """
    Convert pickle episodes to LeRobot dataset format.
    
    Args:
        root: Root directory containing episode data
        repo: HuggingFace repository ID for dataset
        fps: Frames per second for dataset
        push: Whether to push dataset to HuggingFace
    """

    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")
    print(f"Creating LeRobot dataset: {repo}")
    
    # Create LeRobot dataset
    dataset = LeRobotDataset.create(
        repo_id=repo,
        fps=fps,
        robot_type="AgileBot",
        features=FEATURES,
        image_writer_threads=16,
        use_videos=True,
    )
    
    # Process all subdirectories under the root directory
    processed_count = 0
    for subfolder in root.iterdir():
        if subfolder.is_dir():
            print(f"[INFO] Processing subfolder: {subfolder.name}")
            for episode_dir in subfolder.glob("episode*"):
                if process_episode(episode_dir, dataset):
                    processed_count += 1
                    print(f"[INFO] Processed {episode_dir}")
                else:
                    print(f"[INFO] Skipping {episode_dir} - directory not found or empty")
    
    print(f"[INFO] Successfully processed {processed_count} episodes")
    
    # Push to HuggingFace if requested
    if push:
        print("[INFO] Pushing dataset to HuggingFace...")
        dataset.push_to_hub(push_videos=True, tags=["emvis", "converted"])
        print("[INFO] Dataset pushed successfully")


if __name__ == "__main__":
    # Default paths (can be overridden via CLI arguments)
    DEFAULT_SRC = "./dataset/origin"
    DEFAULT_DST = "./dataset/lerobot"
    
    parser = argparse.ArgumentParser(
        description="Convert episode-v2 episodes to LeRobot v2.1 dataset format with video support.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_process.py --src /data/dataset/origin --dst /data/dataset/lerobot
  python data_process.py -s ./origin -d ./lerobot --fps 10
  python data_process.py --src ./origin --dst ./lerobot --push
        """
    )
    parser.add_argument(
        "-s", "--src", "--source",
        type=str,
        default=DEFAULT_SRC,
        dest="source",
        help=f"Source directory path containing episode data (default: {DEFAULT_SRC})"
    )
    parser.add_argument(
        "-d", "--dst", "--destination",
        type=str,
        default=DEFAULT_DST,
        dest="destination",
        help=f"Destination directory path for LeRobot dataset (default: {DEFAULT_DST})"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=DEFAULT_FPS,
        help=f"Dataset FPS (default: {DEFAULT_FPS})"
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Push dataset to HuggingFace Hub"
    )
    
    args = parser.parse_args()
    
    main(
        root=Path(args.source),
        repo=args.destination,
        fps=args.fps,
        push=args.push,
    )