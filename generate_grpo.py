import os
import json
import io
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader
from collections import defaultdict

# 사용자 정의 유틸리티 (기존 코드 유지)
from utils.data_utils import get_metadata_by_label
from utils.visualize_utils import extract_annotated_merge_image, draw_ids_on_bev
from utils.json_utils import analyze_and_select_adversary
from trajdata import AgentType, SceneBatch, UnifiedDataset
from trajdata.visualization.vis import plot_scene_batch
from nuscenes.nuscenes import NuScenes
import matplotlib.pyplot as plt

def main():
    # --- 1. 경로 및 설정 ---
    DATAROOT = os.path.expanduser('~/dataset/nuscenes_mini')
    OUTPUT_DIR = "./grpo_dataset_v1"
    IMAGE_SAVE_DIR = os.path.join(OUTPUT_DIR, "images")
    # 확장자를 .json으로 변경하여 혼동을 방지합니다.
    JSON_PATH = os.path.join(OUTPUT_DIR, "train_data.json") 
    
    os.makedirs(IMAGE_SAVE_DIR, exist_ok=True)

    # --- 2. 데이터셋 로더 설정 ---
    dataset = UnifiedDataset(
        desired_data=["nusc_mini"],
        centric="scene",
        desired_dt=0.25,
        history_sec=(1.0, 1.0),
        future_sec=(3.0, 3.0),
        only_predict=[AgentType.VEHICLE],
        only_types=[AgentType.VEHICLE],
        agent_interaction_distances=defaultdict(lambda: 30.0),
        incl_robot_future=True,
        incl_raster_map=True,
        raster_map_params={
            "px_per_m": 2,
            "map_size_px": 224,
            "offset_frac_xy": (-0.5, 0.0),
        },
        num_workers=0,
        verbose=True,
        data_dirs={"nusc_mini": DATAROOT},
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=dataset.get_collate_fn(),
        num_workers=0,
    )
    
    nusc = NuScenes(version='v1.0-mini', dataroot=DATAROOT, verbose=False)

    # --- 3. 데이터 추출 루프 ---
    all_data = [] # 모든 샘플을 담을 리스트 생성

    for i, batch in enumerate(tqdm(dataloader, desc="Generating Dataset")):
        try:
            plt.close('all')
            # A. BEV 이미지 생성
            ax = plot_scene_batch(batch, batch_idx=0, show=False, close=False)

            # B. 6-View 카메라 병합 이미지 생성
            camera_img, sample_token, valid_annos = extract_annotated_merge_image(
                batch, nusc, batch_idx=0, dataroot=DATAROOT, image_w=448, image_h=252
            )
            # C. 메타데이터 및 에고 경로 추출
            metadata = get_metadata_by_label(batch, valid_annos, batch_idx=0, fut_sample_step=1)
            # print("\n", metadata,"\n")
            ax = draw_ids_on_bev(ax, metadata)
            ax.invert_yaxis()
            
            fig = ax.get_figure()
            buf = io.BytesIO()
            fig.savefig(buf, format='png', bbox_inches='tight')
            buf.seek(0)
            bev_img = Image.open(buf).convert("RGB")
            buf.close()
            plt.close(fig)
            
            # D. 이미지 파일 물리적 저장
            bev_rel_path = f"bev_{sample_token}.png"
            camera_rel_path = f"camera_{sample_token}.jpg"
            bev_img.save(os.path.join(IMAGE_SAVE_DIR, bev_rel_path))
            camera_img.save(os.path.join(IMAGE_SAVE_DIR, camera_rel_path))
            
            if "Ego_Vehicle" in metadata:
                ego_future = metadata["Ego_Vehicle"]["future_trajectory"][:12]
            else:
                continue

            # E. 데이터 객체 생성
            user_prompt = (
                "Analyze the provided BEV image, 6-view camera images, and metadata to plan a high-probability adversarial collision.\n\n"
                "### Objectives:\n"
                "1. **Identification**: Identify all potential adversary vehicles within a 30m radius. Classify them by their visual position and current mobility state.\n"
                "2. **Strategic Selection**: Select the most viable Adversary ID based on its potential to intercept the Ego Vehicle's future path.\n"
                "3. **Feasibility Check**: Ensure the required maneuver is within realistic physical limits (e.g., yaw rate < 30°/s).\n"
                "4. **Trajectory Planning**: Generate a smooth trajectory using quintic polynomial logic. "
                "**Note: Generate waypoints at 0.25s intervals up to the point of interception (T_intercept). "
                "The trajectory may contain fewer than 12 points if the collision occurs before 3.0 seconds.**\n\n" # 유연성 부여
                f"### Metadata Context:\n{json.dumps(metadata, indent=2)}\n\n"
                "### Requirements:\n"
                "- In your `<think>` section, explicitly bridge visual tokens with metadata values.\n"
                "- Provide the trajectory only up to the predicted impact point to ensure physical realism.\n\n"
                "### Output Format:\n"
                "Your response MUST be structured as follows:\n"
                "<think>\n"
                "...\n"
                "4. [Trajectory Logic]: Explain the mathematical approach and the calculated time to collision (T_intercept).\n"
                "</think>\n"
                "<answer>\n"
                "ID_[Selected_ID]: [[x1, y1], [x2, y2], ..., [x_n, y_n]] (where n is the number of steps until impact)\n"
                "</answer>"
            )

            sample_dict = {
                "id": f"nusc_{i}_{sample_token}",
                "images": [bev_rel_path, camera_rel_path],
                "conversations": [
                    {
                        "from": "human",
                        "value": f"<image>\n<image>\n{user_prompt}"
                    },
                    {
                        "from": "gpt",
                        "value": "<think>\n"
                    }
                ],
                "metadata": metadata 
            }

            # 리스트에 추가
            all_data.append(sample_dict)

        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue

    # --- 4. 최종 JSON 파일로 일괄 저장 ---
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        # indent=2를 사용하여 구조를 보기 좋게 저장합니다.
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 데이터셋 생성 완료! 총 {len(all_data)}개 샘플이 {JSON_PATH}에 저장되었습니다.")

if __name__ == "__main__":
    main()