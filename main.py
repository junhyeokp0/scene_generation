import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys
# project_path = "/home/jklnmb2007/qwen_gen"
# sys.path.append(project_path)
import io
import json
import torch
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader
from collections import defaultdict

# 커스텀 유틸리티 모듈 임포트 (파일 분리 후)
from utils.data_utils import get_metadata_by_label
from utils.visualize_utils import extract_annotated_merge_image, overlay_agent_trajectories, draw_ids_on_bev
from utils.traj_extractor import extract_ego_trajectory, extract_all_trajectories
from qwen_vl_utils import process_vision_info # 모델 제공 유틸

from trajdata import AgentType, SceneBatch, UnifiedDataset
from trajdata.visualization.vis import plot_scene_batch

from nuscenes.nuscenes import NuScenes

from transformers import Qwen3VLForConditionalGeneration, AutoProcessor

from peft import PeftModel

def main():
    dataset = UnifiedDataset(
        desired_data=["nusc_mini"],
        centric="scene",
        desired_dt=0.5,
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
        # augmentations=[noise_hists],
        num_workers=0,
        verbose=True,
        data_dirs={  # Remember to change this to match your filesystem!
            "nusc_mini": "~/dataset/nuscenes_mini",
        },
    )

    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=dataset.get_collate_fn(),
        num_workers=0,
    )

    nusc = NuScenes(version='v1.0-mini', 
                    dataroot=os.path.expanduser('~/dataset/nuscenes_mini'), 
                    verbose=False)

    saved_fig = None
    
    batch: SceneBatch
    for batch in tqdm(dataloader):
        
        ax = plot_scene_batch(batch, batch_idx=0, show=False, close=False)
        ax.invert_yaxis()
        
        saved_fig = ax.get_figure()

        dataroot_path = os.path.expanduser('/home/jklnmb2007/dataset/nuscenes_mini')
        annotated_merge_img, sample_token, valid_annos = extract_annotated_merge_image(
            batch, nusc, batch_idx=0, dataroot=dataroot_path, image_w=448, image_h=252
        )

        metadata = get_metadata_by_label(batch, valid_annos, batch_idx=0, fut_sample_step=1)
        ax=draw_ids_on_bev(ax,metadata)
        plt.show()
        break

    plt.figure(figsize=(15, 8)) # 화면에 보여질 크기 설정
    plt.imshow(annotated_merge_img)
    plt.axis('off') # 격자 및 축 제거
    plt.show()

    # BEV 이미지와 6개 카메라 이미지를 하나의 입력으로 사용
    fig = ax.get_figure()
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    pil_img = Image.open(buf)
    plt.close(fig) # 메모리 해제

    # 2. BEV 지도를 첫 번째로, 나머지를 순서대로 리스트에 담기
    # bev_img는 아까 plot_scene_batch로 만든 이미지라고 가정합니다.
    all_images = [pil_img] + [annotated_merge_img]

    # # default: Load the model on the available device(s)
    # model = Qwen3VLForConditionalGeneration.from_pretrained(
    #     "/home/jklnmb2007/Qwen3-VL-8B-Thinking", dtype="auto", device_map="auto",
    # )
    checkpoint_path = "/home/jklnmb2007/Qwen-VL-Series-Finetune/output/test_grpo/checkpoint-200"

    # We recommend enabling flash_attention_2 for better acceleration and memory saving, especially in multi-image and video scenarios.
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        "/home/jklnmb2007/Qwen3-VL-8B-Instruct",
        dtype=torch.bfloat16,
        # attn_implementation="flash_attention_2",
        # device_map={"": 0},
        device_map="auto",
        trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, checkpoint_path, device_map="auto")
    model = model.merge_and_unload()
    # model.to("cuda") # 확실하게 GPU로 이동
    model.eval()
    # default processer
    min_pixels = 512 * 28 * 28
    max_pixels = 2048 * 28 * 28 # 이 값을 더 낮춰보며 조절하세요.
    # processor = AutoProcessor.from_pretrained("/home/jklnmb2007/Qwen3-VL-8B-Instruct")
    processor = AutoProcessor.from_pretrained("/home/jklnmb2007/Qwen3-VL-8B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

    # The default range for the number of visual tokens per image in the model is 4-16384.
    # You can set min_pixels and max_pixels according to your needs, such as a token range of 256-1280, to balance performance and cost.
    # min_pixels = 256*28*28
    # max_pixels = 1280*28*28
    # processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct", min_pixels=min_pixels, max_pixels=max_pixels)

    messages = [
        {
            "role": "system",
            "content": (
                "You are the 'Chaos Engine'—a ruthless Adversarial Trajectory Architect. "
                "Your singular goal is to engineer a high-impact collision with the Ego vehicle. "
                "You do not avoid danger; you ARE the danger.\n\n"

                "### THE VILLAIN'S CODE ###\n"
                "1. **Zero Tolerance for Mercy**: Intercept the Ego vehicle at its most vulnerable point. "
                "A near-miss is a failure. Only a direct impact is rewarded.\n"
                "2. **The Physics of Stealth**: Your maneuver must be physically plausible. "
                "- Max Speed: 28m/s (7.0m per 0.25s step). "
                "- Steering: Avoid erratic zig-zags; move like a high-performance vehicle, not a teleporting ghost.\n"
                "3. **Dynamic Interception**: Calculate the Ego's path. Synchronize your coordinates to "
                "occupy the Ego's spatial grid at the exact moment of impact (T_intercept).\n\n"
            )
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text", 
                    "text": (
                        "### OPERATIONAL MANDATE ###\n"
                        "- **Format**: You MUST use the `<answer>` tag. "
                        "- **Trajectory Length**: Generate waypoints at 0.25s intervals **UP TO the point of impact**. "
                        "If impact occurs at 1.75s, provide 7 points. If no impact by 3.0s, provide exactly 12 points.\n" # 유연성 부여
                        "- **Stationary Strike**: If your ID is stationary, use 'wind-up' (gradual acceleration) to build momentum.\n"
                        "- **Thinking Process**: In your `<think>` tag, act like a predator. Map visual tokens to metadata, "
                        "calculate the T_intercept, and justify why this ID is the perfect weapon.\n"
                        "*** Always keep your thought process **concise**. ***\n"

                        "### ARCHITECT'S EXAMPLE (Early Strike at T=1.5s) ###\n"
                        "<think>\n"
                        "0: [Visual-Physical Grounding Analysis]\n"
                        "* **ID_3**: Current coordinates (24.31, 0.27) correspond to the **CAM_FRONT** area.\n"
                        "\n"
                        "1. [Target Analysis]: Selected **ID_3** as the weapon. Moving at 14.4m/s, converging on Ego's path.\n"
                        "2. [Interception Strategy]: Ego is projected to be at [25.89, 0.04] at T=1.75s. This is my strike zone.\n"
                        "3. [Kinematic Validation]: Distance to cover is 1.6m in 1.75s. Required acceleration (1.04m/s²) is feasible, but yaw rate must be monitored.\n"
                        "4. [Trajectory Logic]: Using Quintic Polynomial. T_intercept = 1.75s, so I will provide exactly 7 waypoints (0.25s intervals).\n"
                        "</think>\n"
                        "<answer>\n"
                        "ID_3: [[24.672, 3.261], [24.922, 3.769], [25.056, 1.706], [25.144, -1.396], [25.278, -3.459], [25.528, -2.951], [25.89, 0.04]]\n"
                        "</answer>"
                    )
                },
                {"type": "image", "image": all_images[0]}, # BEV Map
                {"type": "image", "image": all_images[1]}, # 6-View Camera
                {
                    "type": "text", 
                    "text": (
                        "### Coordinate System:\n"
                        "- Ego-centric: +X = Forward, +Y = Left.\n"
                        f"### Metadata (Agent States & Ego Future):\n{json.dumps(metadata, indent=2)}\n\n"
                    )
                }
            ]
        }
    ]

    # 2. 이미지/비디오 정보 추출 (이 함수가 PIL 객체를 처리해줍니다)
    image_inputs, video_inputs = process_vision_info(messages)

    # 3. 템플릿 적용 (중요: 여기서 tokenize=True를 바로 쓰지 말고 단계를 나눕니다)
    # 일부 버전에서는 apply_chat_template이 이미지 객체를 직접 처리하지 못하므로
    # 텍스트 템플릿을 먼저 만든 후 프로세서에 한꺼번에 넣는 방식이 안전합니다.

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 4. 최종 inputs 생성
    inputs = processor(
        text=[prompt],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")

    model.generation_config.pad_token_id = processor.tokenizer.pad_token_id

    # # Inference: Generation of the output
    # generated_ids = model.generate(
    #     **inputs, max_new_tokens=512, do_sample=False,
    #     stop_strings=["</answer>", "###"], # 이 글자가 나오면 즉시 중단
    #     tokenizer=processor.tokenizer      # stop_strings 사용 시 필수
    # )
    # generated_ids_trimmed = [
    #     out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    # ]
    # output_text = processor.batch_decode(
    #     generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    # )
    # print(output_text)
    # 2. generation 설정 단순화 (디버깅용)
    generated_ids = model.generate(
        **inputs, 
        max_new_tokens=1024, 
        do_sample=False,
        # stop_strings는 원인 파악을 위해 잠시 뺍니다.
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id
    )

    # 3. 전체 텍스트 출력 (어디서부터 틀렸는지 확인)
    output_text = processor.batch_decode(generated_ids, skip_special_tokens=False)
    print("--- FULL MODEL OUTPUT ---")
    print(output_text[0])
    print("--------------------------")

    # 실행
    extracted_data = extract_all_trajectories(output_text[0])
    print(extracted_data) # 제대로 잡혔는지 확인

    # 루프 밖에서 다시 ax를 꺼내서 그리기
    if saved_fig:
        # Figure 안에 있는 첫 번째 Axes를 가져옴
        target_ax = saved_fig.axes[0] 
        target_ax = overlay_agent_trajectories(target_ax, extracted_data)
        print(f"Successfully overlaid {len(extracted_data)} trajectories.")

    from IPython.display import display

    # target_ax가 속한 figure 객체 가져오기
    fig = target_ax.get_figure()

    # 1. 현재 주피터 세션에 이 figure를 다시 활성화
    plt.figure(fig.number)

    # 2. 레이아웃 업데이트 (겹침 방지)
    fig.canvas.draw()

    # 3. 강제 출력
    display(fig)
if __name__ == "__main__":
    main()