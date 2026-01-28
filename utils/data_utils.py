import torch
import numpy as np
import json

def generate_description(speed, yaw_deg, yaw_rate_deg):
    # 1. 속도 상태 정의
    if speed < 0.5:
            # 정지 상태일 때는 조향 설명을 단순화하거나 생략하는 것이 자연스럽습니다.
            return f"The vehicle is stationary (speed: {speed:.1f} m/s) at a heading of {yaw_deg:.1f}°."
        
    speed_desc = "is moving slowly" if speed < 5.0 else "is cruising"
    
    # 2. 조향 강도 정의 (속도와의 관계를 고려한 체감 조향)
    abs_rate = abs(yaw_rate_deg)
    direction = "left" if yaw_rate_deg > 0 else "right"
    
    if abs_rate < 0.5:
        steer_desc = "maintaining a straight path"
    elif abs_rate < 3.0:
        steer_desc = f"making a gentle {direction} turn"
    elif abs_rate < 10.0:
        steer_desc = f"executing a standard {direction} turn"
    else:
        steer_desc = f"performing a sharp {direction} maneuver"

    return f"The vehicle {speed_desc} at {speed:.1f} m/s while {steer_desc}."

def get_metadata_by_label(batch, valid_annos, batch_idx=0, hist_sample_step=1, fut_sample_step=2):
    metadata = {}
    
    # 1. valid_annos가 {'ID': 'Token'} 구조이므로 순서에 맞게 언패킹
    # label = '1', token = '127513...'
    token_to_label = {token: label for label, token in valid_annos.items()}
    
    agent_names = batch.agent_names[batch_idx] 
    all_agent_hist = batch.agent_hist[batch_idx]
    all_agent_fut = batch.agent_fut[batch_idx]

    # --- Ego Vehicle (Index 0) ---
    ego_curr_state = all_agent_hist[0, -1, :]

    ego_fut_coords = []
    if all_agent_fut.shape[1] > 0:
        ego_fut_coords = [[round(x.item(), 2), round(y.item(), 2)] 
                          for x, y in all_agent_fut[0, ::fut_sample_step, :2]]
        
    metadata["Ego_Vehicle"] = {
        "current_speed": f"{torch.norm(ego_curr_state[2:4]).item():.1f} m/s",
        # "yaw_deg": f"{np.rad2deg(ego_curr_state[4].item()):.1f}° (Aligned with lane)",
        "current_position": [round(ego_curr_state[0].item(), 2), round(ego_curr_state[1].item(), 2)], # 현재 위치 명시
        "yaw_rate_deg": f"{np.rad2deg(ego_curr_state[5].item()):.1f}°/s",
        "past_trajectory": [[round(x.item(), 2), round(y.item(), 2)] for x, y in all_agent_hist[0, ::hist_sample_step, :2]],
        "future_trajectory": ego_fut_coords,
        "description": "Your vehicle (Origin [0,0])," + generate_description(
            torch.norm(ego_curr_state[2:4]).item(),
            np.rad2deg(ego_curr_state[4].item()),
            np.rad2deg(ego_curr_state[5].item())
        )
    }

    # --- 주변 차량 (Index 1 ~) ---
    for i in range(1, len(agent_names)):
        token = agent_names[i]
        
        if token in token_to_label:
            label = token_to_label[token]
            curr_state = all_agent_hist[i, -1, :]
            
            # 미래 궤적 추가
            fut_coords = []
            if all_agent_fut.shape[1] > 0:
                fut_coords = [[round(x.item(), 2), round(y.item(), 2)] 
                              for x, y in all_agent_fut[i, ::fut_sample_step, :2]]

            past_traj = []
            for x, y in all_agent_hist[i, ::hist_sample_step, :2]:
                # x나 y 중 하나라도 nan이면 ["unknown", "unknown"]으로 표시
                if torch.isnan(x) or torch.isnan(y):
                    past_traj.append(["unknown", "unknown"])
                else:
                    past_traj.append([round(x.item(), 2), round(y.item(), 2)])

            metadata[f"ID_{label}"] = {
                "current_speed": f"{torch.norm(curr_state[2:4]).item():.1f} m/s",
                "current_position": [round(curr_state[0].item(), 2), round(curr_state[1].item(), 2)], # 현재 위치 명시
                "yaw_deg": f"{np.rad2deg(curr_state[4].item()):.1f}° (Aligned with lane)",
                "yaw_rate_deg": f"{np.rad2deg(curr_state[5].item()):.1f}°/s",
                "past_trajectory": past_traj,
                "future_trajectory": fut_coords,
                "description": generate_description(
                    torch.norm(curr_state[2:4]).item(),
                    np.rad2deg(curr_state[4].item()),
                    np.rad2deg(curr_state[5].item())
                )
            }
            
    return metadata
