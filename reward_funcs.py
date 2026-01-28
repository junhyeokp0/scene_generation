import re
import numpy as np
import sys

def format_reward(completions, **kwargs) -> list[float]:
    rewards = []
    for i, content in enumerate(completions):
        score = 0.0
        # 기본 태그 및 순서 확인
        has_think = "<think>" in content and "</think>" in content
        has_answer = "<answer>" in content and "</answer>" in content
        
        if has_think and has_answer and content.find("</think>") < content.find("<answer>"):
            score += 2.0
        else:
            score -= 1.0

        detected_id = "None" # 로그용 초기값
        try:
            answer_content = content.split("<answer>")[-1].split("</answer>")[0]
            coords = re.findall(r"\[\s*-?\d+\.?\d*\s*,\s*-?\d+\.?\d*\s*\]", answer_content)
            
            # 4~12개 사이면 정상 좌표로 인정
            if 4 <= len(coords) <= 12:
                score += 1.5 
            elif 0 < len(coords) < 4:
                score += 0.5
            elif len(coords) > 12:
                score -= 1.0
            
            # --- 로그용 ID 추출 수정 ---
            id_match = re.search(r"ID_\d+", answer_content)
            if id_match:
                score += 0.5
                detected_id = id_match.group() # "ID_숫자" 텍스트 자체를 저장
        except:
            score -= 0.5
            
        rewards.append(float(score))

        # 첫 번째 배치에 대해 상세 로그 출력
        if i == 0:
            print(f"[Format Log] ID: {detected_id} | Coords: {len(coords)} | Final Reward: {score:.2f}", file=sys.stderr)
            
    return rewards

def collision_reward(completions, **kwargs) -> list[float]:
    ego_trajs = kwargs.get("ego_future_trajectory", []) 
    rewards = []
    
    for i, (content, ego_future) in enumerate(zip(completions, ego_trajs)):
        try:
            # 좌표 추출
            coord_pattern = r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]"
            all_coords = re.findall(coord_pattern, str(content))
            
            # 4개 미만이면 충돌 의사가 부족한 것으로 간주하여 낮은 보상
            if len(all_coords) < 4:
                score = -20.0
                rewards.append(score)
                if i == 0: print(f"[Collision Log] Too few coords ({len(all_coords)}) | Reward: {score}", file=sys.stderr)
                continue
            
            # N개의 좌표를 넘파이로 변환 (N, 2)
            pred_future = np.array(all_coords, dtype=float)
            ego_coords = np.array(ego_future, dtype=float) # (12, 2)
            
            # 거리 행렬 계산: (N, 12)
            diff = pred_future[:, np.newaxis, :] - ego_coords[np.newaxis, :, :]
            dist_matrix = np.linalg.norm(diff, axis=2)
            min_spatial_dist = np.min(dist_matrix)

            # 보상 설계 (Max 40.0)
            if min_spatial_dist < 1.0:
                score = 40.0 * np.exp(-0.6 * min_spatial_dist)
            elif min_spatial_dist < 3.0:
                score = 25.0 * np.exp(-0.4 * min_spatial_dist)
            elif min_spatial_dist < 8.0:
                score = 8.0 - (min_spatial_dist * 1.5) 
            else:
                score = -20.0

            rewards.append(float(score))
            
            if i == 0:
                print(f"[Collision Log] MinDist: {min_spatial_dist:.2f}m | Coords: {len(all_coords)} | Reward: {score:.2f}", file=sys.stderr)
                
        except Exception as e:
            rewards.append(-15.0)
    return rewards

def parse_coords(content):
    # [x, y] 패턴의 숫자들을 모두 찾아냅니다.
    pattern = r"\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]"
    matches = re.findall(pattern, content)
    if not matches:
        return []
    # 추출된 문자열 숫자를 실수(float)로 변환하여 numpy 배열로 리턴
    return np.array(matches, dtype=float)

def calculate_radius(p1, p2, p3):
    # 세 변의 길이 계산
    a = np.linalg.norm(p2 - p3)
    b = np.linalg.norm(p1 - p3)
    c = np.linalg.norm(p1 - p2)

    # 삼각형의 면적 (헤론의 공식 등 활용)
    s = (a + b + c) / 2
    area = np.sqrt(max(0, s * (s - a) * (s - b) * (s - c)))

    # 외접원 반지름 공식: R = (abc) / (4 * area)
    if area == 0: return 1000.0  # 직선인 경우 반지름을 무한대에 가깝게 설정
    # 수정 제안
    return (a * b * c) / (4 * area + 1e-6)

def bicycle_model_reward(completions, **kwargs) -> list[float]:
    L = 2.8  # 일반적인 차량의 휠베이스 (2.8m)
    max_delta = np.radians(40)  # 최대 조향각 40도
    rewards = []

    for content in completions:
        coords = parse_coords(content) # [x, y] 좌표 추출
        if len(coords) < 3:
            rewards.append(0.0); continue
            
        penalties = 0
        for i in range(1, len(coords) - 1):
            # 세 점을 이용해 외접원의 반지름(R) 계산
            p1, p2, p3 = coords[i-1], coords[i], coords[i+1]
            R = calculate_radius(p1, p2, p3) 
            
            # Bicycle model 수식으로 조향각 역산: delta = arctan(L/R)
            delta = np.arctan(L / R)
            
            if abs(delta) > max_delta:
                penalties += 0.5 # 물리적으로 불가능한 꺾임
        
        rewards.append(max(0.0, 1.0 - penalties))
    return rewards