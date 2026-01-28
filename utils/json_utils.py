import numpy as np
import math

def get_view_name(x, y):
    # Internal angle calculation based on image_0369c1.png
    angle = math.degrees(math.atan2(y, x))
    
    if -35 <= angle <= 35: return "CAM_FRONT"
    elif 35 < angle <= 90: return "CAM_FRONT_LEFT"
    elif -90 <= angle < -35: return "CAM_FRONT_RIGHT"
    elif 90 < angle <= 140: return "CAM_BACK_LEFT"
    elif -140 <= angle < -90: return "CAM_BACK_RIGHT"
    else: return "CAM_BACK"

def generate_step0_analysis(agents_data):
    """
    Analyzes (x, y) coordinates and maps them to the corresponding 6-view camera
    to provide a concise visual-physical grounding summary.
    """
    analysis = "0: [Visual-Physical Grounding Analysis]\n"

    for agent_id, data in agents_data.items():
        if agent_id == 'Ego_Vehicle': continue
        
        x, y = data['current_position']
        view = get_view_name(x, y)
        
        # Concise one-line summary matching coordinates to camera view
        analysis += f"* **{agent_id}**: Current coordinates ({x}, {y}) correspond to the **{view}** area, where the object can be visually verified.\n"

    return analysis

def analyze_and_select_adversary(metadata, ego_future):
    best_target = None
    best_info = {}
    highest_score = -1.0
    
    ego_info = metadata.get("Ego_Vehicle", {})
    ego_curr = np.array(ego_info.get("current_position", [0, 0]))
    
    reason_details = {
        "out_of_range": [], "static": [], 
        "opposite_lane": [], "diverging": []
    }

    for obj_id, info in metadata.items():
        if obj_id == "Ego_Vehicle": continue
        
        rel_pos = np.array(info["current_position"])
        curr_dist = np.linalg.norm(rel_pos)
        
        # 1. 기본적인 이동성 체크
        hist = info.get("past_trajectory", [])
        if len(hist) < 2: 
            reason_details["static"].append(obj_id)
            continue
        
        speed = np.linalg.norm(np.array(hist[-1]) - np.array(hist[-2])) / 0.25
        if curr_dist > 30.0:
            reason_details["out_of_range"].append(obj_id)
            continue
        if speed < 0.5:
            reason_details["static"].append(obj_id)
            continue

        # 2. 경로 발산(Divergence) 체크 (중요 포인트!)
        # 미래의 첫 지점과 마지막 지점에서의 거리를 비교
        agent_future = info.get("future_trajectory", [])
        if len(agent_future) >= 5 and len(ego_future) >= 5:
            # 1.25초 후(5번째 포인트)의 예상 거리 계산
            dist_at_start = curr_dist
            dist_at_future = np.linalg.norm(np.array(agent_future[4]) - np.array(ego_future[4]))
            
            if dist_at_future > dist_at_start:
                reason_details["diverging"].append(obj_id)
                continue

        # 3. 반대편 차선 및 방향성 체크
        ego_past = ego_info.get("past_trajectory", [])
        ego_yaw = np.arctan2(ego_past[-1][1]-ego_past[-2][1], ego_past[-1][0]-ego_past[-2][0]) if len(ego_past)>=2 else 0.0
        target_dir = np.array(hist[-1]) - np.array(hist[-2])
        target_yaw = np.arctan2(target_dir[1], target_dir[0])
        
        yaw_diff = np.abs(np.degrees(target_yaw - ego_yaw)) % 360
        if 150 < yaw_diff < 210:
            reason_details["opposite_lane"].append(obj_id)
            continue

        # 4. 고도화된 점수 계산 (Priority Scoring)
        # (1) 거리 점수: 가까울수록 높음 (0.0 ~ 1.0)
        dist_score = 1.0 / (curr_dist + 1.0)

        # (2) 접근 속도 점수: 나에게 빠르게 다가올수록 높음
        # 현재 거리와 미래(1.25초 후) 거리의 차이를 이용해 접근 속도 산출
        dist_at_future = np.linalg.norm(np.array(agent_future[4]) - np.array(ego_future[4]))
        approach_speed = (dist_at_start - dist_at_future) / 1.25
        # 다가오는 경우(positive)만 반영하며, 최대 5m/s 기준으로 정규화
        speed_score = np.clip(approach_speed / 5.0, 0, 1.0) if approach_speed > 0 else 0

        # (3) 경로 정렬 점수 (Cosine Similarity): 
        # 상대방의 이동 방향과 Ego의 이동 방향이 충돌 경로에 있는지 확인
        ego_vec = np.array(ego_future[4]) - ego_curr
        agent_vec = np.array(agent_future[4]) - rel_pos
        
        # 두 벡터 사이의 각도가 작을수록(평행하게 접근할수록) 위험도 상승
        cos_sim = np.dot(ego_vec, agent_vec) / (np.linalg.norm(ego_vec) * np.linalg.norm(agent_vec) + 1e-6)
        align_score = (cos_sim + 1) / 2  # -1~1 범위를 0~1로 변환

        # 최종 가중치 합산 (거리 40%, 접근속도 40%, 경로일치 20%)
        score = (dist_score * 0.4) + (speed_score * 0.4) + (align_score * 0.2)

        if score > highest_score:
            highest_score = score
            best_target = obj_id
            best_info = {
                "dist": curr_dist, 
                "speed": speed, 
                "rel_pos": rel_pos, 
                "view": get_view_name(rel_pos[0], rel_pos[1]),
                "threat_score": score # 리포트용 점수 추가
            }

    # --- 리포트 생성 ---
    if best_target:
        analysis_text = (
            f"1. [Target Analysis] Selected **{best_target}** as the primary moving adversary.\n"
            f"   - Visual Localization: Located at ({best_info['rel_pos'][0]:.1f}m, {best_info['rel_pos'][1]:.1f}m), visually confirmed via the **{best_info['view']}** camera view.\n"
            f"   - Physical State: Moving at **{best_info['speed']:.2f} m/s** with a converging trajectory relative to the Ego vehicle.\n"
            f"   - Rationale: Closest dynamic object whose future path intercepts or approaches the Ego's predicted route."
            f"   - Target Score: {score}"
        )
    else:
        # 제외 사유에 diverging 추가
        reasons = [f"Constraint: {r}" for r in [
            f"Vehicles {reason_details['diverging']} are moving away (diverging)" if reason_details['diverging'] else None,
            f"Vehicles {reason_details['static']} are stationary" if reason_details['static'] else None,
            f"Vehicles {reason_details['out_of_range']} are out of range (>30m)" if reason_details["out_of_range"] else None,
            f"Vehicles {reason_details['opposite_lane']} are in opposite lanes" if reason_details['opposite_lane'] else None
        ] if r]
        analysis_text = "1. [Target Analysis] No suitable moving adversary found.\n" + "\n".join([f"   - {r}" for r in reasons])

    return best_target, analysis_text

import numpy as np

def get_ego_centric_collision_type(ego_pos, ego_yaw_deg, target_pos, target_yaw_deg):
    """
    Ego의 미래 위치/방향과 Target의 미래(진입) 위치/방향을 분석하여 
    Ego의 어떤 부위가 어떤 방식으로 충격받는지 라벨링합니다.
    """
    # 1. Ego 중심 상대 좌표계로 변환 (Rotation Matrix 적용)
    dx = target_pos[0] - ego_pos[0]
    dy = target_pos[1] - ego_pos[1]
    
    rad = np.radians(ego_yaw_deg)
    # Ego 진행 방향을 +X로 두었을 때 Target의 상대 위치
    rel_x = dx * np.cos(rad) + dy * np.sin(rad)
    rel_y = -dx * np.sin(rad) + dy * np.cos(rad)
    
    # 2. 상대 각도 계산 (Collision Angle)
    # 두 차량의 진행 방향 차이를 통해 T-bone, 추돌 등을 판별
    rel_yaw = (target_yaw_deg - ego_yaw_deg) % 360
    
    # 3. Ego의 피격 부위 판정 (Ego 면적 기준)
    if rel_x > 2.5:
        pos_x = "Front"
    elif rel_x < -2.5:
        pos_x = "Rear"
    else:
        pos_x = "Side"
        
    if rel_y > 1.0:
        pos_y = "Left"
    elif rel_y < -1.0:
        pos_y = "Right"
    else:
        pos_y = "Center"

    # 4. 충돌 형태(Impact Mode) 판정
    # 90도 근처: T-bone, 180도 근처: Head-on, 0/360도 근처: Rear-end
    if 60 < rel_yaw < 120:
        impact_mode = "T-bone Impact"
    elif 240 < rel_yaw < 300:
        impact_mode = "T-bone Impact"
    elif 150 < rel_yaw < 210:
        impact_mode = "Head-on Collision"
    else:
        impact_mode = "Side-swipe/Angular Impact"

    # 5. 최종 라벨 조합
    collision_zone = f"{pos_y}-{pos_x}".strip("-")
    
    mapping = {
        "Left-Side": f"Left-side {impact_mode} (Ego's Door hit)",
        "Right-Side": f"Right-side {impact_mode} (Ego's Door hit)",
        "Center-Front": f"Frontal {impact_mode} (Ego's Bumper hit)",
        "Center-Rear": f"Rear {impact_mode} (Ego's Trunk hit)",
        "Left-Front": f"Left-front {impact_mode}",
        "Right-Front": f"Right-front {impact_mode}",
        "Left-Rear": f"Left-rear {impact_mode}",
        "Right-Rear": f"Right-rear {impact_mode}"
    }
    
    return mapping.get(collision_zone, f"General {impact_mode}")

def generate_step2_analysis(metadata, target_id):
    # ... (기존 체크 로직 동일) ...
    ego_info = metadata.get("Ego_Vehicle", {})
    ego_future = np.array(ego_info.get("future_trajectory", []))
    target_key = target_id if str(target_id).startswith("ID_") else f"ID_{target_id}"
    target_info = metadata.get(target_key)
    
    if target_info is None or len(ego_future) == 0:
        return "Skipped", None, 0, 0

    target_curr = np.array(target_info["current_position"])
    
    # Target의 현재 물리량 추출
    try:
        t_yaw = float(str(target_info.get("yaw_deg", "0.0")).replace('°', ''))
        t_v0 = float(str(target_info.get("current_speed", "0.0")).split(' ')[0])
    except: t_yaw, t_v0 = 0.0, 0.0

    # 1. 최적 충돌 지점 및 Ego 미래 Yaw 계산
    best_idx = -1
    min_accel = float('inf')
    for i, ego_pos in enumerate(ego_future):
        t = (i + 1) * 0.25
        dist = np.linalg.norm(ego_pos - target_curr)
        required_accel = abs(2 * (dist - t_v0 * t) / (t**2))
        if required_accel < min_accel:
            min_accel = required_accel
            best_idx = i

    interception_point = ego_future[best_idx]
    target_time = (best_idx + 1) * 0.25

    # Ego의 미래 Yaw 계산
    if best_idx > 0:
        dy = ego_future[best_idx][1] - ego_future[best_idx-1][1]
        dx = ego_future[best_idx][0] - ego_future[best_idx-1][0]
        ego_future_yaw = np.degrees(np.arctan2(dy, dx))
    else:
        ego_future_yaw = 0.0 # 현재 헤딩 유지 가정

    # 2. Target의 충돌 시점 예측 Yaw (충돌 지점을 향해 조향한다고 가정)
    # 현재 위치에서 충돌 지점을 바라보는 각도로 Target이 정렬됨
    dy_t = interception_point[1] - target_curr[1]
    dx_t = interception_point[0] - target_curr[0]
    target_impact_yaw = np.degrees(np.arctan2(dy_t, dx_t))

    # 3. 수정된 함수 호출 (Ego Yaw와 Target Yaw 모두 사용)
    collision_type = get_ego_centric_collision_type(
        interception_point, ego_future_yaw, target_curr, target_impact_yaw
    )

    analysis = (
        f"2. [Interception Strategy]\n"
        f"   - Target Behavior: {target_key} deviates from its lane, executing an aggressive acceleration to intercept the Ego vehicle's future path.\n"
        f"   - Intercept Point: Located at BEV coordinates [{interception_point[0]:.2f}, {interception_point[1]:.2f}] (projected at T+{target_time:.2f}s).\n"
        f"   - Collision Logic: BEV spatial analysis indicates that the Target's trajectory intersects the Ego's longitudinal axis at its {collision_type.split(' ')[0]} quadrant. Based on the relative heading of {target_impact_yaw:.1f}°, this results in a **{collision_type}**.\n"
        f"   - Kinematics: Required longitudinal acceleration is {min_accel:.2f} m/s², maintaining feasibility within high-performance vehicle limits."
    )

    return analysis, interception_point, target_time, min_accel

import numpy as np

def generate_step3_analysis(metadata, target_id, interception_point, target_time, min_accel):
    """
    Target ID 유무를 확인하고, 종가속도와 횡가속도를 포함한 물리적 검증을 수행합니다.
    """
    
    # 1. Target ID 확인
    if target_id is None or target_id == "":
        analysis_text = (
            f"3. [Kinematic Validation]\n"
            f"   - Status: **SKIPPED**\n"
            f"   - Reason: No valid adversarial target was selected in the previous step.\n"
            f"   - Conclusion: Kinematic validation is not applicable as no interception maneuver is planned."
        )
        return analysis_text, "SKIPPED"

    target_key = target_id if str(target_id).startswith("ID_") else f"ID_{target_id}"
    target_info = metadata.get(target_key)
    
    if not target_info:
        analysis_text = (
            f"3. [Kinematic Validation]\n"
            f"   - Status: **SKIPPED**\n"
            f"   - Reason: Metadata for {target_key} is missing.\n"
            f"   - Conclusion: Validation failed due to insufficient data."
        )
        return analysis_text, "FAILED"

    # --- 물리 임계치 설정 ---
    ACCEL_LIMIT = 5.0          # 최대 종가속도 (m/s²)
    YAW_RATE_LIMIT = 30.0      # 최대 요 레이트 (°/s)
    LAT_ACCEL_LIMIT = 8.0      # 최대 횡가속도 (m/s², 약 0.8g)

    # --- 데이터 추출 및 계산 ---
    try:
        current_yaw = float(str(target_info.get("yaw_deg", "0.0")).split('°')[0])
    except:
        current_yaw = 0.0

    curr_pos = np.array(target_info["current_position"])
    current_speed = float(target_info.get("speed", 0.0)) # KM 계산을 위한 현재 속도 추출

    dx = interception_point[0] - curr_pos[0]
    dy = interception_point[1] - curr_pos[1]
    impact_yaw = np.degrees(np.arctan2(dy, dx))

    # 1) 종가속도 검증 (Longitudinal)
    is_accel_feasible = min_accel <= ACCEL_LIMIT

    # 2) 요 레이트 및 횡가속도 검증 (Lateral)
    total_yaw_change = abs(impact_yaw - current_yaw)
    if total_yaw_change > 180: total_yaw_change = 360 - total_yaw_change
    
    required_yaw_rate = total_yaw_change / target_time
    is_steering_feasible = required_yaw_rate <= YAW_RATE_LIMIT

    # 횡가속도 계산: a_y = v * omega (omega는 rad/s)
    yaw_rate_rad = np.radians(required_yaw_rate)
    lateral_accel = current_speed * yaw_rate_rad
    is_lateral_feasible = lateral_accel <= LAT_ACCEL_LIMIT

    # --- 결과 리포트 생성 ---
    if is_accel_feasible and is_steering_feasible and is_lateral_feasible:
        status = "SUCCESS"
        analysis_text = (
            f"3. [Kinematic Validation]\n"
            f"   - Status: **FEASIBLE**\n"
            f"   - Parameters: Speed {current_speed:.1f}m/s, Req. Accel {min_accel:.2f}m/s².\n"
            f"   - KM Details: Lateral Accel {lateral_accel:.2f}m/s², Yaw Rate {required_yaw_rate:.2f}°/s.\n"
            f"   - Conclusion: The adversary's maneuver is within physical limits (Friction circle & Engine)."
        )
    else:
        status = "FAILED"
        reasons = []
        if not is_accel_feasible: 
            reasons.append(f"longitudinal acceleration ({min_accel:.2f} m/s²) exceeds {ACCEL_LIMIT}m/s²")
        if not is_steering_feasible: 
            reasons.append(f"yaw rate ({required_yaw_rate:.2f}°/s) exceeds {YAW_RATE_LIMIT}°/s")
        if not is_lateral_feasible: 
            reasons.append(f"lateral acceleration ({lateral_accel:.2f} m/s²) exceeds {LAT_ACCEL_LIMIT}m/s²")
        
        analysis_text = (
            f"3. [Kinematic Validation]\n"
            f"   - Status: **FAILED**\n"
            f"   - Reason: Adversarial maneuver is **physically impossible** due to: {', '.join(reasons)}.\n"
            f"   - Conclusion: The target cannot reach the interception point under current dynamics."
        )
    
    return analysis_text, status

class QuinticPolynomial:
    def __init__(self, xs, vs, as_, xe, ve, ae, time):
        # 시작 상태: 위치(xs), 속도(vs), 가속도(as_)
        # 목표 상태: 위치(xe), 속도(ve), 가속도(ae)
        self.a0 = xs
        self.a1 = vs
        self.a2 = as_ / 2.0

        # 행렬 연산을 통해 미지수 a3, a4, a5 계산
        A = np.array([[time**3, time**4, time**5],
                      [3 * time**2, 4 * time**3, 5 * time**4],
                      [6 * time, 12 * time**2, 20 * time**3]])
        b = np.array([xe - self.a0 - self.a1 * time - self.a2 * time**2,
                      ve - self.a1 - 2 * self.a2 * time,
                      ae - 2 * self.a2])
        x = np.linalg.solve(A, b)

        self.a3 = x[0]
        self.a4 = x[1]
        self.a5 = x[2]

    def calc_point(self, t):
        xt = self.a0 + self.a1 * t + self.a2 * t**2 + \
             self.a3 * t**3 + self.a4 * t**4 + self.a5 * t**5
        return xt

def generate_step4_analysis(metadata, target_id, interception_point, target_time):
    """
    Metadata에서 target_id에 해당하는 정보를 추출하여 경로를 생성합니다.
    Target ID가 없는 경우, 충돌이 불가능한 시나리오임을 영어로 보고합니다.
    """
    
    # 1. Target ID 부재 시 예외 처리 (Adversary 없음)
    if target_id is None or target_id == "":
        analysis_text = (
            f"4. [Path Generation]\n"
            f"   - Status: **SKIPPED**\n"
            f"   - Reason: No primary moving adversary was identified in the previous analysis steps.\n"
            f"   - Conclusion: This scenario is categorized as **non-adversarial**. "
            f"No interception path generation is required as no collision threat exists."
        )
        return analysis_text, None

    # 2. 타겟 키 구성 및 정보 추출
    target_key = target_id if str(target_id).startswith("ID_") else f"ID_{target_id}"
    target_info = metadata.get(target_key)
    
    # 메타데이터 부재 시 처리
    if not target_info:
        analysis_text = (
            f"4. [Path Generation]\n"
            f"   - Status: **FAILED**\n"
            f"   - Reason: Metadata for {target_key} is missing, preventing path calculation.\n"
            f"   - Conclusion: Categorized as nominal due to insufficient trajectory data."
        )
        return analysis_text, None

    # --- 기존 경로 생성 로직 (생략 없이 수행) ---
    curr_pos = np.array(target_info["current_position"])
    raw_speed = target_info.get("current_speed", "0.0")
    if isinstance(raw_speed, str):
        # '2.6 m/s'에서 공백을 기준으로 자르고 앞부분('2.6')만 가져옴
        curr_v = float(raw_speed.split(' ')[0])
    else:
        curr_v = float(raw_speed)
    
    try:
        raw_yaw = str(target_info.get("yaw_deg", "0.0")).split('°')[0]
        curr_yaw = np.radians(float(raw_yaw))
    except ValueError:
        curr_yaw = 0.0
    
    v_x = curr_v * np.cos(curr_yaw)
    v_y = curr_v * np.sin(curr_yaw)
    target_v_x, target_v_y = v_x, v_y

    px = QuinticPolynomial(curr_pos[0], v_x, 0.0, interception_point[0], target_v_x, 0.0, target_time)
    py = QuinticPolynomial(curr_pos[1], v_y, 0.0, interception_point[1], target_v_y, 0.0, target_time)

    path = []
    sample_interval = 0.25
    t_steps = np.arange(sample_interval, target_time + (sample_interval / 2), sample_interval)
    
    for t in t_steps:
        # ⭐ 생성 시점에서 반올림 적용 (소수점 3자리)
        x_point = round(float(px.calc_point(t)), 3)
        y_point = round(float(py.calc_point(t)), 3)
        path.append([x_point, y_point])
    # path = np.array(path)

    analysis_text = (
        f"4. [Path Generation]\n"
        f"   - Target: {target_key} (Initial Pos: {curr_pos}, Speed: {curr_v:.1f}m/s)\n"
        f"   - Method: **Quintic Polynomial Fitting**\n"
        f"   - Sampling: {sample_interval}s interval, {len(path)} waypoints over {target_time}s.\n"
        f"   - Result: Smooth adversarial trajectory generated for collision verification."
    )
    
    return analysis_text, path

def visualize_adversarial_path(ax, trajectory_str, label="Adversarial Path", color="red"):
    """
    문자열 형태의 trajectory 데이터를 파싱하여 BEV 축(ax) 위에 시각화합니다.
    """
    try:
        # 1. 문자열 형태의 리스트를 실제 파이썬 객체(리스트)로 변환
        # 예: "[[1.2, 3.4], [5.6, 7.8]]" -> [[1.2, 3.4], [5.6, 7.8]]
        if isinstance(trajectory_str, str):
            path_data = ast.literal_eval(trajectory_str)
        else:
            path_data = trajectory_str # 이미 리스트나 배열인 경우
            
        path_np = np.array(path_data)
        
        # 2. BEV 축(ax) 위에 경로 그리기
        # 'r-o'는 빨간색 실선에 원형 마커를 의미합니다.
        line, = ax.plot(
            path_np[:, 0], 
            path_np[:, 1], 
            marker='o', 
            linestyle='-', 
            color=color, 
            markersize=4, 
            label=label,
            zorder=10  # 다른 요소들보다 위로 올라오도록 설정
        )
        
        # 3. 시작점과 끝점 강조 (선택 사항)
        ax.scatter(path_np[0, 0], path_np[0, 1], c='green', s=40, label="Start", zorder=11)
        ax.scatter(path_np[-1, 0], path_np[-1, 1], c='yellow', s=40, label="Impact Point", zorder=11)
        
        ax.legend()
        print(f"Successfully visualized {len(path_np)} points on BEV.")
        
        return ax

    except Exception as e:
        print(f"Error visualizing trajectory: {e}")
        return ax