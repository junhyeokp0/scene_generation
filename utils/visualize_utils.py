import os
import torch
import numpy as np
from typing import List, Tuple, Union
from shapely.geometry import MultiPoint, box
from pyquaternion import Quaternion
from nuscenes.utils.geometry_utils import view_points
from PIL import Image, ImageDraw, ImageFont


def get_ego_speed_from_sample(nusc, sample_token):
    """
    Calculate ego vehicle speed based on sample token and previous LiDAR frame data
    
    Args:
        nusc: NuScenes instance
        sample_token: Current sample token
        
    Returns:
        speed: Ego vehicle speed in m/s
    """
    # Get current sample
    sample = nusc.get('sample', sample_token)
    
    # Get current frame LiDAR data
    lidar_token = sample['data']['LIDAR_TOP']
    lidar_data = nusc.get('sample_data', lidar_token)
    
    # Get ego_pose corresponding to LiDAR
    current_ego_pose = nusc.get('ego_pose', lidar_data['ego_pose_token'])
    current_position = np.array(current_ego_pose['translation'])
    current_timestamp = current_ego_pose['timestamp'] / 1000000  # Convert to seconds
    
    # Check if there is previous LiDAR frame data
    prev_lidar_token = lidar_data['prev']
    if not prev_lidar_token:
        # If current LiDAR has no previous frame, check if there is a previous sample
        prev_sample_token = sample['prev']
        if not prev_sample_token:
            print("This is the first frame of the scene with no previous LiDAR data, cannot calculate speed")
            return 0.0
        
        # Get previous sample's LiDAR data
        prev_sample = nusc.get('sample', prev_sample_token)
        prev_lidar_token = prev_sample['data']['LIDAR_TOP']
    
    # Get previous frame LiDAR data
    prev_lidar_data = nusc.get('sample_data', prev_lidar_token)
    prev_ego_pose = nusc.get('ego_pose', prev_lidar_data['ego_pose_token'])
    prev_position = np.array(prev_ego_pose['translation'])
    prev_timestamp = prev_ego_pose['timestamp'] / 1000000  # Convert to seconds
    
    # Calculate time difference (seconds)
    dt = current_timestamp - prev_timestamp
    if dt <= 0:
        print("Timestamp anomaly, cannot calculate speed")
        return 0.0
    
    # Calculate position difference (meters)
    displacement = current_position - prev_position
    
    # Calculate horizontal displacement distance (ignore z-axis)
    distance = np.sqrt(displacement[0]**2 + displacement[1]**2)
    
    # Calculate speed (meters/second)
    speed = distance / dt
    
    return speed

def post_process_coords(
    corner_coords: List, imsize: Tuple[int, int] = (1600, 900)
) -> Union[Tuple[float, float, float, float], None]:
    """Get the intersection of the convex hull of the reprojected bbox corners
    and the image canvas, return None if no intersection.

    Args:
        corner_coords (list[int]): Corner coordinates of reprojected
            bounding box.
        imsize (tuple[int]): Size of the image canvas.

    Return:
        tuple [float]: Intersection of the convex hull of the 2D box
            corners and the image canvas.
    """
    polygon_from_2d_box = MultiPoint(corner_coords).convex_hull
    img_canvas = box(0, 0, imsize[0], imsize[1])

    if polygon_from_2d_box.intersects(img_canvas):
        img_intersection = polygon_from_2d_box.intersection(img_canvas)
        intersection_coords = np.array(
            [coord for coord in img_intersection.exterior.coords])

        min_x = min(intersection_coords[:, 0])
        min_y = min(intersection_coords[:, 1])
        max_x = max(intersection_coords[:, 0])
        max_y = max(intersection_coords[:, 1])

        return min_x, min_y, max_x, max_y
    else:
        return None

def get_2d_center_in_camera(annotation_token, nusc, camera_name='CAM_FRONT'):
    """
    Given the annotation token, this function calculates the 2D projection of the object center in the specified camera view.
    
    :param annotation_token: Token for a sample annotation.
    :param nusc: The NuScenes dataset object.
    :param camera_name: Camera name (default: 'CAM_FRONT')
    
    :return: The 2D (x, y) coordinates of the object center in the specified camera view.
    """
    # Retrieve the annotation record
    ann_rec = nusc.get('sample_annotation', annotation_token)
    
    # Get the token for the associated sample_data
    sample_token = ann_rec['sample_token']
    sample_data = nusc.get('sample', sample_token)['data']
    
    cam_front_token = sample_data[camera_name]
    
    # Get camera intrinsic parameters
    sd_rec = nusc.get('sample_data', cam_front_token)
    cs_rec = nusc.get('calibrated_sensor', sd_rec['calibrated_sensor_token'])
    camera_intrinsic = np.array(cs_rec['camera_intrinsic'])
    
    # Get the annotation box (3D bounding box)
    box = nusc.get_box(ann_rec['token'])
    translation = ann_rec['translation']
    
    # Retrieve ego pose (translation and rotation)
    pose_rec = nusc.get('ego_pose', sd_rec['ego_pose_token'])
    translation_ego = np.array(pose_rec['translation'])
    rotation_ego = Quaternion(pose_rec['rotation'])
    
    # Retrieve calibrated sensor pose (translation and rotation)
    translation_sensor = np.array(cs_rec['translation'])
    rotation_sensor = Quaternion(cs_rec['rotation'])
    
    # Step 1: Transform the 3D box center from the world (ego) coordinate system to the sensor coordinate system
    box.translate(-translation_ego)  # Translate by ego translation
    box.rotate(rotation_ego.inverse)  # Rotate by inverse ego rotation
    
    box.translate(-translation_sensor)  # Translate by sensor translation
    box.rotate(rotation_sensor.inverse)  # Rotate by inverse sensor rotation
    
    # Step 2: Get the 3D corners of the box and take the center point
    corners_3d = box.corners()  # 3D corners of the bounding box
    in_front = np.argwhere(corners_3d[2, :] > 0).flatten()
    corners_3d = corners_3d[:, in_front]
    
    center_3d = box.center  # The center of the 3D bounding box
    
    # Step 3: Project the 3D center to 2D using camera intrinsic parameters
    corner_coords = view_points(corners_3d, camera_intrinsic, True).T[:, :2].tolist()  # Project 3D corners to 2D
    final_coords = post_process_coords(corner_coords)
    
    if final_coords is None:
        return None, None, None, None
    else:
        x_min, y_min, x_max, y_max = final_coords
    
    # Get the center point of the new rectangle
    x_box, y_box = (x_min + x_max) // 2, (y_min + y_max) // 2
    height = y_max - y_min
    width = x_max - x_min
    
    return (int(x_box), int(y_box), int(height), int(width))

def process_visual_data(nusc, sample_rec, anno_need_to_render_dict, dataroot, view_list, image_w = 448, image_h = 252):
    """
    각 카메라 뷰에 바운딩 박스와 ID를 그리고, 좌측 상단에 CAM 이름을 추가한 뒤 병합합니다.
    """
    images = {}
    
    # 폰트 설정
    try:
        # 박스 ID용 폰트
        font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 75)
        # CAM 이름용 폰트 (원본 해상도 고려하여 크게 설정)
        cam_label_font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 60)
    except:
        try: 
            font = ImageFont.truetype("arial.ttf", 75)
            cam_label_font = ImageFont.truetype("arial.ttf", 100)
        except: 
            font = ImageFont.load_default()
            cam_label_font = ImageFont.load_default()

    for i, view in enumerate(view_list):
        sd_token = sample_rec['data'][view]
        sd_rec = nusc.get('sample_data', sd_token)
        img_path = os.path.join(dataroot, sd_rec['filename'])
        image = Image.open(img_path)
        draw = ImageDraw.Draw(image)

        # ==========================================================
        # 1. CAM 위치 글자 추가 (다른 코드 수정 없이 이 부분만 삽입)
        # ==========================================================
        # 글자가 배경에 묻히지 않게 검은색 외곽선(그림자) 효과를 줍니다.
        draw.text((32, 32), view, fill="black", font=cam_label_font) # 그림자
        draw.text((30, 30), view, fill=(0, 255, 0), font=cam_label_font) # 밝은 녹색
        # ==========================================================

        inst_to_anno_map = {}
        for s_anno_token in sample_rec['anns']:
            s_anno = nusc.get('sample_annotation', s_anno_token)
            inst_to_anno_map[s_anno['instance_token']] = s_anno_token

        for label, inst_token in anno_need_to_render_dict.items():
            anno_token = inst_to_anno_map.get(inst_token)
            if anno_token:
                res = get_2d_center_in_camera(anno_token, nusc, view)
                if res is None or res[0] is None: 
                    continue
                x_box, y_box, h, w = res
                x1, y1, x2, y2 = x_box - w/2, y_box - h/2, x_box + w/2, y_box + h/2
                draw.rectangle([x1, y1, x2, y2], outline="red", width=6)
                
                text_bbox = draw.textbbox((x1, y1 - 60), label, font=font)
                padding = 5
                bg_rect = [text_bbox[0] - padding, text_bbox[1] - padding, 
                           text_bbox[2] + padding, text_bbox[3] + padding]
                draw.rectangle(bg_rect, fill="red")
                draw.text((x1, y1 - 65), label, fill="white", font=font)

        images[i] = image.resize((image_w, image_h))

    combined_w, combined_h = image_w * 3 + 8, image_h * 2 + 4
    combined_image = Image.new('RGB', (combined_w, combined_h), (255, 255, 255))
    
    for i in range(2):
        for j in range(3):
            idx = i * 3 + j
            combined_image.paste(images[idx], (j * (image_w + 4), i * (image_h + 4)))
            
    return combined_image

def extract_annotated_merge_image(batch, nusc, batch_idx=0, dataroot="", image_w=448, image_h=252):
    """
    trajdata SceneBatch에서 NuScenes 샘플을 찾아 
    숫자 ID와 박스가 그려진 2x3 병합 이미지를 생성합니다.
    """
    # # 1. trajdata batch에서 scene_id와 timestamp를 통해 sample_token 찾기
    # scene_id = batch.scene_ids[batch_idx]
    # scene_ts = batch.scene_ts[batch_idx].item() # 현재 프레임 인덱스
    
    # scene_token = nusc.field2token('scene', 'name', scene_id)[0]
    # scene_record = nusc.get('scene', scene_token)

    # # 씬의 시작부터 해당 타임스텝만큼 이동하여 정확한 sample_token 확보
    # curr_sample_token = scene_record['first_sample_token']
    # for _ in range(scene_ts):
    #     curr_sample = nusc.get('sample', curr_sample_token)
    #     if curr_sample['next'] == "": break
    #     curr_sample_token = curr_sample['next']
    
    # sample_rec = nusc.get('sample', curr_sample_token)

    scene_id = batch.scene_ids[batch_idx]
    # trajdata가 제공하는 현재 샘플의 실제 '상대적 시간' (초 단위)
    # 씬 시작부터의 정확한 경과 시간을 사용하여 토큰을 찾아야 합니다.
    current_ts_sec = batch.scene_ts[batch_idx].item() * batch.dt[batch_idx].item()

    # 해당 씬의 모든 샘플을 가져와서 타임스탬프가 가장 가까운 것을 선택
    scene_token = nusc.field2token('scene', 'name', scene_id)[0]
    sample_tokens = nusc.field2token('sample', 'scene_token', scene_token)
    
    # 씬의 시작 타임스탬프
    first_sample = nusc.get('sample', sample_tokens[0])
    start_time = first_sample['timestamp'] / 1e6 # micro sec -> sec
    
    # 우리가 찾아야 할 목표 절대 시간
    target_time = start_time + current_ts_sec
    
    # 가장 가까운 sample_token 찾기 (이게 가장 정확한 동기화 방식입니다)
    best_sample_token = min(sample_tokens, key=lambda t: abs((nusc.get('sample', t)['timestamp']/1e6) - target_time))
    
    sample_rec = nusc.get('sample', best_sample_token)
    
    # 2. 주변 차량 필터링 및 ID 부여 (앞서 만든 로직)
    lidar_token = sample_rec['data']['LIDAR_TOP']
    sd_ep = nusc.get("ego_pose", nusc.get('sample_data', lidar_token)["ego_pose_token"])
    ego_translation = sd_ep['translation']

    annos_tokens = sample_rec['anns']
    valid_annos_list = [] # 혼동을 피하기 위해 이름을 잠시 바꿉니다.
    for token in annos_tokens:
        anno = nusc.get('sample_annotation', token)
        if 'vehicle' in anno['category_name'] and not any(x in anno['category_name'] for x in ['bicycle', 'motorcycle']):
            dist = np.linalg.norm(np.array(ego_translation) - np.array(anno['translation']))
            if dist <= 25: # 25m 반경
                # 수정 포인트: token 대신 anno['instance_token']을 넣습니다.
                valid_annos_list.append((anno['instance_token'], dist, anno['visibility_token']))
    
    valid_annos_list.sort(key=lambda x: x[1])

    anno_need_to_render_dict = {}
    for i, (inst_token, dist, vis_token) in enumerate(valid_annos_list):
        if dist > 5 and vis_token != '4': continue
        label = str(i + 1)
        # 여기서 key는 숫자로 된 ID, value는 instance_token이 됩니다.
        anno_need_to_render_dict[label] = inst_token

    # 3. 이미지 생성 및 병합 (앞서 정의한 process_visual_data 함수 호출)
    # view_list는 상단에 정의된 camera_channels를 사용합니다.
    view_list = [
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', # Top Row
        'CAM_BACK_RIGHT',  'CAM_BACK',  'CAM_BACK_LEFT'   # Bottom Row
    ]
    
    # 이전에 만든 process_visual_data 함수가 정의되어 있어야 합니다.
    combined_image = process_visual_data(nusc, sample_rec, anno_need_to_render_dict, dataroot, view_list, image_w, image_h)
    
    return combined_image, best_sample_token, anno_need_to_render_dict

def overlay_agent_trajectories(ax, agent_predictions):
    """
    ax: plot_scene_batch에서 리턴받은 matplotlib Axes 객체
    agent_predictions: extract_all_trajectories의 결과물 {ID: [[x1, y1], ...]}
    """
    # 컬러 맵 설정 (여러 대일 경우를 대비해 다양한 색상 사용 가능)
    # 한 대라면 'red'로 고정하거나 아래처럼 color_list를 활용하세요.
    colors = ['red', 'darkorange', 'magenta', 'cyan', 'yellow']
    
    for i, (agent_id, coords) in enumerate(agent_predictions.items()):
        if not coords:
            continue
            
        pred_np = np.array(coords)
        ap_x = pred_np[:, 0]
        ap_y = pred_np[:, 1]
        
        # ID에 따라 색상 할당 (Ego가 포함되어 있다면 초록색, 아니면 순차적 색상)
        current_color = 'limegreen' if 'Ego' in agent_id else colors[i % len(colors)]
        z_order = 12 if 'Ego' in agent_id else 11

        # 1. Agent 예측 경로 시각화
        ax.plot(ap_x, ap_y, color=current_color, linestyle='-', marker='s', 
                markersize=1, linewidth=1, label=f'ID_{agent_id} Pred', zorder=z_order)

        # # 2. 시작점 강조 (노란색 별)
        # ax.scatter(ap_x[0], ap_y[0], color='yellow', marker='*', s=150, 
        #            edgecolor='black', zorder=z_order + 1)
        
        # 3. 경로 옆에 ID 텍스트 표시 (가독성용)
        ax.text(ap_x[-1], ap_y[-1], f" ID_{agent_id}", color=current_color, 
                fontsize=8, fontweight='bold', va='center')

    ax.legend(loc='upper right', fontsize='x-small')
    return ax

def draw_ids_on_bev(ax, agents_metadata):
    """
    BEV 맵 위에 에이전트 ID 숫자(숫자만)를 검정색 소형 폰트로 렌더링합니다.
    """
    for agent_id, info in agents_metadata.items():
        # Ego_Vehicle은 숫자가 없으므로 제외하거나 별도 처리
        if agent_id == "Ego_Vehicle":
            continue
            
        # past_trajectory의 마지막 원소 [x, y] 추출
        curr_pos = info['past_trajectory'][-1]
        
        # 'unknown' 데이터(NaN)가 섞여 있을 경우를 대비한 안전 장치
        if curr_pos[0] == "unknown":
            continue
            
        x, y = curr_pos
        
        # 'ID_3' -> '3'으로 변환
        display_id = agent_id.replace("ID_", "")
        
        ax.text(
            x-0.5, y+1.0,          # 폰트가 작아졌으므로 간격을 1.2에서 0.8로 살짝 조정
            display_id,
            color='black',       # 검정색 폰트
            fontsize=8,          # 소형 사이즈
            fontweight='bold',
            ha='center',
            va='bottom',
            zorder=10
        )
    return ax