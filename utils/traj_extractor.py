import re

def extract_ego_trajectory(text):
    # 1. ID_Ego_Vehicle 섹션만 추출 (다음 ID_ 혹은 텍스트 끝 전까지)
    ego_section = re.search(r'ID_Ego_Vehicle:(.*?)(?=ID_|$)', text, re.DOTALL)
    
    if not ego_section:
        return []

    section_text = ego_section.group(1)
    
    # 2. [x, y] 형태의 숫자 쌍을 모두 찾음
    coords = re.findall(r'\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]', section_text)
    
    # 3. float 형태로 변환하여 리스트 생성
    ego_trajectory = [[float(x), float(y)] for x, y in coords]
    
    return ego_trajectory

def extract_all_trajectories(text):
    """
    모델 출력 텍스트에서 모든 ID별 섹션을 찾아 {ID: trajectory_list} 딕셔너리를 반환합니다.
    """
    # 1. 각 ID 섹션을 분리 (ID_숫자: 로 시작해서 다음 ID_ 혹은 끝까지)
    # 정규식: ID_ 뒤에 숫자(ID)를 캡처하고, 그 뒤의 내용을 다음 ID_ 전까지 가져옴
    sections = re.findall(r'ID_(\w+):(.*?)(?=ID_|$)', text, re.DOTALL)
    
    all_results = {}
    
    for agent_id, section_content in sections:
        # 2. 해당 섹션 내에서 [x, y] 형태의 숫자 쌍을 모두 찾음
        coords = re.findall(r'\[\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*\]', section_content)
        
        # 3. float 변환 후 리스트 생성
        trajectory = [[float(x), float(y)] for x, y in coords]
        
        if trajectory:
            all_results[agent_id] = trajectory
            
    return all_results
