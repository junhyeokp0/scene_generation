# 1. PyTorch 공식 이미지 사용 (CUDA 12.4 기반)
# Conda 없이 pip 기반으로 작업하기 가장 좋은 베이스입니다.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

# 2. 시스템 패키지 설치 (OpenCV, FFmpeg 및 빌드 필수 도구)
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    ffmpeg \
    libsm6 \
    libxext6 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# 3. 작업 디렉토리 설정
WORKDIR /app

# 4. 핵심 의존성 직접 설치
# 보내주신 리스트에서 VLM 학습에 필수적인 패키지들 위주로 구성했습니다.
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    transformers==4.57.1 \
    accelerate==1.10.1 \
    deepspeed==0.17.5 \
    peft==0.15.2 \
    trl==0.25.0 \
    datasets==3.5.1 \
    bitsandbytes==0.45.5 \
    liger-kernel==0.6.4 \
    einops==0.8.1 \
    tqdm pandas matplotlib scipy scikit-learn \
    opencv-python==4.11.0.86 \
    pillow-simd==9.5.0.post2 \
    wandb tensorboardx

# 5. 특수 컴파일이 필요한 패키지 (Flash Attention 등)
# 필요할 경우 아래 주석을 풀고 사용하세요.
# RUN pip install flash-attn --no-cache-dir

# 6. 소스코드 복사 (실행 시 마운트할 거라면 .dockerignore 설정 권장)
COPY . .

# 7. 기본 실행 명령
CMD ["/bin/bash"]