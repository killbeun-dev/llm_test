# CUDA 설치 가이드

Windows에서 CUDA를 설치하고 PyTorch에서 사용하는 방법입니다.

## 1. CUDA 지원 GPU 확인

먼저 시스템에 NVIDIA GPU가 있고 CUDA를 지원하는지 확인하세요:

```bash
# GPU 확인
nvidia-smi
```

이 명령어가 작동하면 NVIDIA 드라이버가 설치되어 있습니다.

## 2. CUDA 버전 확인

`nvidia-smi` 출력에서 CUDA 버전을 확인할 수 있습니다. 예를 들어:

```
CUDA Version: 12.1
```

또는 호환되는 버전을 확인하세요.

## 3. PyTorch CUDA 버전 확인

현재 설치된 PyTorch가 어떤 CUDA 버전을 지원하는지 확인:

```bash
python -c "import torch; print(torch.version.cuda)"
```

## 4. CUDA 설치 방법

### 현재 시스템 상태

- ✅ GPU: NVIDIA GeForce RTX 3050 (6GB VRAM)
- ✅ CUDA 드라이버: 13.0 (이미 설치됨)
- ❌ PyTorch: CPU 버전 (CUDA 버전으로 재설치 필요)

### 빠른 설치 (권장)

### 방법 1: PyTorch CUDA 버전 설치 (가장 빠름)

현재 시스템에는 CUDA 드라이버가 이미 설치되어 있으므로, PyTorch만 CUDA 버전으로 재설치하면 됩니다:

```bash
# 기존 PyTorch 제거
python -m pip uninstall torch torchvision torchaudio -y

# CUDA 12.1 버전 설치 (RTX 3050과 호환)
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

또는 자동 설치 스크립트 사용:

```bash
install_cuda_pytorch.bat
```

### 방법 2: NVIDIA 공식 사이트에서 CUDA Toolkit 설치 (선택적)

1. **NVIDIA CUDA Toolkit 다운로드**

   - https://developer.nvidia.com/cuda-downloads
   - Windows → x86_64 → 10/11 → exe (local) 선택
   - 최신 버전 또는 PyTorch와 호환되는 버전 선택

2. **설치 실행**

   - 다운로드한 exe 파일 실행
   - 기본 설정으로 설치 (약 3-4GB)

3. **환경 변수 확인**
   - 설치 후 자동으로 PATH에 추가됩니다
   - 확인: `echo %PATH%` (CUDA 경로 포함 확인)

### 방법 2: PyTorch와 함께 설치

PyTorch를 CUDA 버전과 함께 설치:

```bash
# CUDA 11.8용 (대부분의 경우)
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1용
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CUDA 12.4용
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

## 5. CUDA 설치 확인

설치 후 확인:

```bash
# Python에서 확인
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

또는:

```python
import torch
print(torch.cuda.is_available())  # True여야 함
print(torch.cuda.get_device_name(0))  # GPU 이름 출력
```

## 6. 호환성 체크

### PyTorch와 CUDA 버전 호환성

| PyTorch 버전 | CUDA 지원             |
| ------------ | --------------------- |
| 2.0+         | CUDA 11.8, 12.1       |
| 2.1+         | CUDA 11.8, 12.1, 12.4 |
| 최신         | CUDA 12.x             |

### 일반적인 문제 해결

1. **CUDA가 감지되지 않는 경우**

   ```bash
   # PyTorch 재설치 (CUDA 버전 명시)
   python -m pip uninstall torch torchvision torchaudio
   python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **드라이버 버전 문제**

   - NVIDIA 공식 사이트에서 최신 드라이버 다운로드
   - GeForce Experience로 업데이트

3. **CUDA 버전 불일치**
   - PyTorch가 지원하는 CUDA 버전 확인
   - 해당 버전의 CUDA Toolkit 설치

## 7. 학습 스크립트 실행

CUDA가 설치되면 자동으로 GPU를 사용합니다:

```bash
python train.py --pdf_dir ./pdf_documents
```

출력에서 다음을 확인:

```
Device: cuda
```

## 참고 사항

- **최소 요구사항**: NVIDIA GPU (Compute Capability 3.5+)
- **메모리**: 최소 4GB VRAM (권장: 8GB+)
- **드라이버**: 최신 NVIDIA 드라이버 필요

## 링크

- [NVIDIA CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
- [PyTorch 설치 가이드](https://pytorch.org/get-started/locally/)
- [CUDA 호환성 체크](https://pytorch.org/get-started/previous-versions/)
