# CUDA 환경 설정 가이드

## 문제: Python 3.14는 CUDA 버전 PyTorch 미지원

Python 3.14는 아직 베타 버전이라 PyTorch의 CUDA 빌드가 제공되지 않습니다.

## 해결 방법: Python 3.12 또는 3.13 사용

### 방법 1: 가상환경 생성 (권장)

```bash
# Python 3.12 또는 3.13 설치 (Microsoft Store 또는 python.org)
# 가상환경 생성
python3.12 -m venv venv_cuda

# 가상환경 활성화
.\venv_cuda\Scripts\Activate.ps1

# CUDA 버전 PyTorch 설치
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 확인
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

### 방법 2: Python 3.13 직접 사용

Python 3.13이 설치되어 있다면:

```bash
# Python 3.13으로 CUDA PyTorch 설치
py -3.13 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 방법 3: 현재 Python 3.14에서 CPU로 학습 (임시)

CUDA가 없어도 학습은 가능하지만 느립니다:

```bash
python train.py --pdf_dir ./pdf_documents
```

## Python 버전 확인

```bash
# 설치된 Python 버전 확인
py --list

# 또는
python --version
python3.12 --version
python3.13 --version
```

## 추천: Python 3.12 사용

가장 안정적이고 PyTorch CUDA 지원이 완벽합니다:

1. Python 3.12 다운로드: https://www.python.org/downloads/
2. 설치 시 "Add Python to PATH" 체크
3. 가상환경 생성 및 사용

## 빠른 설정 스크립트

```bash
# Python 3.12 가상환경 생성 및 CUDA PyTorch 설치
python3.12 -m venv venv_cuda
.\venv_cuda\Scripts\Activate.ps1
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## 확인

```python
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
```

