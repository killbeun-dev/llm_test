@echo off
echo ========================================
echo CUDA PyTorch 설치 스크립트
echo ========================================
echo.
echo 현재 상태:
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
echo.
echo 기존 PyTorch 제거 중...
python -m pip uninstall torch torchvision torchaudio -y
echo.
echo CUDA 버전 PyTorch 설치 중...
echo CUDA 12.1 버전 설치 (RTX 3050과 호환)
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
echo.
echo 설치 확인:
python -c "import torch; print('='*50); print('PyTorch 버전:', torch.__version__); print('CUDA 사용 가능:', torch.cuda.is_available()); print('CUDA 버전:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('GPU 이름:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'); print('='*50)"
echo.
pause

