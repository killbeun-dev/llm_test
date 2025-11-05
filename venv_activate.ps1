# CUDA 가상환경 활성화 스크립트
# PowerShell에서 실행: .\venv_activate.ps1

Write-Host "CUDA 가상환경 활성화 중..." -ForegroundColor Green
.\venv_cuda\Scripts\Activate.ps1

Write-Host "`nCUDA 상태 확인:" -ForegroundColor Green
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

Write-Host "`n가상환경이 활성화되었습니다!" -ForegroundColor Green
Write-Host "학습 시작: python train.py --pdf_dir ./pdf_documents" -ForegroundColor Yellow

