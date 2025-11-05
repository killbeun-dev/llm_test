# 프로덕션용 LLM 학습 프로젝트

파이썬과 PyTorch를 사용한 고성능 Transformer 기반 언어 모델 학습 프로젝트입니다.

## 주요 기능

### 모델 아키텍처

- **RoPE (Rotary Position Embedding)**: 위치 인코딩 개선
- **RMSNorm**: Root Mean Square Layer Normalization
- **Flash Attention**: 메모리 효율적인 어텐션 (PyTorch 2.0+)
- **SwiGLU Activation**: Feed-Forward 네트워크 최적화
- **Weight Tying**: Embedding과 출력 레이어 가중치 공유

### 학습 최적화

- **Mixed Precision Training**: FP16/BF16 지원으로 학습 속도 향상
- **Gradient Accumulation**: 대규모 배치 효과
- **Learning Rate Scheduling**: Cosine annealing with warmup
- **Gradient Clipping**: 학습 안정화
- **Model Compilation**: PyTorch 2.0+ 최적화

### 토크나이저

- **BPE (Byte-Pair Encoding)**: HuggingFace Tokenizers 사용
- 대규모 어휘 사전 지원 (기본 50,000 토큰)

### 모니터링

- **Wandb 통합**: 실시간 학습 모니터링 (선택적)
- 체크포인트 자동 저장
- 학습 메트릭 로깅

## 설치

Windows에서 `pip` 명령어가 작동하지 않는 경우 `python -m pip`를 사용하세요:

```bash
python -m pip install -r requirements.txt
```

## 프로젝트 구조

```
.
├── model.py          # 프로덕션용 Transformer 모델
├── tokenizer.py      # BPE 토크나이저
├── dataset.py        # 데이터셋 클래스
├── pdf_reader.py     # PDF 텍스트 추출 유틸리티
├── train.py          # 고급 학습 스크립트
├── generate.py       # 텍스트 생성 스크립트
├── config.json       # 설정 파일
└── requirements.txt  # 의존성 패키지
```

## 사용 방법

### 1. 설정 파일 준비

`config.json` 파일을 수정하여 모델 및 학습 설정을 조정할 수 있습니다:

```json
{
  "model": {
    "d_model": 1024,
    "num_heads": 16,
    "num_layers": 24,
    "d_ff": 4096,
    "max_seq_length": 2048,
    "dropout": 0.1,
    "use_flash_attention": true,
    "use_rope": true
  },
  "training": {
    "batch_size": 4,
    "gradient_accumulation_steps": 8,
    "learning_rate": 3e-4,
    "num_epochs": 10,
    "warmup_steps": 1000,
    "max_grad_norm": 1.0,
    "weight_decay": 0.1
  },
  "tokenizer": {
    "vocab_size": 50000,
    "min_frequency": 2
  }
}
```

### 2. 데이터 준비

#### 방법 1: 텍스트 파일 사용

텍스트 데이터를 파일로 준비합니다. 각 줄이 하나의 학습 샘플입니다:

```bash
# data.txt 예시
안녕하세요. 오늘 날씨가 좋네요.
파이썬으로 머신러닝 모델을 만들고 있습니다.
...
```

#### 방법 2: PDF 디렉토리 사용

PDF 파일이 있는 디렉토리를 지정하여 자동으로 텍스트를 추출합니다:

```bash
# PDF 디렉토리 지정
python train.py --pdf_dir ./pdf_documents

# 하위 디렉토리도 검색
python train.py --pdf_dir ./pdf_documents --pdf_recursive

# 텍스트를 청크로 분할 (긴 문서 처리)
python train.py --pdf_dir ./pdf_documents --pdf_chunk_size 1000

# 추출된 텍스트를 파일로 저장
python train.py --pdf_dir ./pdf_documents --save_extracted_text extracted_texts.txt
```

### 3. 모델 학습

기본 학습:

```bash
python train.py
```

데이터 파일 지정:

```bash
python train.py --data_file data.txt
```

PDF 디렉토리 지정:

```bash
python train.py --pdf_dir ./pdf_documents --pdf_recursive
```

설정 파일 지정:

```bash
python train.py --config config.json --data_file data.txt
```

Wandb 로깅 활성화:

```bash
python train.py --use_wandb
```

체크포인트에서 재개:

```bash
python train.py --resume checkpoints/checkpoint_epoch_5.pt
```

### 4. 텍스트 생성

대화형 생성:

```bash
python generate.py
```

프롬프트 지정:

```bash
python generate.py --prompt "안녕하세요"
```

생성 파라미터 조정:

```bash
python generate.py --prompt "안녕하세요" --max_tokens 200 --temperature 0.7 --top_p 0.95
```

## 모델 아키텍처 세부사항

### Transformer Block

- **Pre-norm Architecture**: 레이어 정규화를 attention/FFN 전에 적용
- **Residual Connections**: 모든 서브레이어에 잔차 연결
- **Dropout**: 과적합 방지

### Attention

- **Multi-Head Self-Attention**: 16개 헤드 (기본값)
- **Causal Masking**: 자동회귀 생성용
- **Flash Attention**: 메모리 효율적 계산 (선택적)

### Position Encoding

- **RoPE**: 상대적 위치 정보를 쿼리/키에 직접 인코딩
- 최대 시퀀스 길이: 2048 토큰 (기본값)

## 주요 하이퍼파라미터

### 모델 설정

- `d_model`: 모델 차원 (기본값: 1024)
- `num_heads`: Attention head 수 (기본값: 16)
- `num_layers`: Transformer 레이어 수 (기본값: 24)
- `d_ff`: Feed-Forward 네트워크 차원 (기본값: 4096)
- `max_seq_length`: 최대 시퀀스 길이 (기본값: 2048)

### 학습 설정

- `batch_size`: 배치 크기 (기본값: 4)
- `gradient_accumulation_steps`: 그래디언트 누적 (기본값: 8, 유효 배치: 32)
- `learning_rate`: 학습률 (기본값: 3e-4)
- `warmup_steps`: 워밍업 스텝 수 (기본값: 1000)
- `weight_decay`: 가중치 감쇠 (기본값: 0.1)

## 성능 최적화

### GPU 사용

- CUDA가 자동으로 감지되어 사용됩니다
- Mixed precision training으로 메모리 사용량 감소 및 속도 향상

### 메모리 효율성

- Flash Attention으로 어텐션 메모리 사용량 감소
- Gradient accumulation으로 큰 배치 효과 달성

### 학습 속도

- Model compilation (PyTorch 2.0+)으로 실행 속도 향상
- Multi-worker data loading으로 데이터 로딩 병렬화

## 체크포인트 관리

학습된 모델은 `checkpoints/` 디렉토리에 저장됩니다:

- `best_model.pt`: 최고 성능 모델
- `checkpoint_epoch_N.pt`: 주기적 체크포인트 (5 에폭마다)
- `tokenizer.json`: 토크나이저

## 주의사항

### 리소스 요구사항

- **GPU**: CUDA 지원 GPU 권장 (최소 8GB VRAM)
- **메모리**: 모델 크기에 따라 최소 16GB RAM 필요
- **스토리지**: 체크포인트 저장을 위한 충분한 디스크 공간

### 데이터

- 대규모 데이터셋 권장 (수백만 개 이상의 샘플)
- 고품질 데이터가 모델 성능에 중요합니다

## 라이선스

이 프로젝트는 상용 및 교육 목적으로 자유롭게 사용할 수 있습니다.
