"""
프로덕션용 LLM 학습 스크립트
- Mixed precision training
- Gradient accumulation
- Learning rate scheduling
- Wandb 로깅
- 체크포인트 관리
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import json
import argparse
import math
from pathlib import Path
from model import LLM
from tokenizer import BPETokenizer
from dataset import TextDataset
from pdf_reader import read_pdfs_from_directory

# Mixed precision 지원 (CUDA가 있을 때만)
if torch.cuda.is_available():
    from torch.cuda.amp import autocast, GradScaler
else:
    # CPU에서는 mixed precision을 사용하지 않음
    class autocast:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
    
    class GradScaler:
        def __init__(self, *args, **kwargs):
            pass
        def scale(self, loss):
            return loss
        def unscale_(self, optimizer):
            pass
        def step(self, optimizer):
            optimizer.step()
        def update(self):
            pass


def train_epoch(model, dataloader, optimizer, criterion, scaler, device, 
                gradient_accumulation_steps=1, max_grad_norm=1.0):
    """한 에폭 학습"""
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    for step, batch in enumerate(tqdm(dataloader, desc="Training")):
        input_ids = batch['input_ids'].to(device)
        target_ids = batch['target_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # Mixed precision training
        with autocast():
            logits = model(input_ids, attention_mask=attention_mask)
            loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            loss = loss / gradient_accumulation_steps
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Gradient accumulation
        if (step + 1) % gradient_accumulation_steps == 0:
            # Gradient clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            # Optimizer step
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        total_loss += loss.item() * gradient_accumulation_steps
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """검증"""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            input_ids = batch['input_ids'].to(device)
            target_ids = batch['target_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            with autocast():
                logits = model(input_ids, attention_mask=attention_mask)
                loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def get_lr_scheduler(optimizer, num_training_steps, warmup_steps=1000):
    """Cosine annealing with warmup learning rate scheduler"""
    from torch.optim.lr_scheduler import LambdaLR
    
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return LambdaLR(optimizer, lr_lambda)


def main():
    parser = argparse.ArgumentParser(description='LLM 학습 스크립트')
    parser.add_argument('--config', type=str, default='config.json', help='설정 파일 경로')
    parser.add_argument('--data_file', type=str, help='학습 데이터 파일 경로')
    parser.add_argument('--pdf_dir', type=str, help='PDF 파일이 있는 디렉토리 경로')
    parser.add_argument('--pdf_chunk_size', type=int, default=None, help='PDF 텍스트를 분할할 청크 크기 (None이면 분할하지 않음)')
    parser.add_argument('--pdf_recursive', action='store_true', help='PDF 디렉토리의 하위 디렉토리도 검색')
    parser.add_argument('--save_extracted_text', type=str, help='추출된 텍스트를 저장할 파일 경로 (선택적)')
    parser.add_argument('--output_dir', type=str, default='checkpoints', help='출력 디렉토리')
    parser.add_argument('--resume', type=str, help='재개할 체크포인트 경로')
    parser.add_argument('--use_wandb', action='store_true', help='Wandb 로깅 사용')
    args = parser.parse_args()
    
    # 설정 로드
    if os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            config = json.load(f)
    else:
        # 기본 설정
        config = {
            'model': {
                'd_model': 1024,
                'num_heads': 16,
                'num_layers': 24,
                'd_ff': 4096,
                'max_seq_length': 2048,
                'dropout': 0.1,
                'use_flash_attention': True,
                'use_rope': True,
            },
            'training': {
                'batch_size': 4,
                'gradient_accumulation_steps': 8,
                'learning_rate': 3e-4,
                'num_epochs': 10,
                'warmup_steps': 1000,
                'max_grad_norm': 1.0,
                'weight_decay': 0.1,
            },
            'tokenizer': {
                'vocab_size': 50000,
                'min_frequency': 2,
            }
        }
        # 설정 저장
        with open(args.config, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print(f"기본 설정 파일 생성: {args.config}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # Wandb 초기화
    if args.use_wandb:
        try:
            import wandb
            wandb.init(project='llm-training', config=config)
        except ImportError:
            print("Wandb가 설치되지 않았습니다. pip install wandb로 설치하세요.")
            args.use_wandb = False
    
    # 데이터 로드
    texts = []
    
    # PDF 디렉토리에서 로드
    if args.pdf_dir and os.path.exists(args.pdf_dir):
        print(f"PDF 디렉토리에서 텍스트 추출: {args.pdf_dir}")
        texts = read_pdfs_from_directory(
            args.pdf_dir,
            recursive=args.pdf_recursive,
            chunk_size=args.pdf_chunk_size,
            min_chunk_length=50
        )
        
        if not texts:
            print("경고: PDF에서 텍스트를 추출할 수 없습니다.")
        else:
            print(f"PDF에서 {len(texts)}개의 텍스트 샘플 추출 완료")
        
        # 추출된 텍스트를 파일로 저장 (옵션)
        if args.save_extracted_text and texts:
            from pdf_reader import save_extracted_texts
            save_extracted_texts(texts, args.save_extracted_text)
    
    # 텍스트 파일에서 로드
    elif args.data_file and os.path.exists(args.data_file):
        print(f"데이터 파일 로드: {args.data_file}")
        with open(args.data_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
    
    # 데이터가 없으면 샘플 데이터 사용
    if not texts:
        print("경고: 데이터를 찾을 수 없어 샘플 데이터를 사용합니다.")
        texts = [
            "안녕하세요. 오늘 날씨가 좋네요.",
            "파이썬으로 머신러닝 모델을 만들고 있습니다.",
            "딥러닝은 인공지능의 한 분야입니다.",
            "자연어 처리는 컴퓨터가 인간의 언어를 이해하는 기술입니다.",
            "Transformer 모델은 어텐션 메커니즘을 사용합니다.",
        ] * 1000
        print("샘플 데이터 사용 중...")
    
    # 토크나이저 생성 및 학습
    print("토크나이저 학습 중...")
    tokenizer_path = os.path.join(args.output_dir, 'tokenizer.json')
    
    if os.path.exists(tokenizer_path):
        tokenizer = BPETokenizer()
        tokenizer.load(tokenizer_path)
        print(f"토크나이저 로드됨 (어휘 크기: {tokenizer.vocab_size})")
    else:
        tokenizer = BPETokenizer(vocab_size=config['tokenizer']['vocab_size'])
        tokenizer.train_from_texts(texts, min_frequency=config['tokenizer']['min_frequency'])
        os.makedirs(args.output_dir, exist_ok=True)
        tokenizer.save(tokenizer_path)
        print(f"토크나이저 학습 완료 (어휘 크기: {tokenizer.vocab_size})")
    
    # 데이터셋 생성
    dataset = TextDataset(texts=texts, tokenizer=tokenizer, max_length=config['model']['max_seq_length'])
    dataloader = DataLoader(
        dataset, 
        batch_size=config['training']['batch_size'], 
        shuffle=True,
        num_workers=4,
        pin_memory=True if device == 'cuda' else False
    )
    
    # 모델 생성
    model_config = config['model'].copy()
    model_config['vocab_size'] = tokenizer.vocab_size
    model = LLM(**model_config).to(device)
    
    # Compile 모델 (PyTorch 2.0+, Python 3.14 미지원)
    if hasattr(torch, 'compile'):
        import sys
        python_version = sys.version_info
        if python_version.major == 3 and python_version.minor >= 14:
            print("경고: Python 3.14+에서는 torch.compile이 지원되지 않습니다. 컴파일을 건너뜁니다.")
        else:
            try:
                model = torch.compile(model, mode='reduce-overhead')
                print("모델 컴파일 완료")
            except RuntimeError as e:
                print(f"경고: 모델 컴파일 실패 ({e}). 컴파일 없이 진행합니다.")
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"모델 파라미터 수: {num_params:,} ({num_params/1e9:.2f}B)")
    
    # 옵티마이저 및 손실 함수
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        betas=(0.9, 0.95)
    )
    
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    scaler = GradScaler()
    
    # Learning rate scheduler
    num_training_steps = len(dataloader) * config['training']['num_epochs']
    scheduler = get_lr_scheduler(
        optimizer, 
        num_training_steps, 
        warmup_steps=config['training']['warmup_steps']
    )
    
    # 체크포인트 재개
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume:
        print(f"체크포인트 로드: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        print(f"에폭 {start_epoch}부터 재개")
    
    # 학습 루프
    for epoch in range(start_epoch, config['training']['num_epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config['training']['num_epochs']}")
        print(f"{'='*60}")
        
        train_loss = train_epoch(
            model, dataloader, optimizer, criterion, scaler, device,
            gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
            max_grad_norm=config['training']['max_grad_norm']
        )
        
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # 검증 (마지막 에폭에서만)
        if (epoch + 1) % 1 == 0 or epoch == config['training']['num_epochs'] - 1:
            val_loss = validate(model, dataloader, criterion, device)
        else:
            val_loss = train_loss
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.2e}")
        
        # Wandb 로깅
        if args.use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': current_lr,
            })
        
        # 모델 저장
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Best model 저장
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': config,
                'vocab_size': tokenizer.vocab_size,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }
            torch.save(checkpoint, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"✓ Best model 저장됨 (Val Loss: {val_loss:.4f})")
        
        # 주기적 체크포인트 저장
        if (epoch + 1) % 5 == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'config': config,
                'vocab_size': tokenizer.vocab_size,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }
            torch.save(checkpoint, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pt'))
            print(f"✓ 체크포인트 저장됨 (Epoch {epoch+1})")
    
    print(f"\n{'='*60}")
    print("학습 완료!")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
