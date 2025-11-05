"""
프로덕션용 텍스트 생성 스크립트
"""
import torch
import argparse
from model import LLM
from tokenizer import BPETokenizer


def load_model(checkpoint_path, tokenizer_path, device):
    """모델과 토크나이저 로드"""
    # 체크포인트 로드
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # 모델 생성
    vocab_size = config.get('vocab_size')
    if vocab_size is None:
        # 토크나이저에서 vocab_size 가져오기
        temp_tokenizer = BPETokenizer()
        temp_tokenizer.load(tokenizer_path)
        vocab_size = temp_tokenizer.vocab_size
    
    model_config = config.get('model', {})
    model = LLM(
        vocab_size=vocab_size,
        d_model=model_config.get('d_model', 1024),
        num_heads=model_config.get('num_heads', 16),
        num_layers=model_config.get('num_layers', 24),
        d_ff=model_config.get('d_ff', 4096),
        max_seq_length=model_config.get('max_seq_length', 2048),
        dropout=model_config.get('dropout', 0.1),
        use_flash_attention=model_config.get('use_flash_attention', True),
        use_rope=model_config.get('use_rope', True),
    )
    
    # 가중치 로드
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Compile (선택적, Python 3.14 미지원)
    if hasattr(torch, 'compile'):
        import sys
        python_version = sys.version_info
        if python_version.major == 3 and python_version.minor >= 14:
            # Python 3.14+에서는 torch.compile 미지원
            pass
        else:
            try:
                model = torch.compile(model, mode='reduce-overhead')
            except RuntimeError:
                # 컴파일 실패 시 건너뜀
                pass
    
    model.to(device)
    model.eval()
    
    # 토크나이저 로드
    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_path)
    
    return model, tokenizer


def generate_text(
    model, 
    tokenizer, 
    prompt, 
    max_new_tokens=100, 
    temperature=0.8, 
    top_k=50, 
    top_p=0.9,
    repetition_penalty=1.1,
    device='cpu'
):
    """텍스트 생성"""
    # 프롬프트 인코딩
    input_ids = tokenizer.encode(prompt, add_special_tokens=True)
    
    # BOS 토큰 추가
    if tokenizer.bos_token_id is not None:
        input_ids = [tokenizer.bos_token_id] + input_ids
    
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    
    # 생성
    generated_ids = model.generate(
        input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    
    # 디코딩 (프롬프트 제외)
    generated_tokens = generated_ids[0][len(input_ids):].cpu().tolist()
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    return generated_text


def main():
    parser = argparse.ArgumentParser(description='텍스트 생성 스크립트')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pt', help='체크포인트 경로')
    parser.add_argument('--tokenizer', type=str, default='checkpoints/tokenizer.json', help='토크나이저 경로')
    parser.add_argument('--prompt', type=str, help='생성할 프롬프트')
    parser.add_argument('--max_tokens', type=int, default=100, help='최대 생성 토큰 수')
    parser.add_argument('--temperature', type=float, default=0.8, help='Temperature')
    parser.add_argument('--top_k', type=int, default=50, help='Top-k')
    parser.add_argument('--top_p', type=float, default=0.9, help='Top-p')
    parser.add_argument('--repetition_penalty', type=float, default=1.1, help='Repetition penalty')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # 모델 로드
    print("모델 로드 중...")
    try:
        model, tokenizer = load_model(args.checkpoint, args.tokenizer, device)
        print("모델 로드 완료!")
        print(f"어휘 크기: {tokenizer.vocab_size}")
    except FileNotFoundError as e:
        print(f"에러: 모델 파일을 찾을 수 없습니다: {e}")
        print("먼저 train.py를 실행하여 모델을 학습하세요.")
        return
    
    # 단일 프롬프트 생성
    if args.prompt:
        print(f"\n프롬프트: {args.prompt}")
        print("-" * 60)
        generated = generate_text(
            model, tokenizer, args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=device
        )
        print(f"생성된 텍스트: {generated}")
        return
    
    # 대화형 생성
    print("\n텍스트 생성을 시작합니다. 'quit'를 입력하면 종료됩니다.")
    print("-" * 60)
    
    while True:
        prompt = input("\n프롬프트 입력: ")
        if prompt.lower() in ['quit', 'exit', 'q']:
            break
        
        if not prompt.strip():
            continue
        
        generated = generate_text(
            model, tokenizer, prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            device=device
        )
        
        print(f"\n생성된 텍스트: {generated}")
        print("-" * 60)


if __name__ == '__main__':
    main()
