"""
프로덕션용 BPE 토크나이저 구현
"""
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, processors
from tokenizers.normalizers import NFD, Lowercase, StripAccents, Sequence
from typing import List, Optional
import json
import os


class BPETokenizer:
    """HuggingFace Tokenizers를 사용한 BPE 토크나이저"""
    
    def __init__(self, vocab_size: int = 50000):
        self.vocab_size = vocab_size
        self.tokenizer = None
        self.eos_token_id = None
        self.pad_token_id = None
        self.bos_token_id = None
        self.unk_token_id = None
    
    def train(self, files: List[str] or str, min_frequency: int = 2):
        """파일 또는 파일 리스트로부터 토크나이저 학습"""
        # BPE 모델 초기화
        tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
        
        # 정규화 - Sequence를 사용하여 여러 normalizer 결합
        tokenizer.normalizer = Sequence([NFD(), Lowercase(), StripAccents()])
        
        # 전처리: 공백과 구두점 분리
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        
        # 파일 리스트로 변환
        if isinstance(files, str):
            files = [files]
        
        # 학습
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=min_frequency,
            special_tokens=["<PAD>", "<UNK>", "<BOS>", "<EOS>"],
            show_progress=True
        )
        
        tokenizer.train(files, trainer)
        
        # 후처리: BOS/EOS 토큰 추가
        tokenizer.post_processor = processors.ByteLevel(False)
        
        # BOS/EOS 프로세서 설정
        tokenizer.enable_padding(pad_id=0, pad_token="<PAD>")
        tokenizer.enable_truncation(max_length=2048)
        
        self.tokenizer = tokenizer
        
        # 특수 토큰 ID 저장
        self.pad_token_id = tokenizer.token_to_id("<PAD>")
        self.unk_token_id = tokenizer.token_to_id("<UNK>")
        self.bos_token_id = tokenizer.token_to_id("<BOS>")
        self.eos_token_id = tokenizer.token_to_id("<EOS>")
        
        return self
    
    def train_from_texts(self, texts: List[str], min_frequency: int = 2):
        """텍스트 리스트로부터 토크나이저 학습"""
        import tempfile
        
        # 임시 파일에 텍스트 저장
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8') as f:
            for text in texts:
                f.write(text + '\n')
            temp_file = f.name
        
        try:
            self.train([temp_file], min_frequency)
        finally:
            os.unlink(temp_file)
        
        return self
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """텍스트를 토큰 ID 리스트로 변환"""
        if self.tokenizer is None:
            raise ValueError("토크나이저가 학습되지 않았습니다. train() 또는 train_from_texts()를 먼저 호출하세요.")
        
        encoding = self.tokenizer.encode(text)
        return encoding.ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """토큰 ID 리스트를 텍스트로 변환"""
        if self.tokenizer is None:
            raise ValueError("토크나이저가 로드되지 않았습니다.")
        
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    
    def save(self, filepath: str):
        """토크나이저 저장"""
        if self.tokenizer is None:
            raise ValueError("저장할 토크나이저가 없습니다.")
        
        # 토크나이저 저장
        self.tokenizer.save(filepath)
        
        # 메타데이터 저장
        meta_file = filepath.replace('.json', '_meta.json')
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab_size': self.vocab_size,
                'pad_token_id': self.pad_token_id,
                'unk_token_id': self.unk_token_id,
                'bos_token_id': self.bos_token_id,
                'eos_token_id': self.eos_token_id,
            }, f, indent=2)
    
    def load(self, filepath: str):
        """토크나이저 로드"""
        self.tokenizer = Tokenizer.from_file(filepath)
        
        # 메타데이터 로드
        meta_file = filepath.replace('.json', '_meta.json')
        if os.path.exists(meta_file):
            with open(meta_file, 'r', encoding='utf-8') as f:
                meta = json.load(f)
                self.vocab_size = meta.get('vocab_size', self.tokenizer.get_vocab_size())
                self.pad_token_id = meta.get('pad_token_id', self.tokenizer.token_to_id("<PAD>"))
                self.unk_token_id = meta.get('unk_token_id', self.tokenizer.token_to_id("<UNK>"))
                self.bos_token_id = meta.get('bos_token_id', self.tokenizer.token_to_id("<BOS>"))
                self.eos_token_id = meta.get('eos_token_id', self.tokenizer.token_to_id("<EOS>"))
        else:
            # 기본값 설정
            self.pad_token_id = self.tokenizer.token_to_id("<PAD>")
            self.unk_token_id = self.tokenizer.token_to_id("<UNK>")
            self.bos_token_id = self.tokenizer.token_to_id("<BOS>")
            self.eos_token_id = self.tokenizer.token_to_id("<EOS>")
    
    @property
    def vocab_size(self):
        if self.tokenizer:
            return self.tokenizer.get_vocab_size()
        return self._vocab_size
    
    @vocab_size.setter
    def vocab_size(self, value):
        self._vocab_size = value
