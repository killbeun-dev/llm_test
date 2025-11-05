"""
프로덕션용 데이터셋 클래스
"""
import torch
from torch.utils.data import Dataset
from typing import List, Optional
import os


class TextDataset(Dataset):
    """텍스트 데이터셋 - 파일 기반 로딩 지원"""
    
    def __init__(self, texts: Optional[List[str]] = None, tokenizer=None, 
                 max_length: int = 2048, data_file: Optional[str] = None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        if data_file and os.path.exists(data_file):
            # 파일에서 텍스트 로드
            self.texts = self._load_from_file(data_file)
        elif texts:
            self.texts = texts
        else:
            raise ValueError("texts 또는 data_file을 제공해야 합니다.")
        
        # 토크나이저가 없으면 빈 리스트 (토크나이저 학습 후 사용)
        if tokenizer is None:
            raise ValueError("tokenizer를 제공해야 합니다.")
    
    def _load_from_file(self, filepath: str) -> List[str]:
        """파일에서 텍스트 로드"""
        texts = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
        return texts
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # 토크나이징
        token_ids = self.tokenizer.encode(text, add_special_tokens=True)
        
        # BOS/EOS 토큰 추가
        if self.tokenizer.bos_token_id is not None:
            token_ids = [self.tokenizer.bos_token_id] + token_ids
        if self.tokenizer.eos_token_id is not None:
            token_ids = token_ids + [self.tokenizer.eos_token_id]
        
        # 길이 조정
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
            # 마지막이 EOS가 아니면 EOS 추가
            if token_ids[-1] != self.tokenizer.eos_token_id:
                token_ids[-1] = self.tokenizer.eos_token_id
        else:
            # 패딩
            pad_length = self.max_length - len(token_ids)
            token_ids = token_ids + [self.tokenizer.pad_token_id] * pad_length
        
        # 입력과 타겟 생성 (언어 모델링을 위해 shift)
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)
        
        # Attention mask 생성
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        return {
            'input_ids': input_ids,
            'target_ids': target_ids,
            'attention_mask': attention_mask
        }
