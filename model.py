"""
프로덕션용 Transformer 기반 LLM 모델 구현
RoPE, RMSNorm, Flash Attention 지원
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None):
    """Rotary Position Embedding 적용"""
    # cos, sin shape: [seq_len, dim]
    # q, k shape: [batch_size, num_heads, seq_len, head_dim]
    seq_len = q.shape[-2]
    
    if cos.shape[0] < seq_len:
        # 필요한 길이만큼 확장
        cos = cos[:seq_len]
        sin = sin[:seq_len]
    
    # [seq_len, dim] -> [1, 1, seq_len, dim]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) - (rotate_half(k) * sin)
    return q_embed, k_embed


def rotate_half(x):
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm_x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * norm_x


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding"""
    def __init__(self, dim, max_position_embeddings=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids=None):
        if position_ids is None:
            seq_len = x.shape[-2]
            position_ids = torch.arange(seq_len, dtype=torch.long, device=x.device)
        else:
            # position_ids가 2D인 경우 (batch_size, seq_len) -> 첫 번째 배치 사용
            if position_ids.dim() > 1:
                position_ids = position_ids[0]  # 첫 번째 배치의 position_ids 사용
        
        # 1D position_ids로 변환
        position_ids = position_ids.flatten().float()
        
        freqs = torch.outer(position_ids, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention with Flash Attention support"""
    
    def __init__(self, d_model, num_heads, dropout=0.1, use_flash_attention=False):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.use_flash_attention = use_flash_attention and hasattr(F, 'scaled_dot_product_attention')
        
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None, position_ids=None, rope=None):
        batch_size, seq_len = x.size(0), x.size(1)
        
        # Linear transformations
        Q = self.W_q(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply Rotary Position Embedding
        if rope is not None:
            # position_ids를 1D로 변환 (배치 무시, 모든 배치가 같은 position_ids 사용)
            if position_ids is not None:
                if position_ids.dim() > 1:
                    position_ids_1d = position_ids[0]  # 첫 번째 배치의 position_ids
                else:
                    position_ids_1d = position_ids
            else:
                position_ids_1d = torch.arange(seq_len, dtype=torch.long, device=x.device)
            
            cos, sin = rope(x, position_ids_1d)
            Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
        
        # Flash Attention (PyTorch 2.0+)
        if self.use_flash_attention and mask is None:
            attn_output = F.scaled_dot_product_attention(
                Q, K, V,
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=True
            )
        else:
            # Standard attention
            scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
            
            # Attention mask 처리
            if mask is not None:
                # mask shape: [batch_size, seq_len]
                # 2D attention mask 생성: [batch_size, seq_len, seq_len]
                # 패딩 토큰은 어디와도 attend하지 않고, 다른 토큰도 패딩 토큰을 attend하지 않음
                if mask.dim() == 2:
                    # [batch_size, seq_len] -> [batch_size, seq_len, 1] * [batch_size, 1, seq_len]
                    # = [batch_size, seq_len, seq_len]
                    padding_mask_2d = mask.unsqueeze(-1) * mask.unsqueeze(-2)  # [bs, seq_len, seq_len]
                    # [batch_size, seq_len, seq_len] -> [batch_size, 1, seq_len, seq_len]
                    padding_mask_2d = padding_mask_2d.unsqueeze(1)
                    # 패딩 위치를 -inf로 설정
                    scores = scores.masked_fill(padding_mask_2d == 0, -1e9)
                
                # Causal mask도 적용 (언어 모델링이므로)
                causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
            else:
                # Causal mask만 적용
                causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
                scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
            
            attn_weights = torch.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            attn_output = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        # Final linear layer
        output = self.W_o(attn_output)
        return output


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network with SwiGLU"""
    
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(self.dropout(gate * up))


class TransformerBlock(nn.Module):
    """Transformer Decoder Block with RMSNorm"""
    
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, use_flash_attention=False, use_rope=True, max_seq_length=2048):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads, dropout, use_flash_attention)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.use_rope = use_rope
        self.rope = RotaryEmbedding(d_model // num_heads, max_seq_length) if use_rope else None
        
    def forward(self, x, mask=None, position_ids=None):
        # Self-attention with residual connection
        residual = x
        x = self.norm1(x)
        attn_output = self.attention(x, mask, position_ids, self.rope)
        x = residual + self.dropout1(attn_output)
        
        # Feed-forward with residual connection
        residual = x
        x = self.norm2(x)
        ff_output = self.feed_forward(x)
        x = residual + self.dropout2(ff_output)
        
        return x


class LLM(nn.Module):
    """프로덕션용 Language Model (Decoder-only Transformer)"""
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 1024,
        num_heads: int = 16,
        num_layers: int = 24,
        d_ff: int = 4096,
        max_seq_length: int = 2048,
        dropout: float = 0.1,
        use_flash_attention: bool = True,
        use_rope: bool = True,
        tie_weights: bool = True,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.max_seq_length = max_seq_length
        
        # Embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout, use_flash_attention, use_rope, max_seq_length)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.ln_f = RMSNorm(d_model)
        
        # Output projection
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        
        # Weight tying
        if tie_weights:
            self.lm_head.weight = self.token_embedding.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, input_ids, attention_mask=None, position_ids=None):
        # Embedding
        x = self.token_embedding(input_ids) * math.sqrt(self.d_model)
        x = self.dropout(x)
        
        # Generate position IDs if not provided
        if position_ids is None:
            seq_len = input_ids.size(1)
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(input_ids.size(0), -1)
        
        # Pass through transformer blocks
        for block in self.transformer_blocks:
            x = block(x, attention_mask, position_ids)
        
        # Final layer norm
        x = self.ln_f(x)
        
        # Output projection
        logits = self.lm_head(x)
        
        return logits
    
    def generate(
        self,
        input_ids,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
    ):
        """고급 텍스트 생성"""
        self.eval()
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_new_tokens):
                # Forward pass
                logits = self.forward(generated)
                
                # 마지막 토큰의 로짓만 사용
                next_token_logits = logits[0, -1, :] / temperature
                
                # Repetition penalty
                if repetition_penalty != 1.0:
                    for token_id in set(generated[0].tolist()):
                        if token_id != pad_token_id:
                            next_token_logits[token_id] /= repetition_penalty
                
                # Top-k 필터링
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = -float('Inf')
                
                # Top-p (nucleus) 필터링
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = -float('Inf')
                
                # 샘플링
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # 생성된 토큰 추가
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
                
                # EOS 토큰이면 종료
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    break
        
        return generated
