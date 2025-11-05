"""
PDF 문서 읽기 유틸리티
"""
import os
from pathlib import Path
from typing import List, Optional
import re


def extract_text_from_pdf(pdf_path: str, use_pdfplumber: bool = True) -> str:
    """
    PDF 파일에서 텍스트 추출
    
    Args:
        pdf_path: PDF 파일 경로
        use_pdfplumber: pdfplumber 사용 여부 (True면 pdfplumber, False면 pypdf)
    
    Returns:
        추출된 텍스트
    """
    text = ""
    
    try:
        if use_pdfplumber:
            import pdfplumber
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        else:
            import pypdf
            with open(pdf_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
    except Exception as e:
        print(f"경고: {pdf_path}에서 텍스트 추출 실패: {e}")
        # pdfplumber 실패 시 pypdf로 재시도
        if use_pdfplumber:
            try:
                import pypdf
                with open(pdf_path, 'rb') as file:
                    pdf_reader = pypdf.PdfReader(file)
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
            except Exception as e2:
                print(f"pypdf로도 실패: {e2}")
    
    return text


def clean_text(text: str) -> str:
    """
    추출된 텍스트 정리
    - 연속된 공백 제거
    - 특수 문자 정리
    - 빈 줄 정리
    """
    # 연속된 공백을 하나로
    text = re.sub(r'\s+', ' ', text)
    # 연속된 줄바꿈을 두 개로 제한
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    # 앞뒤 공백 제거
    text = text.strip()
    return text


def split_text_into_chunks(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    긴 텍스트를 작은 청크로 분할
    
    Args:
        text: 분할할 텍스트
        chunk_size: 청크 크기 (문자 수)
        overlap: 청크 간 겹치는 부분 (문자 수)
    
    Returns:
        텍스트 청크 리스트
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # 문장 경계에서 자르기 (가능한 경우)
        if end < len(text):
            # 문장 끝(., !, ?, \n)을 찾아서 자르기
            for punct in ['. ', '.\n', '! ', '!\n', '? ', '?\n', '\n\n']:
                last_punct = text.rfind(punct, start, end)
                if last_punct != -1:
                    end = last_punct + len(punct)
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap  # 겹치는 부분만큼 앞으로 이동
    
    return chunks


def read_pdfs_from_directory(
    directory: str,
    recursive: bool = True,
    chunk_size: Optional[int] = None,
    min_chunk_length: int = 50,
    use_pdfplumber: bool = True
) -> List[str]:
    """
    디렉토리에서 모든 PDF 파일을 읽어서 텍스트 추출
    
    Args:
        directory: PDF 파일이 있는 디렉토리
        recursive: 하위 디렉토리도 검색할지 여부
        chunk_size: 텍스트를 분할할 크기 (None이면 분할하지 않음)
        min_chunk_length: 최소 청크 길이 (이보다 짧으면 제외)
        use_pdfplumber: pdfplumber 사용 여부
    
    Returns:
        추출된 텍스트 리스트 (페이지별 또는 청크별)
    """
    directory_path = Path(directory)
    
    if not directory_path.exists():
        raise ValueError(f"디렉토리가 존재하지 않습니다: {directory}")
    
    # PDF 파일 찾기
    if recursive:
        pdf_files = list(directory_path.rglob("*.pdf"))
    else:
        pdf_files = list(directory_path.glob("*.pdf"))
    
    if not pdf_files:
        print(f"경고: {directory}에 PDF 파일을 찾을 수 없습니다.")
        return []
    
    print(f"발견된 PDF 파일 수: {len(pdf_files)}")
    
    all_texts = []
    
    for pdf_file in pdf_files:
        print(f"처리 중: {pdf_file.name}")
        try:
            # PDF에서 텍스트 추출
            text = extract_text_from_pdf(str(pdf_file), use_pdfplumber=use_pdfplumber)
            
            if not text.strip():
                print(f"  경고: {pdf_file.name}에서 텍스트를 추출할 수 없습니다.")
                continue
            
            # 텍스트 정리
            text = clean_text(text)
            
            if chunk_size:
                # 청크로 분할
                chunks = split_text_into_chunks(text, chunk_size=chunk_size)
                # 최소 길이 이상인 청크만 추가
                chunks = [chunk for chunk in chunks if len(chunk) >= min_chunk_length]
                all_texts.extend(chunks)
                print(f"  → {len(chunks)}개 청크 생성")
            else:
                # 전체 텍스트를 하나의 샘플로
                if len(text) >= min_chunk_length:
                    all_texts.append(text)
                    print(f"  → 1개 샘플 생성 ({len(text)} 문자)")
        
        except Exception as e:
            print(f"  오류: {pdf_file.name} 처리 실패: {e}")
            continue
    
    print(f"\n총 {len(all_texts)}개의 텍스트 샘플 추출 완료")
    return all_texts


def save_extracted_texts(texts: List[str], output_file: str):
    """
    추출된 텍스트를 파일로 저장
    
    Args:
        texts: 텍스트 리스트
        output_file: 출력 파일 경로
    """
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for text in texts:
            f.write(text + '\n\n')
    
    print(f"텍스트 저장 완료: {output_file}")


if __name__ == '__main__':
    # 테스트용
    import argparse
    
    parser = argparse.ArgumentParser(description='PDF에서 텍스트 추출')
    parser.add_argument('--pdf_dir', type=str, required=True, help='PDF 파일이 있는 디렉토리')
    parser.add_argument('--output', type=str, help='출력 파일 경로 (선택적)')
    parser.add_argument('--chunk_size', type=int, default=None, help='텍스트 청크 크기')
    parser.add_argument('--recursive', action='store_true', help='하위 디렉토리도 검색')
    args = parser.parse_args()
    
    texts = read_pdfs_from_directory(
        args.pdf_dir,
        recursive=args.recursive,
        chunk_size=args.chunk_size
    )
    
    if args.output:
        save_extracted_texts(texts, args.output)
    else:
        print(f"\n추출된 텍스트 샘플 수: {len(texts)}")
        if texts:
            print(f"\n첫 번째 샘플 (처음 200자):")
            print(texts[0][:200] + "...")

