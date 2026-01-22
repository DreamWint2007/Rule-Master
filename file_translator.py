import pdfplumber
from docx import Document

def trans_file(file_path: str, output_path: str):
    with open(file_path, 'r', encoding='utf-8') as file:
        # 获取文件后缀
        file_suffix = file_path.split('.')[-1]
        if file_suffix == 'pdf':
            return pdf2txt(file_path, output_path)
        elif file_suffix == 'docx':
            return docx2txt(file_path, output_path)
        else:
            raise ValueError(f"Unsupported file type: {file_suffix}")

def pdf2txt(file_path: str, output_path: str):
    # 使用pdfplumber将pdf转换为txt
    text = ""
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text()
        with open(output_path, 'w', encoding='utf-8') as file:
            file.write(text)
    return True

def docx2txt(file_path: str, output_path: str):
    # 使用python-docx将docx转换为txt
    doc = Document(file_path)
    text = '\n'.join([paragraph.text for paragraph in doc.paragraphs])
    with open(output_path, 'w', encoding='utf-8') as file:
        file.write(text)
    return True
