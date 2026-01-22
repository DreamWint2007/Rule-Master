"""
RAG问答系统主程序
功能：
1. 输入文本路径，进行向量化
2. 输入用户问题，根据问题匹配相关文本
3. 将匹配的文本和问题打包发送给DeepSeek API
"""
import os
import json
from pathlib import Path
from typing import List, Optional
import requests

from rag_preprocessor import RAGPreprocessor


class DeepSeekClient:
    """DeepSeek API客户端"""
    
    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com"):
        """
        初始化DeepSeek客户端
        
        Args:
            api_key: DeepSeek API密钥
            base_url: API基础URL
        """
        self.api_key = api_key
        self.base_url = base_url
        self.chat_url = f"{base_url}/v1/chat/completions"
    
    def chat(
        self,
        messages: List[dict],
        model: str = "deepseek-chat",
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> str:
        """
        调用DeepSeek API进行对话
        
        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}]
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大token数
        
        Returns:
            API返回的回复内容
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        data = {
            "model": model,
            "messages": messages,
            "temperature": temperature
        }
        
        if max_tokens:
            data["max_tokens"] = max_tokens
        
        try:
            response = requests.post(
                self.chat_url,
                headers=headers,
                json=data,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            return result["choices"][0]["message"]["content"]
        
        except requests.exceptions.RequestException as e:
            raise Exception(f"DeepSeek API调用失败: {e}")


class RAGQASystem:
    """RAG问答系统"""
    
    def __init__(
        self,
        api_key: str,
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        vector_db_path: str = "./vector_db",
        collection_name: str = "documents",
        top_k: int = 3
    ):
        """
        初始化RAG问答系统
        
        Args:
            api_key: DeepSeek API密钥
            embedding_model: 向量化模型名称
            chunk_size: 文本分块大小
            chunk_overlap: 分块重叠大小
            vector_db_path: 向量数据库路径
            collection_name: 集合名称
            top_k: 检索相关文本的数量
        """
        self.preprocessor = RAGPreprocessor(
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_db_path=vector_db_path,
            collection_name=collection_name
        )
        self.deepseek_client = DeepSeekClient(api_key)
        self.top_k = top_k
    
    def vectorize_file(self, file_path: str, clear_existing: bool = False):
        """
        向量化文件
        
        Args:
            file_path: 文件路径
            clear_existing: 是否清空现有数据
        
        Returns:
            成功返回文本块数量，失败抛出异常
        """
        print(f"\n{'='*60}")
        print(f"开始向量化文件: {file_path}")
        print(f"{'='*60}")
        
        num_chunks = self.preprocessor.process_file(
            file_path=file_path,
            metadata={"source": file_path},
            clear_existing=clear_existing
        )
        print(f"\n✓ 向量化完成！共生成 {num_chunks} 个文本块")
        return num_chunks
    
    def ask_question(self, question: str) -> str:
        """
        根据问题检索相关文本并调用DeepSeek API
        
        Args:
            question: 用户问题
        
        Returns:
            DeepSeek API返回的答案
        """
        print(f"\n{'='*60}")
        print(f"问题: {question}")
        print(f"{'='*60}")
        
        # 1. 检索相关文本
        print(f"\n正在检索相关文本（top_k={self.top_k}）...")
        similar_docs = self.preprocessor.search_similar(question, top_k=self.top_k)
        
        if not similar_docs:
            return "抱歉，未找到相关的文本内容。请先向量化一些文档。"
        
        # 2. 构建上下文
        context = "\n\n".join([
            f"[相关文本 {i+1}]\n{doc['content']}"
            for i, doc in enumerate(similar_docs)
        ])
        
        print(f"\n找到 {len(similar_docs)} 条相关文本:")
        for i, doc in enumerate(similar_docs, 1):
            print(f"  {i}. {doc['content'][:100]}...")
        
        # 3. 构建提示词
        prompt = f"""基于以下相关文本内容，回答用户的问题。

相关文本内容：
{context}

用户问题：{question}

请根据上述相关文本内容回答问题。如果相关文本中没有足够的信息，请说明这一点。
回答时请尽量引用相关文本中的具体内容。"""

        # 4. 调用DeepSeek API
        print(f"\n正在调用DeepSeek API...")
        messages = [
            {"role": "user", "content": prompt}
        ]
        
        try:
            answer = self.deepseek_client.chat(messages)
            print(f"\n✓ 获取到回答")
            return answer
        except Exception as e:
            return f"调用DeepSeek API失败: {e}"
    
    def get_info(self):
        """获取系统信息"""
        info = self.preprocessor.get_collection_info()
        return info


def load_api_key(file_path: str = "test_apikey_deepseek.txt") -> str:
    """
    从文件加载API密钥
    
    Args:
        file_path: API密钥文件路径
    
    Returns:
        API密钥字符串
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            api_key = f.read().strip()
        return api_key
    except FileNotFoundError:
        print(f"警告: 未找到API密钥文件 {file_path}")
        return ""


def main():
    """主程序入口"""
    print("="*60)
    print("RAG问答系统")
    print("="*60)
    
    # 加载API密钥
    api_key = load_api_key()
    if not api_key:
        api_key = input("请输入DeepSeek API密钥: ").strip()
        if not api_key:
            print("错误: 需要API密钥才能使用")
            return
    
    # 初始化系统
    print("\n正在初始化系统...")
    qa_system = RAGQASystem(api_key=api_key)
    print("系统初始化完成！")
    
    # 主循环
    while True:
        print("\n" + "="*60)
        print("请选择操作:")
        print("1. 向量化文本文件")
        print("2. 提问")
        print("3. 查看系统信息")
        print("4. 退出")
        print("="*60)
        
        choice = input("\n请输入选项 (1-4): ").strip()
        
        if choice == "1":
            # 向量化文件
            file_path = input("\n请输入文本文件路径: ").strip()
            if not file_path:
                print("错误: 文件路径不能为空")
                continue
            
            clear = input("是否清空现有数据? (y/n, 默认n): ").strip().lower() == 'y'
            qa_system.vectorize_file(file_path, clear_existing=clear)
        
        elif choice == "2":
            # 提问
            # 检查是否有向量化的数据
            info = qa_system.get_info()
            if info["document_count"] == 0:
                print("\n警告: 向量数据库中还没有数据，请先向量化一些文档")
                continue
            
            question = input("\n请输入您的问题: ").strip()
            if not question:
                print("错误: 问题不能为空")
                continue
            
            answer = qa_system.ask_question(question)
            
            print("\n" + "="*60)
            print("回答:")
            print("="*60)
            print(answer)
        
        elif choice == "3":
            # 查看系统信息
            info = qa_system.get_info()
            print("\n系统信息:")
            print(f"  集合名称: {info['collection_name']}")
            print(f"  文档数量: {info['document_count']}")
            print(f"  向量数据库路径: {info['vector_db_path']}")
        
        elif choice == "4":
            # 退出
            print("\n感谢使用！再见！")
            break
        
        else:
            print("\n错误: 无效的选项，请重新选择")


if __name__ == "__main__":
    main()
