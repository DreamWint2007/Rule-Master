"""
RAG文本向量化预处理器
支持将文本文件进行分块、向量化并保存到向量数据库
"""
import os
import json
from typing import List, Optional
from pathlib import Path

try:
    try:
        # 尝试新版本langchain的导入方式
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from langchain_core.documents import Document
    except ImportError:
        # 回退到旧版本langchain的导入方式
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain.schema import Document
    
    from sentence_transformers import SentenceTransformer
    import chromadb
    from chromadb.config import Settings
except ImportError as e:
    print(f"缺少必要的依赖包: {e}")
    print("请运行: pip install -r requirements.txt")
    raise


class RAGPreprocessor:
    """RAG文本预处理器，负责文本分块、向量化和存储"""
    
    def __init__(
        self,
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        vector_db_path: str = "./vector_db",
        collection_name: str = "documents"
    ):
        """
        初始化RAG预处理器
        
        Args:
            embedding_model: 用于向量化的模型名称（支持中英文）
            chunk_size: 文本分块大小
            chunk_overlap: 分块重叠大小
            vector_db_path: 向量数据库存储路径
            collection_name: 集合名称
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vector_db_path = vector_db_path
        self.collection_name = collection_name
        
        # 初始化文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""]
        )
        
        # 初始化向量化模型
        print(f"正在加载向量化模型: {embedding_model}...")
        self.embedding_model = SentenceTransformer(embedding_model)
        print("模型加载完成")
        
        # 初始化向量数据库
        self._init_vector_db()
    
    def _init_vector_db(self):
        """初始化ChromaDB向量数据库"""
        # 确保目录存在
        os.makedirs(self.vector_db_path, exist_ok=True)
        
        # 创建ChromaDB客户端
        self.client = chromadb.PersistentClient(
            path=self.vector_db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # 获取或创建集合
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"已连接到现有集合: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "文档向量存储集合"}
            )
            print(f"已创建新集合: {self.collection_name}")
    
    def load_text_from_file(self, file_path: str) -> str:
        """
        从文件加载文本
        
        Args:
            file_path: 文件路径（支持.txt, .md等文本文件）
        
        Returns:
            文件内容字符串
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return text
    
    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> List[Document]:
        """
        将文本分割成块
        
        Args:
            text: 要分割的文本
            metadata: 可选的元数据
        
        Returns:
            Document对象列表
        """
        # 使用langchain的文本分割器
        documents = self.text_splitter.create_documents([text])
        
        # 添加元数据
        if metadata:
            for doc in documents:
                doc.metadata.update(metadata)
        
        return documents
    
    def embed_documents(self, documents: List[Document]) -> List[List[float]]:
        """
        将文档列表向量化
        
        Args:
            documents: Document对象列表
        
        Returns:
            向量列表
        """
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()
    
    def save_to_vector_db(
        self,
        documents: List[Document],
        embeddings: List[List[float]],
        ids: Optional[List[str]] = None
    ):
        """
        将文档和向量保存到向量数据库
        
        Args:
            documents: Document对象列表
            embeddings: 向量列表
            ids: 可选的ID列表，如果不提供则自动生成
        """
        if len(documents) != len(embeddings):
            raise ValueError("文档数量和向量数量不匹配")
        
        # 生成ID
        if ids is None:
            existing_count = self.collection.count()
            ids = [f"doc_{existing_count + i}" for i in range(len(documents))]
        
        # 准备数据
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # 添加到集合
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"已保存 {len(documents)} 个文档块到向量数据库")
    
    def process_file(
        self,
        file_path: str,
        metadata: Optional[dict] = None,
        clear_existing: bool = False
    ):
        """
        处理文件：加载、分块、向量化并保存
        
        Args:
            file_path: 文件路径
            metadata: 可选的元数据（如文件名、来源等）
            clear_existing: 是否清空现有数据
        """
        print(f"开始处理文件: {file_path}")
        
        # 清空现有数据（如果需要）
        if clear_existing:
            try:
                self.client.delete_collection(name=self.collection_name)
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "文档向量存储集合"}
                )
                print("已清空现有数据")
            except:
                pass
        
        # 加载文本
        text = self.load_text_from_file(file_path)
        print(f"文本长度: {len(text)} 字符")
        
        # 添加文件信息到元数据
        file_metadata = {
            "source": str(file_path),
            "file_name": Path(file_path).name
        }
        if metadata:
            file_metadata.update(metadata)
        
        # 分块
        print("正在分割文本...")
        documents = self.chunk_text(text, file_metadata)
        print(f"已分割为 {len(documents)} 个文本块")
        
        # 向量化
        print("正在生成向量...")
        embeddings = self.embed_documents(documents)
        print("向量化完成")
        
        # 保存到向量数据库
        self.save_to_vector_db(documents, embeddings)
        
        print(f"处理完成！文件已向量化并保存到: {self.vector_db_path}")
        return len(documents)
    
    def process_text(
        self,
        text: str,
        metadata: Optional[dict] = None
    ):
        """
        直接处理文本字符串
        
        Args:
            text: 要处理的文本
            metadata: 可选的元数据
        """
        print(f"开始处理文本，长度: {len(text)} 字符")
        
        # 分块
        print("正在分割文本...")
        documents = self.chunk_text(text, metadata)
        print(f"已分割为 {len(documents)} 个文本块")
        
        # 向量化
        print("正在生成向量...")
        embeddings = self.embed_documents(documents)
        print("向量化完成")
        
        # 保存到向量数据库
        self.save_to_vector_db(documents, embeddings)
        
        print("处理完成！文本已向量化并保存")
        return len(documents)
    
    def search_similar(
        self,
        query: str,
        top_k: int = 5
    ) -> List[dict]:
        """
        在向量数据库中搜索相似文档
        
        Args:
            query: 查询文本
            top_k: 返回最相似的前k个结果
        
        Returns:
            相似文档列表，每个包含文档内容、距离和元数据
        """
        # 将查询文本向量化
        query_embedding = self.embedding_model.encode(
            [query],
            show_progress_bar=False
        ).tolist()[0]
        
        # 在向量数据库中搜索
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        # 格式化结果
        similar_docs = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                similar_docs.append({
                    "content": results['documents'][0][i],
                    "distance": results['distances'][0][i] if 'distances' in results else None,
                    "metadata": results['metadatas'][0][i] if 'metadatas' in results else {}
                })
        
        return similar_docs
    
    def get_collection_info(self) -> dict:
        """获取集合信息"""
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "vector_db_path": self.vector_db_path
        }


def main():
    """示例用法"""
    # 创建预处理器实例
    preprocessor = RAGPreprocessor(
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2",  # 支持中英文
        chunk_size=500,
        chunk_overlap=50,
        vector_db_path="./vector_db",
        collection_name="documents"
    )
    
    # 示例1: 处理文本文件
    # preprocessor.process_file("example.txt", metadata={"type": "example"})
    
    # 示例2: 直接处理文本
    # sample_text = "这是一段示例文本。RAG技术可以帮助我们进行文档检索和问答。"
    # preprocessor.process_text(sample_text, metadata={"source": "manual_input"})
    
    # 示例3: 搜索相似文档
    # results = preprocessor.search_similar("RAG技术", top_k=3)
    # for i, result in enumerate(results, 1):
    #     print(f"\n结果 {i}:")
    #     print(f"内容: {result['content']}")
    #     print(f"距离: {result['distance']}")
    #     print(f"元数据: {result['metadata']}")
    
    # 获取集合信息
    info = preprocessor.get_collection_info()
    print(f"\n向量数据库信息: {info}")


if __name__ == "__main__":
    main()
