"""
RAG预处理器使用示例
"""
from rag_preprocessor import RAGPreprocessor


def example_process_file():
    """示例：处理文本文件"""
    # 创建预处理器
    preprocessor = RAGPreprocessor(
        embedding_model="paraphrase-multilingual-MiniLM-L12-v2",  # 支持中英文的模型
        chunk_size=500,      # 每个文本块500字符
        chunk_overlap=50,    # 块之间重叠50字符
        vector_db_path="./vector_db",
        collection_name="documents"
    )
    
    # 处理文件（假设有一个test.txt文件）
    try:
        num_chunks = preprocessor.process_file(
            file_path="test.txt",
            metadata={"type": "example", "category": "demo"},
            clear_existing=False  # 是否清空现有数据
        )
        print(f"成功处理文件，生成了 {num_chunks} 个文本块")
    except FileNotFoundError:
        print("文件不存在，请先创建test.txt文件")


def example_process_text():
    """示例：直接处理文本字符串"""
    preprocessor = RAGPreprocessor()
    
    sample_text = """
    RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的AI技术。
    它首先从知识库中检索相关信息，然后基于这些信息生成回答。
    这种方法可以提高AI回答的准确性和相关性。
    
    向量化是将文本转换为数值向量的过程，使得计算机可以理解和比较文本的语义。
    通过向量化，我们可以快速找到与查询最相关的文档片段。
    """
    
    num_chunks = preprocessor.process_text(
        text=sample_text,
        metadata={"source": "manual_input", "topic": "RAG技术"}
    )
    print(f"成功处理文本，生成了 {num_chunks} 个文本块")


def example_search():
    """示例：搜索相似文档"""
    preprocessor = RAGPreprocessor()
    
    # 搜索与"向量化"相关的文档
    results = preprocessor.search_similar("向量化", top_k=3)
    
    print(f"找到 {len(results)} 个相关文档：\n")
    for i, result in enumerate(results, 1):
        print(f"结果 {i}:")
        print(f"  内容: {result['content'][:100]}...")  # 只显示前100字符
        if result['distance'] is not None:
            print(f"  相似度距离: {result['distance']:.4f}")
        print(f"  元数据: {result['metadata']}")
        print()


def example_get_info():
    """示例：获取向量数据库信息"""
    preprocessor = RAGPreprocessor()
    info = preprocessor.get_collection_info()
    
    print("向量数据库信息:")
    for key, value in info.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    print("=" * 50)
    print("RAG预处理器使用示例")
    print("=" * 50)
    
    # 运行示例
    # example_process_file()
    # example_process_text()
    # example_search()
    example_get_info()
