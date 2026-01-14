import os
import sys
import shutil

# =========================================================
# 🛠️ 外部引擎与环境预设 (必须放在最前面)
# =========================================================

# 1. 设置 Poppler 路径 (你解压的绿色版路径)
poppler_bin = r"C:\study\UCD\informatics\project\Transformer\poppler-25.12.0\Library\bin"

# 2. 设置 Tesseract 路径 (你安装在 Program Files 的路径)
tesseract_root = r"C:\Program Files\Tesseract-OCR"

# 统一更新系统环境变量 PATH
if os.path.exists(poppler_bin) and os.path.exists(tesseract_root):
    # 将这两个路径置于 PATH 的最前面
    os.environ["PATH"] = poppler_bin + os.pathsep + tesseract_root + os.pathsep + os.environ["PATH"]
    
    # 特别告知 Tesseract 数据包的位置 (防止某些版本找不到语言包)
    os.environ["TESSDATA_PREFIX"] = os.path.join(tesseract_root, "tessdata")
    
    # 显式指定 pytesseract 的执行路径 (双保险)
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = os.path.join(tesseract_root, "tesseract.exe")
    
    print(f"✅ 视觉引擎关联成功: \n   - Poppler: {poppler_bin}\n   - Tesseract: {tesseract_root}")
else:
    print("❌ 警告：Poppler 或 Tesseract 路径配置有误，hi_res 模式将报错。")

# 3. 设置 HuggingFace 令牌
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# =========================================================
# 🚀 核心配置区
# =========================================================
from langchain_huggingface import HuggingFaceEndpoint, HuggingFaceEmbeddings, ChatHuggingFace
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct" 
PDF_NAME = "finance_report.pdf" 
PERSIST_DIR = "./dataset/tesla_db_hi_res" 
PARAMS_FILE = "./dataset/params_hi_res.txt"

# hi_res 模式参数调优
CHUNK_SIZE = 4000      # 进一步调大，确保复杂表格行不被打断
CHUNK_OVERLAP = 800    
TOP_K = 50            
USE_MULTI_QUERY = True      

# =========================================================
# 🔍 功能函数区
# =========================================================

def check_rebuild_needed():
    config_str = f"size:{CHUNK_SIZE}_overlap:{CHUNK_OVERLAP}_strategy:hi_res_v_final_test"
    if not os.path.exists(PERSIST_DIR): return True, config_str
    if os.path.exists(PARAMS_FILE):
        with open(PARAMS_FILE, "r") as f:
            if f.read().strip() == config_str: return False, config_str
    return True, config_str

def get_multi_query_results(query, llm, retriever):
    print(f"🔍 正在执行多角度语义检索...")
    mq_prompt = ChatPromptTemplate.from_template(
        "你是一个金融搜索专家。请将以下问题重写为 3 个不同的版本（侧重财务指标和报表细节），每行一个。\n问题: {question}"
    )
    mq_chain = mq_prompt | llm | StrOutputParser()
    
    try:
        mq_res = mq_chain.invoke({"question": query})
        new_queries = [q.strip() for q in mq_res.split("\n") if q.strip()][:3]
    except Exception as e:
        print(f"⚠️ Multi-Query 生成失败: {e}")
        new_queries = []
    
    new_queries.append(query) 
    all_docs = []
    seen_contents = set()
    
    for q in new_queries:
        try:
            search_results = retriever.invoke(q)
            for doc in search_results:
                if doc.page_content not in seen_contents:
                    all_docs.append(doc)
                    seen_contents.add(doc.page_content)
        except Exception:
            continue
    return all_docs

# =========================================================
# 🏗️ 系统核心区
# =========================================================

def setup_system():
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    needs_rebuild, current_config = check_rebuild_needed()
    
    if needs_rebuild:
        print(f"🔄 正在启动 Unstructured [HI_RES] 视觉布局解析...")
        print(f"🕒 提示：由于使用了 Tesseract 表格识别，解析时间较长（约 3-8 分钟），请稍后...")
        
        if os.path.exists(PERSIST_DIR): shutil.rmtree(PERSIST_DIR)
        
        # 加载器配置：开启表格结构化推理
        loader = UnstructuredPDFLoader(
            PDF_NAME, 
            mode="elements", 
            strategy="hi_res",
            pdf_infer_table_structure=True  # 启用 Tesseract 对表格结构的视觉推断
        )
        raw_docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, 
            chunk_overlap=CHUNK_OVERLAP
        )
        docs = text_splitter.split_documents(raw_docs)
        filtered_docs = filter_complex_metadata(docs)
        
        vectordb = Chroma.from_documents(
            documents=filtered_docs, 
            embedding=embeddings, 
            persist_directory=PERSIST_DIR
        )
        os.makedirs(os.path.dirname(PARAMS_FILE), exist_ok=True)
        with open(PARAMS_FILE, "w") as f: f.write(current_config)
    else:
        print("✅ 加载本地 [HI_RES] 高精度索引。")
        vectordb = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    llm_base = HuggingFaceEndpoint(repo_id=MODEL_ID, max_new_tokens=1024, temperature=0.1)
    llm = ChatHuggingFace(llm=llm_base)
    base_retriever = vectordb.as_retriever(search_kwargs={"k": TOP_K})

    system_prompt = (
        "你是一名资深的特斯拉首席分析师。请利用提供的 Context 进行分析。\n\n"
        "🚨 **重要要求**:\n"
        "1. 如果 Context 中包含表格或财务数据，请精准引用其中的数值，不要四舍五入。\n"
        "2. 必须在回答中注明信息来源的页码（如: [Page 12]）。\n"
        "3. 保持专业、客观，如果 Context 没提，请直说，不要编造数字。\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    final_qa_chain = prompt | llm | StrOutputParser()

    def custom_rag_logic(user_input):
        if USE_MULTI_QUERY:
            docs = get_multi_query_results(user_input, llm, base_retriever)
        else:
            docs = base_retriever.invoke(user_input)
        
        # --- 建议的 DEBUG 位置 ---
        retrieved_pages = [d.metadata.get('page_number') for d in docs]
        print(f"\n[DEBUG] 检索到的页码分布: {retrieved_pages}")
        # -----------------------

        formatted_context = ""
        for i, d in enumerate(docs):
            page = d.metadata.get('page_number') or "Unknown"
            formatted_context += f"\n--- [Source {i+1} | Page {page}] ---\n{d.page_content}\n"
        
        print(f"DEBUG: 检索到的页码列表: {[d.metadata.get('page_number') for d in docs]}")
        if not formatted_context:
            formatted_context = "No relevant context found."

        return final_qa_chain.invoke({
            "input": user_input, 
            "context": formatted_context
        })

    return custom_rag_logic

def run():
    try:
        analyze_func = setup_system()
        print("\n🌟 特斯拉财报分析系统 (视觉增强版) 已就绪！")
        
        while True:
            query = input("\n💡 提问 (Q/Exit 退出): ").strip()
            if query.lower() in ['q', 'exit']: break
            if not query: continue
            
            print(f"⏳ 正在深度检索与分析...")
            answer = analyze_func(query)
            print("\n" + "📜 分析报告 " + "═"*40)
            print(answer)
            print("═"*55)
                
    except Exception as e:
        print(f"❌ 系统发生错误: {e}")

if __name__ == "__main__":
    run()