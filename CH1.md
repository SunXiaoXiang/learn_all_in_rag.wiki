# 1. RAG简介
## 1.1 什么是RAG
### 1.1.1 核心定义

RAG（Retrieval-Augmented Generation）是一种融合信息检索与文本生成的技术范式。其核心逻辑是：在大型语言模型（LLM）生成文本前，先通过检索机制从外部知识库中动态获取相关信息，并将检索结果融入生成过程，从而提升输出的准确性和时效性。

RAG本质：在LLM生成文本之前，先从外部知识库中检索相关信息，作为上下文辅助生成更准确的回答。

### 1.1.2 技术原理

双阶段架构（检索阶段、生成阶段）

![[Pasted image 20251109093230.png]]

关键组件：
1. 索引（Indexing） 📑：将非结构化文档（PDF/Word等）分割为片段，通过嵌入模型转换为向量数据。
2. 检索（Retrieval） 🔍️：基于查询语义，从向量数据库召回最相关的文档片段（Context）。
3. 生成（Generation） ✨：将检索结果作为上下文输入LLM，生成自然语言响应。

### 1.1.3 技术演进分类

按照复杂度可划分为4：


| **初级RAG** | **高级RAG** | **模块化RAG** |
|:---:|:---:|:---:|
| 基础"索引-检索-生成"流程 | 增加数据清洗流程 | 灵活集成搜索引擎 |
| 简单文档分块 | 元数据优化 | 强化学习优化 |
| 基本向量检索机制 | 多轮检索策略 | 知识图谱增强 |
| - | 提升准确性和效率 | 支持复杂业务场景 |

![[Pasted image 20251109135853.png]]

## 1.2 为什么要使用RAG

### 1.2.1 解决LLM的核心局限


| **问题** | **RAG的解决方案** |
|---------------------|----------------------------------|
| **静态知识局限** | 实时检索外部知识库，支持动态更新 |
| **幻觉（Hallucination）** | 基于检索内容生成，错误率降低 |
| **领域专业性不足** | 引入领域特定知识库（如医疗/法律） |
| **数据隐私风险** | 本地化部署知识库，避免敏感数据泄露 |

### 1.2.2 关键优势

1. **准确性提升**
- 知识基础扩展：补充LLM预训练知识的不足，增强对专业领域的理解
- 降低幻觉现象：通过提供具体参考材料，减少无中生有的情况
- 可溯源引用：支持引用原始文档，提高输出内容的可信度和说服力

2. **实时性保障**
- 动态知识更新：知识库内容可以独立于模型进行实时更新和维护
- 减少时滞性：规避LLM预训练数据截止日期带来的知识时效性问题

3. **成本效益**
- 避免频繁微调：相比反复微调LLM，维护知识库成本更低
- 降低推理成本：针对特定领域问题，可使用更小的基础模型配合知识库
- 资源消耗优化：减少存储完整知识在模型权重中的计算资源需求
- 快速适应变化：新信息或政策更新只需更新知识库，无需重训练模型

4. **可扩展性**
- 多源集成：支持从不同来源和格式的数据中构建统一知识库
- 模块化设计：检索组件可独立优化，不影响生成组件

### 1.2.3 适用场景风险风级

| **风险等级** | **案例** | **RAG适用性** |
|:--------:|:------------------------------|:--------------------------:|
| **低风险** | 翻译/语法检查 | 高可靠性 |
| **中风险** | 合同起草/法律咨询 | 需结合人工审核 |
| **高风险** | 证据分析/签证决策 | 需严格质量控制机制 |

## 1.3 如何上手RAG

### 1.3.1 基础工具链选择

**开发框架**
- **LangChain**：提供预置RAG链（如rag_chain），支持快速集成LLM与向量库
- **LlamaIndex**：专为知识库索引优化，简化文档分块与嵌入流程

**向量数据库**
- **Milvus**：开源高性能向量数据库
- **FAISS**：轻量级向量搜索库
- **Pinecone**：云服务向量数据库

### 1.3.2 四步构建最小可行系统（MVP）

1. **数据准备**
   - 格式支持：PDF、Word、网页文本等
   - 分块策略：按语义（如段落）或固定长度切分，避免信息碎片化

2. **索引构建**
   - 嵌入模型：选取开源模型（如text-embedding-ada-002）或微调领域专用模型
   - 向量化：将文本分块转换为向量存入数据库

3. **检索优化**
   - 混合检索：结合关键词（BM25）与语义搜索（向量相似度）提升召回率
   - 重排序（Rerank）：用小模型筛选Top-K相关片段（如Cohere Reranker）

4. **生成集成**
   - 提示工程：设计模板引导LLM融合检索内容
   - LLM选型：GPT、Claude、Ollama等（按成本/性能权衡）

### 1.3.3 新手友好方案

- **LangChain4j Easy RAG**：仅需上传文档，自动处理索引与检索
- **FastGPT**：开源知识库平台，可视化配置RAG流程
- **GitHub模板**：如"TinyRAG"项目[^6]，提供完整代码

### 1.3.4 进阶调优方向

**评估指标**
```
检索质量：上下文相关性（Context Relevance）
生成质量：答案忠实度（Faithfulness）、事实准确性
```

**性能优化**
```
索引分层：对高频数据启用缓存机制
多模态扩展：支持图像/表格检索
```

# 2. 准备工作

## 2.1 Deepseek API配置

打开浏览器，访问 [Deepseek 开放平台](https://platform.deepseek.com/)。创建一个API Key 并保存使用。

## 2.2 GitHub Codespaces 环境配置（推荐）

GitHub Codespaces 是 GitHub 提供的一项服务，允许开发者在云端创建、编辑和运行代码。它提供了一个预配置的开发环境，包括代码编辑器、终端、调试工具等，可以直接在浏览器中使用。

1. 浏览器中访问 [all-in-rag](https://github.com/datawhalechina/all-in-rag)
2. 在项目页面的右上角，点击 `Fork` 按钮，创建一个新的分支。
3. 在项目页面的右上角，点击 `Code` 按钮，然后选择 `Codespaces` 选项卡。点击 `New codespace` 按钮，等待新的 Codespaces 环境创建成功。
4. 再次进入Codespaces 网页关闭后，找到刚才新建的存储库，重新进入 codespace 环境。
5. 找到 GitHub 的账户设置中的 codespace 设置，挂起时间建议根据自己情况调整（时间过长会浪费额度，免费账号提供了单核120小时的额度）

## 2.3 Cloud Studio 环境配置（国内环境推荐）

Cloud Studio 是腾讯云推出的一款基于浏览器的集成开发环境（IDE）。支持CPU与GPU的访问。

1. 打开浏览器，访问 [Cloud Studio](https://cloudstudio.net/)。
2. 点击页面右上角的 `注册登录` 按钮，使用微信等方式完成登录。
3.  在页面上方的导航栏中找到并点击 `创建应用`。选择 `从 Git 仓库导入` ，在项目地址栏输入 `https://github.com/datawhalechina/all-in-rag.git` 后回车，将会自动为你创建标题和描述。
4. 后续在[应用管理页面](https://cloudstudio.net/my-app)找到之前创建的应用，点击后选择右上角编写代码即可再次进入。

## 2.4 本地环境配置（ mac 和 ubuntu ）


### 2.4.1 安装

#### 2.4.1.1 mac 平台

**安装 Conda:**
```bash
# 安装 Miniconda
curl -O https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.sh
bash Miniconda3-latest-MacOSX-x86_64.sh

# 或通过 Homebrew 安装
brew install miniconda
```

**安装 uv:**
```bash
# 通过 curl 安装
curl -LsSf https://astral.sh/uv/install.sh | sh

# 或通过 Homebrew 安装
brew install uv
```

#### 2.4.1.1 ubuntu 平台

**安装 Conda:**
```bash
# 安装 Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 初始化 conda
eval "$(conda shell.bash hook)"
conda init
```

**安装 uv:**
```bash
# 通过 curl 安装
curl -LsSf https://astral.sh/uv/install.sh | sh

# 或通过 pipx 安装
pipx install uv

# 确保 uv 在 PATH 中
export PATH="$HOME/.local/bin:$PATH"
```

### 2.4.1 开发工作流

#### Conda 日常开发工作流

```bash
# 创建新项目环境
conda create -n myproject python=3.12.7 -y
conda activate myproject

# 安装常用开发工具
conda install numpy pandas matplotlib jupyter -c conda-forge -y
conda install -c conda-forge black flake8 pytest -y

# 导出环境配置
conda env export > environment.yml

# 与git配合使用
git add environment.yml
git commit -m "Add conda environment configuration"
```

#### uv 日常开发工作流

```bash
# 创建新项目
mkdir myproject && cd myproject
uv venv --python 3.12.7
source .venv/bin/activate

# 添加项目依赖
uv add numpy pandas matplotlib
uv add --dev jupyter black ruff pytest

# 初始化git
git init
echo ".venv/" >> .gitignore

# 使用uv run运行命令（无需手动激活环境）
uv run python -c "import numpy; print(numpy.__version__)"
uv run pytest

# 提交配置
git add pyproject.toml uv.lock .gitignore
git commit -m "Initial project setup with uv"
```


### 2.4.2 配置 （conda vs uv）
#### 环境配置
| 功能 | Conda 命令 | uv 命令 |
|------|------------|---------|
| 创建环境 | `conda create -n myenv python=3.12.7 -y` | `uv venv --python 3.12.7` |
| 激活环境 | `conda activate myenv` | `source .venv/bin/activate` |
| 停用环境 | `conda deactivate` | `deactivate` |
| 删除环境 | `conda remove -n myenv --all` | `rm -rf .venv` |
| 列出所有环境 | `conda env list` | `ls ~/.local/share/uv/venvs/` |

#### 包管理

| 功能 | Conda 命令 | uv 命令 |
|------|------------|---------|
| 安装包 | `conda install numpy` 或 `pip install numpy` | `uv add numpy` |
| 安装开发依赖 | `conda install pytest -c conda-forge` | `uv add --dev pytest` |
| 卸载包 | `conda uninstall numpy` 或 `pip uninstall numpy` | `uv remove numpy` |
| 更新包 | `conda update numpy` 或 `pip install --upgrade numpy` | `uv update numpy` |
| 列出已安装包 | `conda list` 或 `pip list` | `uv pip list` |
| 搜索包 | `conda search numpy` | `uv tool search numpy` |

#### 依赖管理

| 功能 | Conda 命令 | uv 命令 |
|------|------------|---------|
| 导出环境依赖 | `conda env export > environment.yml` | `uv pip freeze > requirements.txt` |
| 从文件安装依赖 | `conda env create -f environment.yml` | `uv pip install -r requirements.txt` |
| 同步项目依赖 | `conda env update -f environment.yml` | `uv sync` |
| 生成锁文件 | 自动生成 | `uv lock` |

#### 项目工作流

| 功能 | Conda 命令 | uv 命令 |
|------|------------|---------|
| 初始化项目 | 手动创建 environment.yml | `uv init` |
| 运行Python脚本 | `python script.py` | `uv run python script.py` |
| 运行测试 | `pytest` | `uv run pytest` |
| 安装当前项目 | `pip install -e .` | `uv add -e .` |

## 系统管理

| 功能 | Conda 命令 | uv 命令 |
|------|------------|---------|
| 查看版本 | `conda --version` | `uv --version` |
| 更新工具 | `conda update conda` | `uv self update` |
| 清理缓存 | `conda clean --all` | `uv cache prune` |
| Python版本管理 | `conda install python=3.12.7` | `uv python install 3.12.7` |


### 2.4.4 常用配置命令

#### Conda 配置
```bash
# 添加 conda-forge 频道
conda config --add channels conda-forge
conda config --set channel_priority strict

# 设置清华镜像（国内用户）
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/free/
conda config --set show_channel_urls yes
```

#### uv 配置
```bash
# 设置镜像源（国内用户）
uv config set index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 查看配置
uv config list

# 设置默认 Python 版本
uv python pin 3.12.7
```


# 3. 四步构建RAG

## 3.1.1 启动虚拟环境

```bash
conda create -n all-in-rag python=3.12.7 -y
conda activate all-in-rag
cd code/C1

```

## 3.1.2 运行RAG示例代码

```bash
python 01_langchain_example.py
python 02_llamaIndex_example.py
```

## 3.1.3 基于LangChain框架的RAG实现

```python 
import os
# hugging face镜像设置，如果国内环境无法使用启用该设置
# os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek

load_dotenv()

markdown_path = "../../data/C1/markdown/easy-rl-chapter1.md"

# 加载本地markdown文件
loader = UnstructuredMarkdownLoader(markdown_path)
docs = loader.load()

# 文本分块
text_splitter = RecursiveCharacterTextSplitter()
chunks = text_splitter.split_documents(docs)

# 中文嵌入模型
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
  
# 构建向量存储
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(chunks)

# 提示词模板
prompt = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知：“抱歉，我无法根据提供的上下文找到相关信息来回答此问题。”

上下文:
{context}

问题: {question}

回答:"""
                                          )

# 配置大语言模型
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.7,
    max_tokens=2048,
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

# 用户查询
question = "文中举了哪些例子？"

# 在向量存储中查询相关文档
retrieved_docs = vectorstore.similarity_search(question, k=3)
docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

answer = llm.invoke(prompt.format(question=question, context=docs_content))
print(answer)
```

### 3.1.3.1 初始化设置
基础配置，包括导入必要的库、加载环境变量以及下载嵌入模型。
### 3.1.3.2 数据准备 (Data Preparation)
1. 加载原始文档: 先定义Markdown文件的路径，然后使用TextLoader加载该文件作为知识源。
2. 文本分块 (Chunking): 为了便于后续的嵌入和检索，长文档被分割成较小的、可管理的文本块（chunks）。这里采用了递归字符分割策略，使用其默认参数进行分块。当不指定参数初始化 RecursiveCharacterTextSplitter() 时，其默认行为旨在最大程度保留文本的语义结构：
默认分隔符与语义保留: 按顺序尝试使用一系列预设的分隔符 ["\n\n" (段落), "\n" (行), " " (空格), "" (字符)] 来递归分割文本。这种策略的目的是尽可能保持段落、句子和单词的完整性，因为它们通常是语义上最相关的文本单元，直到文本块达到目标大小。
保留分隔符: 默认情况下 (keep_separator=True)，分隔符本身会被保留在分割后的文本块中。
默认块大小与重叠: 使用其基类 TextSplitter 中定义的默认参数 chunk_size=4000（块大小）和 chunk_overlap=200（块重叠）。这些参数确保文本块符合预定的大小限制，并通过重叠来减少上下文信息的丢失。

根据课后练习，可以手动调整size 和 overlap，调整块的大小和块的重叠部分，保证不会太大或太碎，也不会完全没联系或其他。

### 3.1.3.3  索引构建 (Index Construction)

数据准备完成后，接下来构建向量索引：

- **初始化中文嵌入模型**: 使用`HuggingFaceEmbeddings`加载之前在初始化设置中下载的中文嵌入模型。配置模型在CPU上运行，并启用嵌入归一化 (`normalize_embeddings: True`)。
    ```python
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    ```
- **构建向量存储**: 将分割后的文本块 (`texts`) 通过初始化好的嵌入模型转换为向量表示，然后使用`InMemoryVectorStore`将这些向量及其对应的原始文本内容添加进去，从而在内存中构建出一个向量索引。
    ```python
    vectorstore = InMemoryVectorStore(embeddings)
    vectorstore.add_documents(texts)
    ```
    这个过程完成后，便构建了一个可供查询的知识索引。

### 3.1.3.4 查询与检索 (Query and Retrieval)

索引构建完毕后，便可以针对用户问题进行查询与检索：

- **定义用户查询**: 设置一个具体的用户问题字符串。
    ```python
    question = "文中举了哪些例子？"
    ```
- **在向量存储中查询相关文档**: 使用向量存储的`similarity_search`方法，根据用户问题在索引中查找最相关的 `k` (此处示例中 `k=3`) 个文本块。
    ```python
    retrieved_docs = vectorstore.similarity_search(question, k=3)
    ```
- **准备上下文**: 将检索到的多个文本块的页面内容 (`doc.page_content`) 合并成一个单一的字符串，并使用双换行符 (`"\n\n"`) 分隔各个块，形成最终的上下文信息 (`docs_content`) 供大语言模型参考。
    ```python
    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)
    ```
    > 使用 `"\n\n"` (双换行符) 而不是 `"\n"` (单换行符) 来连接不同的检索文档块，主要是为了在传递给大型语言模型（LLM）时，能够更清晰地在语义上区分这些独立的文本片段。双换行符通常代表段落的结束和新段落的开始，这种格式有助于LLM将每个块视为一个独立的上下文来源，从而更好地理解和利用这些信息来生成回答。
### 3.1.3.5 3.5 生成集成 (Generation Integration)

最后一步是将检索到的上下文与用户问题结合，利用大语言模型（LLM）生成答案：

- **构建提示词模板**: 使用`ChatPromptTemplate.from_template`创建一个结构化的提示模板。此模板指导LLM根据提供的上下文 (`context`) 回答用户的问题 (`question`)，并明确指出在信息不足时应如何回应。
    ```python
    prompt = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
    请确保你的回答完全基于这些上下文。
    如果上下文中没有足够的信息来回答问题，请直接告知：“抱歉，我无法根据提供的上下文找到相关信息来回答此问题。”
    
    上下文:
    {context}
    
    问题: {question}
    
    回答:"""
                                              )
    ```
- **配置大语言模型**: 初始化`ChatDeepSeek`客户端，配置所用模型 (`deepseek-chat`)、生成答案的温度参数 (`temperature=0.7`)、最大Token数 (`max_tokens=2048`) 以及API密钥 (从环境变量加载)。
    ```python
    llm = ChatDeepSeek(
        model="deepseek-chat",
        temperature=0.7,
        max_tokens=2048,
        api_key=os.getenv("DEEPSEEK_API_KEY")
    )
    ```
- **调用LLM生成答案并输出**: 将用户问题 (`question`) 和先前准备好的上下文 (`docs_content`) 格式化到提示模板中，然后调用ChatDeepSeek的`invoke`方法获取生成的答案。
    ```python
    answer = llm.invoke(prompt.format(question=question, context=docs_content))
    print(answer)
    ```


## 3.1.4 基于LlmamaIndex框架的RAG实现

```python 
import os
# 设置HuggingFace镜像端点（国内访问加速）
# os.environ['HF_ENDPOINT']='https://hf-mirror.com'

# 加载环境变量（从.env文件读取API密钥等配置）
from dotenv import load_dotenv
# 导入LlamaIndex核心组件
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings 
# 导入DeepSeek LLM和HuggingFace嵌入模型
from llama_index.llms.deepseek import DeepSeek
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 加载环境变量
load_dotenv()

# 配置全局设置
# 设置LLM为DeepSeek聊天模型，使用环境变量中的API密钥
Settings.llm = DeepSeek(model="deepseek-chat", api_key=os.getenv("DEEPSEEK_API_KEY"))
# 设置嵌入模型为中文优化的BAAI小型模型
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 加载文档数据
# 从指定Markdown文件读取文档内容
docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()

# 创建向量索引
# 基于文档内容构建向量存储索引，用于后续的语义搜索
index = VectorStoreIndex.from_documents(docs)

# 创建查询引擎
# 将索引转换为可查询的引擎，支持自然语言问答
query_engine = index.as_query_engine()

# 调试信息：打印使用的提示模板
print(query_engine.get_prompts())

# 执行查询
# 向查询引擎提问并打印结果
print(query_engine.query("文中举了哪些例子?"))
```

### 3.1.4.1 初始化设置
基础配置，包括导入必要的库、加载环境变量以及下载嵌入模型。比 langchain 要简短很多。
### 3.1.4.2 数据准备 (Data Preparation)
```python
# 加载文档数据
# 从指定Markdown文件读取文档内容
docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()
```
### 3.1.4.3 索引构建 (Index Construction)

```python
# 创建向量索引
# 基于文档内容构建向量存储索引，用于后续的语义搜索
index = VectorStoreIndex.from_documents(docs)
```

### 3.1.4.4 查询与检索 (Query and Retrieval)

```python
# 创建查询引擎
# 将索引转换为可查询的引擎，支持自然语言问答
query_engine = index.as_query_engine()

# 调试信息：打印使用的提示模板
print(query_engine.get_prompts())

# 执行查询
# 向查询引擎提问并打印结果
print(query_engine.query("文中举了哪些例子?"))
```

# 4 练习

## LangChain代码最终得到的输出携带了各种参数，查询相关资料尝试把这些参数过滤掉得到content里的具体回答。
```python
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_deepseek import ChatDeepSeek
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

markdown_path = "../../data/C1/markdown/easy-rl-chapter1.md"

# 加载本地markdown文件
loader = UnstructuredMarkdownLoader(markdown_path)
docs = loader.load()

print(f"加载了 {len(docs)} 个文档")
print(f"第一个文档内容长度: {len(docs[0].page_content)} 字符")

# 优化文本分块参数
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # 增加块大小以包含更多上下文
    chunk_overlap=150,  # 增加重叠区域
    separators=["\n\n", "\n", "。", "！", "？", "；", "，"]  # 中文分隔符
)
chunks = text_splitter.split_documents(docs)

print(f"分割成 {len(chunks)} 个文本块")

# 中文嵌入模型
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)
  
# 构建向量存储
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(chunks)

print("向量存储构建完成")

# 提示词模板
prompt = ChatPromptTemplate.from_template("""请根据下面提供的上下文信息来回答问题。
请确保你的回答完全基于这些上下文。
如果上下文中没有足够的信息来回答问题，请直接告知："抱歉，我无法根据提供的上下文找到相关信息来回答此问题。"

上下文:
{context}

问题: {question}

回答:"""
                                          )

# 配置大语言模型
llm = ChatDeepSeek(
    model="deepseek-chat",
    temperature=0.7,
    max_tokens=2048,
    api_key=os.getenv("DEEPSEEK_API_KEY")
)

# 优化的上下文检索函数
def get_context(question):
    print(f"正在检索问题: {question}")
    
    # 使用多种检索策略
    # 1. 直接相似度搜索
    retrieved_docs1 = vectorstore.similarity_search(question, k=5)
    
    # 2. 使用MMR（最大边际相关性）来增加多样性
    retrieved_docs2 = vectorstore.max_marginal_relevance_search(question, k=3)
    
    # 3. 组合结果，去重
    all_docs = retrieved_docs1 + retrieved_docs2
    unique_docs = []
    seen_contents = set()
    
    for doc in all_docs:
        # 简单去重：基于前100个字符
        content_start = doc.page_content[:100]
        if content_start not in seen_contents:
            seen_contents.add(content_start)
            unique_docs.append(doc)
    
    # 按相关性排序（保持similarity_search的结果在前面）
    final_docs = []
    for doc in retrieved_docs1:
        if doc in unique_docs:
            final_docs.append(doc)
    
    # 添加MMR结果中不重复的文档
    for doc in retrieved_docs2:
        if doc in unique_docs and doc not in final_docs:
            final_docs.append(doc)
    
    print(f"最终选择 {len(final_docs)} 个相关文档块")
    
    for i, doc in enumerate(final_docs):
        preview = doc.page_content.replace('\n', ' ')[:80]
        print(f"文档块 {i+1}: {preview}...")
    
    context = "\n\n".join(doc.page_content for doc in final_docs)
    print(f"上下文总长度: {len(context)} 字符")
    return context

# 方法4：创建RAG链
rag_chain = (
    {
        "context": lambda x: get_context(x["question"]), 
        "question": lambda x: x["question"]
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 用户查询
question = "文中举了哪些例子？"

print("=" * 50)
print("开始RAG查询...")

# 使用链
result = rag_chain.invoke({"question": question})

print("=" * 50)
print("问题:", question)
print("=" * 50)
print("回答:")
print(result)
print("=" * 50)
```






## 修改Langchain代码中RecursiveCharacterTextSplitter()的参数chunk_size和chunk_overlap，观察输出结果有什么变化。

chunk_size的作用：
- 控制信息粒度
- 影响检索精度和上下文完整性
- 决定计算和存储成本

chunk_overlap的作用：
- 防止信息在分块边界丢失
- 保持语义连贯性
- 提高上下文质量

黄金法则：
- 根据你的具体需求调整参数
- 在信息完整性和检索精度之间找到平衡
- 通过实验找到最适合你数据的最佳参数

## 给LlamaIndex代码添加代码注释。

```python 
import os
# 设置HuggingFace镜像端点（国内访问加速）
# os.environ['HF_ENDPOINT']='https://hf-mirror.com'

# 加载环境变量（从.env文件读取API密钥等配置）
from dotenv import load_dotenv
# 导入LlamaIndex核心组件
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings 
# 导入DeepSeek LLM和HuggingFace嵌入模型
from llama_index.llms.deepseek import DeepSeek
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 加载环境变量
load_dotenv()

# 配置全局设置
# 设置LLM为DeepSeek聊天模型，使用环境变量中的API密钥
Settings.llm = DeepSeek(model="deepseek-chat", api_key=os.getenv("DEEPSEEK_API_KEY"))
# 设置嵌入模型为中文优化的BAAI小型模型
Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 加载文档数据
# 从指定Markdown文件读取文档内容
docs = SimpleDirectoryReader(input_files=["../../data/C1/markdown/easy-rl-chapter1.md"]).load_data()

# 创建向量索引
# 基于文档内容构建向量存储索引，用于后续的语义搜索
index = VectorStoreIndex.from_documents(docs)

# 创建查询引擎
# 将索引转换为可查询的引擎，支持自然语言问答
query_engine = index.as_query_engine()

# 调试信息：打印使用的提示模板
print(query_engine.get_prompts())

# 执行查询
# 向查询引擎提问并打印结果
print(query_engine.query("文中举了哪些例子?"))
```



