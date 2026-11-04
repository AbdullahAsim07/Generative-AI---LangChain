import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

# RetrievalQA, text splitter aur FAISS mil kar RAG pipeline banate hain:
# pehle webpages se matn liya jata hai, phir relevant matn se jawab banta hai.
# Sahi chain imports
from langchain_classic.chains import RetrievalQA
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate

def load_dotenv():
    """Script ke folder wali .env file se KEY=VALUE settings load karta hai.

    Ye chhota, dependency-free loader hai: har valid line ko environment
    variable banata hai. ``setdefault`` ki wajah se pehle se set ki hui
    system/deployment value .env ki value se overwrite nahi hoti.
    """
    # API key ko code mein likhne ke bajaye .env file se parhna zyada mehfooz hai.
    env_path = Path(__file__).parent / ".env"
    if not env_path.is_file():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)

load_dotenv()

# Chunk ka size: text ko chhote hisson mein baantne ke liye.
CHUNK_SIZE = 1200  # Deep research ke liye chunk size barha diya taake context miss na ho
# Text ko numbers mein badalne wala embedding model.
Embeddings_Model_Name = "all-MiniLM-L6-v2"
# Ye variables baad mein AI model, search index aur embedding model rakhte hain.
llm = None
vector_store = None
ef = None

def initialize_components():
    """LLM aur embeddings ko zaroorat par sirf aik martaba tayyar karta hai.

    LLM jawab likhta hai; embedding model text aur query ko vectors mein
    badalta hai, taa-ke unki semantic similarity compare ki ja sake. Globals
    ko cache karne se har nayi query par models dobara load nahi hote.
    """
    global llm, ef
    
    # 🛠️ FIX 1: Stable deployment configuration framework standard mapping
    if llm is None:
        llm = ChatGroq(
            model="llama-3.1-70b-versatile",  # Complex structure processing ke liye behtar model
            temperature=0.1,  # Facts extraction ke liye temperature kam rakha
            groq_api_key=os.getenv("GROQ_API_KEY")
        )
        
    if ef is None:
        ef = HuggingFaceEmbeddings(
            model_name=Embeddings_Model_Name,
            model_kwargs={"trust_remote_code": True},
        )

def process_urls(urls):
    """
    Diye gaye URLs ka text hasil karke FAISS search index banata hai.

    RAG ke ingestion hissa mein yeh function:
    1. Har page fetch aur HTML se aam taur par ghair-matni elements remove karta hai.
    2. Saaf text ko ``Document`` objects mein rakhta hai, source URL metadata ke saath.
    3. Text ko overlapping chunks mein baantta hai, kyunki poora page aik saath
       retrieve karna mushkil aur context window ke liye bohat bara ho sakta hai.
    4. Har chunk ka embedding bana kar FAISS mein searchable vector index banata hai.

    ``yield`` progress messages deta hai; is liye caller is generator ko consume
    karke UI mein status dikha sakta hai. Index is module ke global
    ``vector_store`` mein rakha jata hai aur baad mein ``generate_answer`` use karta hai.

    :param urls: Streamlit se milne wale URLs ki list
    """
    global vector_store, ef
    yield "Initializing Deep Components..."
    initialize_components()
    
    yield "Analyzing Web Resource Allocations..."
    all_docs = []
    
    # Website ko browser jaisi request bhejne ke liye headers.
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    
    # Har URL se safha download karke scripts aur ghair-zaroori hisson ko hatao.
    # Sirf status 200 par body parse hoti hai; request/parsing ki nakaami per-URL
    # warning banati hai taa-ke baqi URLs ka kaam phir bhi jari reh sake.
    # Is function ke yield messages UI ko processing progress dikhane dete hain.
    for url in urls:
        if url.strip():
            try:
                response = requests.get(url.strip(), headers=headers, timeout=15)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, "html.parser")
                    for script in soup(["script", "style", "nav", "footer", "header"]):
                        script.decompose()
                        
                    text_content = soup.get_text(separator="\n")
                    clean_text = "\n".join([line.strip() for line in text_content.splitlines() if line.strip()])
                    
                    if len(clean_text) > 100:
                        all_docs.append(Document(page_content=clean_text, metadata={"source": url}))
            except Exception as e:
                yield f"Warning: Failed to parse {url}: {str(e)}"

    if not all_docs:
        yield "Error: Could not retrieve any valid textual profiles."
        return

    yield "Executing Text Fragmentation (Chunking)..."
    # Lamba matn overlap ke sath chunks mein taqseem hota hai, taa-ke context na tootay.
    # ``chunk_overlap`` paas paas ke chunks mein kuch matn dohrata hai; is se
    # chunk boundary par tootne wali baat retrieve hone ka imkaan barhta hai.
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=200
    )
    docs = text_splitter.split_documents(all_docs)

    yield "Compiling Vector Matrix Analytics..."
    # Chunks ko embeddings (matni numbers) mein badal kar FAISS mein save karo.
    # Baad mein query ke qareeb-tareen chunks isi index se dhoonde jayenge.
    vector_store = FAISS.from_documents(documents=docs, embedding=ef)
    yield "Vector Database Indexing Completed!"

def generate_answer(query):
    """Saw al se mutaliq chunks dhoondh kar LLM se jawab banwata hai.

    Yeh RAG ka retrieval aur generation hissa hai: pehle FAISS query se milte
    julte ``k`` chunks dhoondhta hai, phir ``stuff`` chain un sab ko prompt ke
    ``{context}`` mein jor kar LLM ko bhejti hai. ``{query}`` user ka sawal hai.
    Is tarah model ko jawab ke liye indexed webpages ka context milta hai.
    """
    global llm, vector_store
    if vector_store is None:
        raise RuntimeError("Vector database is not initialized")

    if llm is None:
        initialize_components()

    # 🛠️ DEEP RESEARCH STRUCTURED PROMPT TEMPLATE
    # Prompt model ko jawab ki tartib aur facts na gharnay ki hidayat deta hai.
    # Missing information batane ki hidayat hallucination ka risk kam karti hai,
    # lekin output ki durusti phir bhi source text aur model par munhasir hai.
    custom_prompt_template = """You are an expert Senior Real Estate Analyst. 
Analyze the provided web-scraped context data thoroughly and answer the user query in a strict executive structured manner.

Follow this presentation schema precisely:
1. 📊 **EXECUTIVE SUMMARY**: A short high-level overview of what the data shows.
2. 🗂️ **KEY METRICS / MARKET FINDINGS**: Use Markdown Tables or Bullet Points to display data (e.g., Location, Price Trends, Available Units, Specifications).
3. 💡 **ANALYST RECOMMENDATION**: Provide actionable insights based strictly on the context.

If the information is not directly available, state clearly what data fields are missing. Do not make up facts.

Context Dataset:
{context}

Question: {query}
Structured Report:"""

    PROMPT = PromptTemplate(
        template=custom_prompt_template, input_variables=["context", "query"]
    )
     
    # 🛠️ FIX 3: Custom map instructions standard parsing bypass config
    # Query se milte-julte 5 chunks retrieve hote hain; chain unhein prompt ke
    # context mein jor kar LLM ko bhejti hai. ``input_key`` batata hai ke invoke
    # dictionary mein user query ``query`` key ke neeche milegi. ``stuff`` ka
    # matlab retrieved chunks ko aik hi prompt mein jama karna hai.
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 5}), # zyada chunks bhejega deep analysis k liye
        input_key="query",
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    result = chain.invoke({"query": query})
    return result.get("result", "No answer generated.")

                       