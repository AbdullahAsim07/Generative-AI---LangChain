import streamlit as st  # Streamlit web app bananay ke liye import kar rahe hain
from RAG import process_urls, generate_answer  # Apni custom RAG module se functions import kar rahe hain


# Page config set kar rahe hain taki layout wide ho aur sidebar expanded ho
st.set_page_config(page_title="AI Real Estate Intelligence", layout="wide", initial_sidebar_state="expanded")


# Neeche custom CSS lagayi hai taki app ka look professional aur modern lage
st.markdown("""
    <style>
    .main-title { font-size:42px !important; font-weight: 800; color: #1E3A8A; margin-bottom: 5px; }
    .sub-title { font-size:18px !important; color: #4B5563; margin-bottom: 30px; }
    .metric-box { padding: 15px; background-color: #F3F4F6; border-radius: 10px; border-left: 5px solid #2563EB; margin-bottom: 15px; }
    .stButton>button { background-color: #2563EB !important; color: white !important; width: 100%; border-radius: 8px; font-weight: 600; }
    </style>
""", unsafe_allow_html=True)


# ─── SIDEBAR: URL INPUTS & CONTROLS ───
# Sidebar main user se property listing ki URLs le rahe hain
with st.sidebar:
    st.markdown("### 🌐 Data Sources Extraction")  # Heading
    st.caption("Enter the exact listing or search pages below:")  # Choti si guidance
    
    # Teen alag alag URLs lene ke liye text input fields
    url1 = st.text_input("Property Source URL 1", placeholder="https://www.zameen.com/...")
    url2 = st.text_input("Property Source URL 2", placeholder="https://lahorerealestate.com/...")
    url3 = st.text_input("Property Source URL 3", placeholder="https://pakistanproperty.com/...")
    
    # URLs ko list main daal rahe hain
    urls = [url1, url2, url3]
    
    st.markdown("---")  # Divider line
    process_btn = st.button("⚡ Deep Scrape & Index")  # Button jo scraping start karega

    # Jab button dabaya jaye to scraping aur indexing ka process start ho
    if process_btn:
        status_container = st.empty()  # Status show karne ke liye placeholder
        with st.spinner("Executing Deep Extraction Framework..."):
            # process_urls function har URL ko process karta hai aur status return karta hai
            for status in process_urls(urls):
                status_container.info(f"⚙️ {status}")  # Har step ka status show karo
        st.success("✅ Context Database Ready!")  # Jab ho jaye to success message


# ─── MAIN APP INTERFACE ───
# Main page ka title aur subtitle show kar rahe hain
st.markdown('<div class="main-title">🏢 Real Estate Deep Research Tool</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Advanced retrieval engine for pricing, trends, and market analysis.</div>', unsafe_allow_html=True)


# Question Input Section
# Yahan user apna sawal type karta hai jo real estate data pe analysis chahiye
query = st.text_input("🔍 Ask your research question (e.g., 'Compare 3-bedroom rents or show top areas')", placeholder="Type your market analysis query here...")

# Agar user ne koi query type ki hai to neeche wala block chalega
if query:
    with st.spinner("Analyzing vector embeddings and synthesizing data..."):
        try:
            # generate_answer function user ke sawal ka jawab deta hai
            answer = generate_answer(query)
            
            st.markdown("### 📊 Market Intelligence Synthesis")  # Result ka heading
            st.markdown(answer)  # Answer show karo
            
        except RuntimeError as e:
            # Agar context database ready nahi hai to error show karo
            st.error("⚠️ Data layer not active. Please paste URLs in the sidebar and click 'Deep Scrape & Index' first.")
