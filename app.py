import streamlit as st
import os
import json
import base64
from datetime import datetime
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import PyPDF2 

# 1. 載入環境變數與初始化模型
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

llm = get_llm()

# 2. 初始化 Session State (狀態管理)
if "messages" not in st.session_state:
    st.session_state.messages = [] # 用於 UI 顯示
if "json_history" not in st.session_state:
    st.session_state.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.session_state.json_history = [] # 用於 JSON 持久化

def save_json_history():
    """將對話自動寫入 JSON 檔案"""
    filename = f"chat_{st.session_state.session_id}.json"
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(st.session_state.json_history, f, ensure_ascii=False, indent=4)

# 3. 建立側邊欄：System Prompt 與 檔案上傳區塊 (作業要求)
with st.sidebar:
    st.header("⚙️ Agent 核心設定")
    
    # System Prompt 切換選單
    prompt_options = {
        "預設助理": "你是一位專業、簡潔且樂於助人的 AI 助理。",
        "繁中翻譯官": "你是一位精通多國語言的翻譯專家。請將使用者的輸入翻譯成流暢、自然的台灣繁體中文。",
        "代碼審查員": "你是一位嚴格的資深軟體工程師。請檢查使用者提供的程式碼，指出潛在的 bug、效能問題，並提供優化建議。"
    }
    selected_prompt_name = st.selectbox("切換 System Prompt", list(prompt_options.keys()))
    system_prompt = prompt_options[selected_prompt_name]
    
    st.divider()
    
    # 上傳檔案區塊
    st.subheader("📎 多模態檔案輸入")
    uploaded_file = st.file_uploader("支援上傳圖片 (JPG/PNG), PDF, TXT", type=["png", "jpg", "jpeg", "pdf", "txt"])

# 4. 主畫面：對話區塊
st.title("🤖 LangChain 多模態 AI Agent")

# 渲染歷史對話
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. 處理使用者輸入與 LangChain 邏輯
if prompt := st.chat_input("請輸入您的提問..."):
    # 顯示使用者輸入
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 建構 LangChain 訊息列 (加入 System Prompt)
    lc_messages = [SystemMessage(content=system_prompt)]
    
    # 將歷史紀錄推入 LangChain 上下文
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        else:
            lc_messages.append(AIMessage(content=m["content"]))

    # 處理多模態檔案與當前對話
    current_content = []
    file_log_text = ""
    
    if uploaded_file is not None:
        file_ext = uploaded_file.name.split('.')[-1].lower()
        if file_ext == 'txt':
            content = uploaded_file.getvalue().decode("utf-8")
            current_content.append({"type": "text", "text": f"檔案內容：\n{content}\n\n我的問題是：{prompt}"})
            file_log_text = f"[附加文字檔: {uploaded_file.name}] "
        elif file_ext == 'pdf':
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            content = "\n".join([page.extract_text() for page in pdf_reader.pages if page.extract_text()])
            current_content.append({"type": "text", "text": f"PDF內容：\n{content}\n\n我的問題是：{prompt}"})
            file_log_text = f"[附加 PDF: {uploaded_file.name}] "
        elif file_ext in ['png', 'jpg', 'jpeg']:
            base64_img = base64.b64encode(uploaded_file.getvalue()).decode("utf-8")
            current_content.append({"type": "text", "text": prompt})
            current_content.append({"type": "image_url", "image_url": {"url": f"data:image/{file_ext};base64,{base64_img}"}})
            file_log_text = f"[附加圖片: {uploaded_file.name}] "
    else:
        current_content = prompt

    lc_messages.append(HumanMessage(content=current_content))
    
    # 寫入 User JSON 紀錄
    st.session_state.json_history.append({
        "timestamp": datetime.now().isoformat(),
        "role": "user",
        "content": file_log_text + prompt
    })

    # 呼叫 Gemini 並顯示回覆
    with st.chat_message("assistant"):
        try:
            response = llm.invoke(lc_messages)
            ai_reply = response.content
            st.markdown(ai_reply)
            
            # 寫入狀態與 JSON 紀錄
            st.session_state.messages.append({"role": "assistant", "content": ai_reply})
            st.session_state.json_history.append({
                "timestamp": datetime.now().isoformat(),
                "role": "ai",
                "content": ai_reply
            })
            
            # 觸發自動存檔
            save_json_history()
            
        except Exception as e:
            st.error(f"模型執行發生錯誤: {e}")