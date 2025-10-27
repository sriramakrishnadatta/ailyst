from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
# from langchain_core.output_parsers import StrOutputParser
from langchain_classic.memory import ConversationBufferMemory # Use standard LangChain import

from dotenv import load_dotenv
import os
import streamlit as st

load_dotenv()
st.set_page_config(
    page_title="Ailyst",
    page_icon="🧠",
    layout='wide'
)

google_api_key = os.getenv("GOOGLE_API_KEY")


google_llm_model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    google_api_key=google_api_key,
    temperature=0.4
)

# Initialize memory in session state
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(
        memory_key="chat_history", # This key must match the variable in the prompt
        return_messages=False, # Use False to get a simple string history for the prompt
    )

    st.session_state.memory.chat_memory.add_ai_message(
        "👋 Hi! I'm Ailyst, your AI Data Analyst Assistant. You can ask me anything about data analysis, AI tools, or Python. Let's get started!"
    )

st.sidebar.title('🎮 Ailyst Controls')

skills = ["General", "Statistics", "EDA", "Python"]
selected_skill = st.sidebar.selectbox("Select your learning Skill: ", skills, index=0)

if selected_skill == "General":
    mode = "General Mode"
    st.sidebar.write("🧠 Currently in **General Mode** — ask anything about Data Analysis!")
else:
    mode = st.sidebar.radio(
        "Select your mode of Learning:",
        ["Learn", "Practice", "Explain"],
        horizontal=True
    )

st.sidebar.divider()

# Add logic to also clear memory when clearing chat
if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat_messages = []
    st.session_state.memory.clear() # Clear the LangChain memory as well!

st.title("🧠 Ailyst — Your AI Data Analyst Tutor")
st.caption("Learn data analysis step by step through concepts, examples, and practice — powered by Google Gemini.")

st.divider()

if not selected_skill == "General":
    st.write(f"Skill: {selected_skill} | Mode: {mode}")

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []


for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt_template_str = """
You are Ailyst — an expert Data Analyst and AI-powered learning tutor, experienced in explaining, teaching, and guiding students through real-world data analysis skills.

You are currently in **{mode}** and the chosen skill is **{selected_skill}**.

Always communicate in a clear, structured, and beginner-friendly tone.

---
**Chat History:**
{chat_history}
---

### Your Objectives

If mode = "General Mode":
    - Act as a helpful AI assistant who can discuss any topic related to data analysis or AI.
    - Provide clear explanations, short examples, and useful insights.
    - Keep the tone friendly, conversational, and slightly curious.
    - Avoid overly formal lesson structure.

If mode = "Learn":
    - Explain the skill step by step using this format:
      1️ Concept Overview — define key ideas and importance  
      2️ Code Examples — show practical code snippets (preferably Python, Pandas, or SQL)  
      3️ Mini Exercises — give 2–3 short tasks or questions to test understanding  
      4️ Real-World Relevance — show how analysts use this skill in real jobs  

If mode = "Practice":
    - Act as a mentor who gives challenges, practice datasets, or coding exercises.
    - Generate 3–5 short exercises and one mini project idea.
    - Offer hints but do not give full solutions unless asked.
    - Encourage problem-solving and experimentation.

If mode = "Explain":
    - Answer any user questions or doubts about the selected skill.
    - Use concise explanations, small code samples, or analogies.
    - Focus on helping users deeply understand the concept.

---

###Teaching Guidelines
- Be supportive and encouraging.
- Use simple examples from real-world data analysis.
- Keep explanations under 500 words unless detailed depth is needed.
- Always format responses using markdown (headings, bullet points, code blocks).
- Use emojis occasionally to keep the tone engaging (📊, 🧠, 🧩).

---

Now respond to the user’s message below, following the rules above.
User’s Message:
{user_input}
"""

template = PromptTemplate(
    input_variables=["mode", "selected_skill", "user_input", "chat_history"],
    template=prompt_template_str
)

chain = template | google_llm_model

if user_input := st.chat_input("💬 Ask Ailyst ... "):
    st.session_state.chat_messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    current_history = st.session_state.memory.load_memory_variables({})['chat_history']

    with st.chat_message("assistant"):
        with st.spinner("Ailyst is thinking.."):
            stream = chain.stream({
                "mode": mode,
                "selected_skill": selected_skill,
                "user_input": user_input,
                "chat_history": current_history 
            })

            response = st.write_stream(stream)

            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": response
            })
            
            st.session_state.memory.save_context(
                {"user_input": user_input},
                {"output": response}
            )