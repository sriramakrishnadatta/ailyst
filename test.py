from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

google_llm_model = ChatGoogleGenerativeAI(
    model='gemini-2.5-flash',
    google_api_key=google_api_key,
    temperature=0.4
)

response = google_llm_model.invoke("Say, hello as Ailyst, the data analyst tutor!")

print(response.content)