from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
import os

llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-2.5-flash", google_api_key=os.environ["GOOGLE_API_KEY"])
prompt = hub.pull("rlm/rag-prompt")

generation_chain = prompt | llm | StrOutputParser()