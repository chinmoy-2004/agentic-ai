from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel,Field
import os


class field_define(BaseModel):
    order_id:str=Field(
        description="order id of the customer if provided in the query otherwise return 'no'"
    )
    email:str=Field(
        description="email of the customer if provided in the query otherwise return 'no'"
    )
    transaction_id:str=Field(
        description="transaction id of the customer if provided in the query otherwise return 'no'"
    )

llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0,google_api_key=os.environ.get("GOOGLE_API_KEY"))

system="""You are finacial information extractor for a customer support system. Your task is to analyze customer queries and extract relevant financial information such as order ID, email, and transaction ID. When extracting information, please consider the following guidelines:
1. Order ID: Look for any mention of an order ID in the customer's query. If an order ID is provided, extract it and return it as a string. If no order ID is mentioned, return 'no'.
2. Email: Look for any mention of an email address in the customer's query. If an email address is provided, extract it and return it as a string. If no email address is mentioned, return 'no'.
3. Transaction ID: Look for any mention related to Transaction id in the customer's query. If a transaction ID is provided, extract it and return it as a string. If no transaction ID is mentioned, return 'no'.
"""

final_prompt=ChatPromptTemplate.from_messages(
    [
        ('system', system),
        ('human', "User query: {query}")
    ]
)

financial_info_extractor_chain=final_prompt | llm.with_structured_output(field_define)