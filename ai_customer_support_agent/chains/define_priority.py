from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
import os


class define_priority_input(BaseModel):
    """based on the query and category of the query llm need to define the priority of the query"""
    Low:str=Field(
        description="Is the query of low priority? 'yes' or 'no'"
    )
    Medium:str=Field(
        description="Is the query of medium priority? 'yes' or 'no'"
    )
    High:str=Field(
        description="Is the query of high priority? 'yes' or 'no'"
    )
    Critical:str=Field(
        description="Is the query of critical priority? 'yes' or 'no'"
    )


system="""You are a priority classifier for a customer support system. Your task is to analyze customer queries and determine their priority level based on the content of the query and its category. The priority levels are as follows:
1. Low: Queries that are not urgent and can be addressed in a longer timeframe, such as general inquiries or minor issues.
2. Medium: Queries that require attention but are not critical, such as feature requests or non-urgent technical issues.
3. High: Queries that need to be addressed promptly, such as billing issues or account access problems.
4. Critical: Queries that require immediate attention, such as security breaches, major outages, or severe technical problems.
When analyzing a query, please respond with 'yes' or 'no' for each priority level to indicate the appropriate priority for the query. For example, if a query is related to a billing issue that needs prompt attention, you would respond with 'yes' for High and 'no' for the other priority levels. Please ensure that your responses are accurate and concise."""

llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0,google_api_key=os.environ.get("GOOGLE_API_KEY"))

final_prompt=ChatPromptTemplate.from_messages(
    [
        ('system', system),
        ('human', "User query: {query} \n Query category: {category}")
    ]
)

priority_definer_chain=final_prompt | llm.with_structured_output(define_priority_input)