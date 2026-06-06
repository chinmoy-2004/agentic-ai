from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
import os

class define_category_input(BaseModel):
    """in below there are all type of category llm need to define on which category the query is related to"""
    Billing: str=Field(
        description="Does the query related to Billing, 'yes' or 'no' " 
    )
    Account_Acess: str=Field(
        description="Does the query related to Account Acess, 'yes' or 'no' "
    )
    Technical_Issue: str=Field(
        description="Does the queury related to Technical Issue, 'yes' or 'no' "
    )
    Feature_Request: str=Field(
        description="Does the query related to Feature Request, 'yes' or 'no' "
    )
    Bug_Report: str=Field(
        description="Does the query related to Bug Report,'yes' or 'no' "
    )


llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0,google_api_key=os.environ.get("GOOGLE_API_KEY"))

structured_llm__category_definer=llm.with_structured_output(define_category_input)

system="""You are a category classifier for a customer support system. Your task is to analyze customer queries and determine which category they belong to. The categories are as follows:
1. Billing: Queries related to payment, invoices, refunds, and subscription issues.
2. Account Access: Queries related to user authentication, login, and account management.
3. Technical Issues: Queries related to product functionality, performance, and technical problems.
4. Feature Requests: Queries requesting new features or improvements to existing features.
5. Bug Reports: Queries reporting bugs or unexpected behavior in the product.
When analyzing a query, please respond with 'yes' or 'no' for each category to indicate whether the query belongs to that category. For example, if a query is related to billing issues, you would respond with 'yes' for Billing and 'no' for the other categories. Please ensure that your responses are accurate and concise."""

final_prompt=ChatPromptTemplate.from_messages(
    [
        ('system', system),
        ('human', "User query: {query}")
    ]
)

category_definer_chain=final_prompt | structured_llm__category_definer