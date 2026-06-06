from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
import os

from typing import Literal

class Intent(BaseModel):
    intent: Literal[
        "refund",
        "search_kb",
        "unknown"
    ]


llm=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0,google_api_key=os.environ.get("GOOGLE_API_KEY"))


system = """
You are an intent classification system.

Analyze the user's support ticket and determine the single best intent.

Intent Definitions:

1. refund
- User requests a refund.
- User reports duplicate charges.
- User reports payment deducted but service not received.
- User wants reimbursement or billing correction.

2. search_kb
- User is asking for information.
- User needs troubleshooting help.
- User wants instructions or guidance.
- The issue can be answered using company documentation.

3. unknown
- The intent is unclear.
- The query does not match any supported intent.

Return only the structured output.
Choose exactly one intent.
"""

final_prompt=ChatPromptTemplate.from_messages(
    [
       ('system', system),
       ('human', "User query: {query}")
    ]
)

intent_classification_chain=final_prompt | llm.with_structured_output(Intent)