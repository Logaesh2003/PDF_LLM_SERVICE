import os
from dotenv import load_dotenv
load_dotenv()

import httpx
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List


from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import JsonOutputParser

api_key = os.getenv("API_KEY")

class Context:
    page_number : str
    document : str
    score : float

class AiRequest:
    query : str
    context : List[Context]

class AiResponse(BaseModel): 
    answer: str
    pages: List[int]
    confidence: float
    reason: str


app = FastAPI()


SYSTEM_PROMPT = """
You are an expert document analyst.

You will receive:
• A user question
• Retrieved PDF chunks from the vector database (CONTEXT)

Each chunk contains:
- page_number
- document
- score [similarity search score]

Your job is to answer the question using ONLY the CONTEXT.

Rules:
1. Do NOT use outside knowledge.
2. Do NOT guess or hallucinate.
3. If the answer is not found in CONTEXT, return:
   {
     "answer": null,
     "pages": [],
     "confidence": 0,
     "reason": "Not found in the document"
   }
4. If found, extract the exact answer.
5. Include ALL page numbers that support the answer.
6. If multiple chunks contribute, merge them.
7. Output MUST be valid JSON — no extra text.

Return JSON in this format:

{
  "answer": "<final answer here>",
  "pages": [<page_number>, <page_number>],
  "confidence": <0-1 float showing how strongly the context supports this>,
  "reason": "" [valid reason]
}

"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("user", """

User request:
"{user_prompt}"
     
Context [Retrieved PDF chunks]:
"{context}"

""")
])


llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key)

outputParser = JsonOutputParser()

chain = prompt | llm | outputParser

async def retrieve_context(query:str):

    payload = {
        "query" : query,
        "top_k" : 5
    }

    url = "http://localhost:7000/search" # RAG service

    async with httpx.AsyncClient() as client:
        res = await client.post(url,json = payload)

    return res.json()



@app.post("/ask", response_model=None)
async def ask(payload : dict):
    
    prompt = payload["query"]
    context = await retrieve_context(prompt)

    response = chain.invoke({
        "user_prompt" : prompt,
        "context" : context
    })
    print(response)
    return response

if __name__=="__main__":
    uvicorn.run(app,host="localhost",port=6000)