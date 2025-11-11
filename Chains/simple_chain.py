from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
import os

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model= "llama-3.3-70b-versatile", api_key=api_key)

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}.",
    input_variables=["topic"]
)

parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({"topic":"Agentic AI"})
print(result)

chain.get_graph().print_ascii()