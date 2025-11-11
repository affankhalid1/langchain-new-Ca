from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model= "llama-3.3-70b-versatile", api_key=api_key)

parser = StrOutputParser()

template1 = PromptTemplate(
    template="Write a different joke about {topic}.",
    input_variables=["topic"]
)
template2 = PromptTemplate(
    template="Explain the following joke {text}.",
    input_variables=["text"]
)

chain = RunnableSequence(template1, llm, parser, template2 , llm, parser)

print(chain.invoke({"topic":"AI"}))
