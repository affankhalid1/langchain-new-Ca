from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model= "llama-3.3-70b-versatile", api_key=api_key)

parser = StrOutputParser()

template1= PromptTemplate(
    template="Generate a tweet about {topic}.",
    input_variables=["topic"]
)
template2 = PromptTemplate(
    template="Generate a Linkedin post about {topic}.",
    input_variables=["topic"]
)

parallel_chain = RunnableParallel(
    {
        "tweet":RunnableSequence(template1, llm, parser),
        "linkedin":RunnableSequence(template2, llm, parser)
    }
)

result = parallel_chain.invoke({"topic":"RAG Chatbot"})
print(result)
