from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model= "llama-3.3-70b-versatile", api_key=api_key)

parser = StrOutputParser()

template1= PromptTemplate(
    template="Generate a joke about {topic}.",
    input_variables=["topic"]
)
template2 = PromptTemplate(
    template="Explin this joke {topic}.",
    input_variables=["topic"]
)

joke_chain = RunnableSequence(template1, llm, parser)

parallel_chain = RunnableParallel(
    {
        "joke":RunnablePassthrough(),
        "explanation":RunnableSequence(template2, llm, parser)
    }
)

chain = RunnableSequence(joke_chain, parallel_chain)
result = chain.invoke({"topic":"Computer Evolution"})
print(result)