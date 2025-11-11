from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableBranch, RunnableLambda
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

conditional_chain = RunnableBranch(
    (lambda x: len(x.split())<10, RunnableSequence(template2, llm ,parser)),
    (lambda x: len(x.split())>10, RunnableLambda(lambda x: x)),
    (RunnableLambda(lambda x: "There is no joke"))
)

chain = RunnableSequence(joke_chain, conditional_chain)
result = chain.invoke({"topic":" lonely"})
print(result)