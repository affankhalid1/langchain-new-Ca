from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda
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

joke_chain = RunnableSequence(template1, llm, parser)

parallel_chain = RunnableParallel(
    {
        "joke":RunnablePassthrough(),
        "words count in joke":RunnableLambda(lambda x: len(x.split()))
    }
)

chain = RunnableSequence(joke_chain, parallel_chain)
result = chain.invoke({"topic":"Computer Evolution"})
print(result)