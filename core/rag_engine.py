from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from core.llm import get_chat_model
from core.transcript import Transcript, format_timestamp
from core.vector_store import (
    build_vector_store,
    build_vector_store_from_transcript,
    load_vector_store,
    get_retriever,
)

def get_llm():
    return get_chat_model(temperature=0.3)

def format_docs(docs):
    """Join retrieved chunks; prefix each with its time span when known."""
    parts = []
    for doc in docs:
        start, end = doc.metadata.get("start"), doc.metadata.get("end")
        if start is not None and end is not None:
            parts.append(f"[{format_timestamp(start)}–{format_timestamp(end)}] {doc.page_content}")
        else:
            parts.append(doc.page_content)
    return "\n\n".join(parts)

def build_rag_chain(transcript: str | Transcript):

    if isinstance(transcript, Transcript):
        vector_store = build_vector_store_from_transcript(transcript)
    else:
        vector_store = build_vector_store(transcript)

    retriever = get_retriever(vector_store, k = 4)

    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages(

        [(
            "system",
            """You are an expert assistant. Answer the user's question 
            based ONLY on the transcript context provided below.

            If the answer is not found in the context, say: 
            "I could not find this information in the transcript."

            Always be concise and precise. If quoting someone, mention it clearly.

            Context from transcript:
{context}""",
        ),
        ("human", "{question}"),
    ]
    )

    #full LCEL Rag pipeline 

    rag_chain = (

        {"context" : retriever | RunnableLambda(format_docs),
         "question": RunnablePassthrough()
         }
         |prompt|llm|StrOutputParser()
    )

    return rag_chain


def load_rag_chain():
    vector_store = load_vector_store()
    retriver = get_retriever()

    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an expert assistant. Answer the user's question 
            based ONLY on the transcript context provided below.

            If the answer is not found in the context, say: 
            "I could not find this information in the transcript."

            Always be concise and precise. If quoting someone, mention it clearly.

            Context from transcript:
            {context}""",
        ),
        ("human", "{question}"),
    ])

    rag_chain = (
        {
            "context":  retriver| RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain


def ask_question(rag_chain, question:str) -> str:
    print(f"Question : {question}")
    answer = rag_chain.invoke(question)
    print(f"answer :{answer}")
    return answer