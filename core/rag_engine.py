from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from pydantic import BaseModel, Field

from core.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from core.graph.pipeline import build_video_graph
from core.graph.queries import GraphIndex
from core.graph_retriever import GraphRetriever, RetrievalResult
from core.llm import get_chat_model
from core.routing.classifiers import LogRegClassifier
from core.routing.examples import Route
from core.routing.router import QueryRouter
from core.transcript import Transcript, format_timestamp
from core.vector_store import (
    build_vector_store,
    build_vector_store_from_transcript,
    get_embeddings,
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

ROUTED_SYSTEM_PROMPT = """You are an expert assistant for a lecture video. Answer the user's question
based ONLY on the context provided below: transcript excerpts, each prefixed with
its [mm:ss–mm:ss] time span, and sometimes facts from the lecture's occurrence
graph (exact times of mentions and the order in which topics came up).

For questions about order or time (before, after, when, first, last), rely on the
graph facts' timestamps. Mention the relevant timestamp (mm:ss) when you can.

If the answer is not found in the context, say:
"I could not find this information in the transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context:
{context}"""


class RoutedAnswer(BaseModel):
    """An answer plus how it was retrieved (shown in the UI)."""

    answer: str
    route: str  # branch that produced the context: temporal / attribute / semantic
    reason: str = ""
    fell_back: bool = False
    anchor_time: float | None = None  # seconds into the video
    sources: list[tuple[float, float]] = Field(default_factory=list)  # chunk time spans


class RoutedRAG:
    """Query-adaptive RAG: route each question, retrieve with that branch, answer.

    The occurrence graph is built with the vector store. If it cannot be built
    (no word timestamps, LLM quota, ...), every question uses semantic retrieval,
    exactly like the plain RAG chain.
    """

    def __init__(
        self,
        transcript: Transcript,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        k: int = 4,
    ) -> None:
        vector_store = build_vector_store_from_transcript(transcript, chunk_size, chunk_overlap)
        self._semantic = get_retriever(vector_store, k=k)

        index: GraphIndex | None = None
        self.graph_note = ""
        try:
            graph = build_video_graph(transcript, chunk_size, chunk_overlap)
            index = GraphIndex(graph, get_embeddings())
        except Exception as e:  # the graph is an enhancement; never block Q&A on it
            self.graph_note = f"Occurrence graph unavailable, so answers use semantic search only ({e})"
            print(self.graph_note)
        self.graph_available = index is not None

        self.router = QueryRouter(LogRegClassifier(get_embeddings(), masked=True), index)
        self.graph_retriever = GraphRetriever(index, self._semantic.invoke, k=k) if index else None
        prompt = ChatPromptTemplate.from_messages([("system", ROUTED_SYSTEM_PROMPT), ("human", "{question}")])
        self._answer_chain = prompt | get_llm() | StrOutputParser()

    def retrieve(self, question: str) -> tuple[RetrievalResult, str]:
        """Route the question and run that branch. Returns the result and a reason."""
        if self.graph_retriever is None:
            docs = self._semantic.invoke(question)
            result = RetrievalResult(branch="semantic", documents=docs,
                                     anchor_time=docs[0].metadata.get("start") if docs else None)
            return result, "no occurrence graph for this video"

        decision = self.router.route(question)
        if decision.route == Route.TEMPORAL:
            result = self.graph_retriever.temporal(question, decision.temporal)
        elif decision.route == Route.ATTRIBUTE:
            result = self.graph_retriever.attribute(question, decision.attribute)
        else:
            result = self.graph_retriever.semantic_retrieve(question)
        reason = f"{decision.reason}; {result.reason}" if result.fell_back else decision.reason
        return result, reason

    def invoke(self, question: str) -> RoutedAnswer:
        result, reason = self.retrieve(question)
        context = format_docs(result.context_documents())
        answer = self._answer_chain.invoke({"context": context, "question": question})
        sources = [(d.metadata["start"], d.metadata["end"]) for d in result.documents
                   if d.metadata.get("start") is not None and d.metadata.get("end") is not None]
        return RoutedAnswer(answer=str(answer), route=result.branch, reason=reason,
                            fell_back=result.fell_back, anchor_time=result.anchor_time, sources=sources)


def build_rag_chain(transcript: str | Transcript):
    """A timestamped Transcript gets the routed, graph-aware RAG; plain text keeps
    the original semantic-only chain."""

    if isinstance(transcript, Transcript):
        return RoutedRAG(transcript)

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


def answer_question(rag_chain, question: str) -> RoutedAnswer:
    """Ask either chain; a plain chain's answer is reported as semantic."""
    response = rag_chain.invoke(question)
    if isinstance(response, RoutedAnswer):
        return response
    return RoutedAnswer(answer=str(response), route="semantic")


def describe_route(response: RoutedAnswer) -> str:
    """One line for the UI/CLI, e.g. "temporal · after 'Gradient Descent' · at 17:43"."""
    parts = [response.route + (" (fallback)" if response.fell_back else "")]
    if response.reason:
        parts.append(response.reason)
    if response.anchor_time is not None:
        parts.append(f"at {format_timestamp(response.anchor_time)}")
    return " · ".join(parts)


def ask_question(rag_chain, question:str) -> str:
    print(f"Question : {question}")
    response = answer_question(rag_chain, question)
    print(f"route : {describe_route(response)}")
    print(f"answer :{response.answer}")
    return response.answer