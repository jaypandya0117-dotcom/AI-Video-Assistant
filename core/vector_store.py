import hashlib
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from core.chunking import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, TimedChunk, chunk_transcript
from core.transcript import Transcript

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"

@lru_cache(maxsize=1)  # one model instance for the vector store, graph and router
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name = EMBEDDING_MODEL,
        model_kwargs = {"device" : 'cpu'}
    )


def collection_name_for(video_id: str) -> str:
    """One Chroma collection per video, so videos never mix in retrieval."""
    return f"video_{video_id}"


def _fresh_collection(collection_name: str, embeddings) -> Chroma:
    """Open a collection and empty it, so re-runs never leave stale or duplicate chunks."""
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    vector_store.reset_collection()
    return vector_store


def chunk_metadata(chunk: TimedChunk, transcript: Transcript) -> dict:
    metadata = {
        "chunk_id": chunk.chunk_id,
        "chunk_index": chunk.index,
        "video_id": chunk.video_id,
        "source": transcript.source,
        "start": chunk.start,
        "end": chunk.end,
        "timing": transcript.timing,
    }
    if chunk.word_start is not None and chunk.word_end is not None:
        metadata["word_start"] = chunk.word_start
        metadata["word_end"] = chunk.word_end
    return metadata


def build_vector_store_from_transcript(
    transcript: Transcript,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> Chroma:
    """Index a timestamped transcript: timed chunks in this video's own collection."""
    print("Building vector Store")

    chunks = chunk_transcript(transcript, chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError(f"Transcript for '{transcript.source}' produced no chunks.")

    docs = [
        Document(page_content=chunk.text, metadata=chunk_metadata(chunk, transcript))
        for chunk in chunks
    ]

    vector_store = _fresh_collection(collection_name_for(transcript.video_id), get_embeddings())
    vector_store.add_documents(docs, ids=[chunk.chunk_id for chunk in chunks])
    return vector_store


def build_vector_store(transcript : str)->Chroma:
    """Index plain text (no timestamps). Kept for callers that only have a string."""
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 500,
        chunk_overlap = 50
    )
    chunks = splitter.split_text(transcript)

    docs = [
        Document(page_content=chunk, metadata = {'chunk_index' : i})
        for i,chunk in enumerate(chunks)
    ]

    text_id = hashlib.sha256(transcript.encode("utf-8")).hexdigest()[:12]
    vector_store = _fresh_collection(f"text_{text_id}", get_embeddings())
    vector_store.add_documents(docs, ids=[f"text_{text_id}-c{i:04d}" for i in range(len(docs))])

    return vector_store



def load_vector_store() ->Chroma:
    embeddings = get_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function= embeddings,
        persist_directory=CHROMA_DIR
    )

    return vector_store

def get_retriever(vector_store : Chroma, k :int = 4):
    return vector_store.as_retriever(
        search_type = 'similarity',
        search_kwargs = {"k":k}
    )
