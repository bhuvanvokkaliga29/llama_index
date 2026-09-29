"""
Regression tests for MultiModalVectorIndexRetriever.

Verifies that the retriever correctly initializes base-class state
(object_map, _verbose) by calling super().__init__().

Fixes https://github.com/run-llama/llama_index/issues/22080
"""

from llama_index.core import MockEmbedding
from llama_index.core.embeddings import MockMultiModalEmbedding
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.core.indices.multi_modal.retriever import (
    MultiModalVectorIndexRetriever,
)
from llama_index.core.schema import Document, ImageDocument, QueryBundle


def _build_retriever() -> MultiModalVectorIndexRetriever:
    """Build a minimal MultiModalVectorIndexRetriever for testing."""
    base64_str = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAA"
        "C0lEQVR4nGMAAQAABQABDQottAAAAABJRU5ErkJggg=="
    )
    img = ImageDocument(image=base64_str, metadata={"file_name": "tiny.png"})
    index = MultiModalVectorStoreIndex.from_documents(
        [Document.example(), img],
        image_embed_model=MockMultiModalEmbedding(embed_dim=3),
        embed_model=MockEmbedding(embed_dim=3),
    )
    retriever = index.as_retriever(similarity_top_k=1, image_similarity_top_k=1)
    assert isinstance(retriever, MultiModalVectorIndexRetriever)
    return retriever


def test_retriever_has_base_retriever_attributes() -> None:
    """super().__init__() must set object_map and _verbose (issue #22080)."""
    retriever = _build_retriever()
    assert hasattr(retriever, "object_map")
    assert isinstance(retriever.object_map, dict)
    assert hasattr(retriever, "_verbose")


def test_retriever_retrieve_does_not_raise() -> None:
    """Calling retrieve() must not raise AttributeError (issue #22080)."""
    retriever = _build_retriever()
    # Should not raise AttributeError: 'MultiModalVectorIndexRetriever'
    # object has no attribute 'object_map'
    nodes = retriever.retrieve(QueryBundle("test query"))
    assert isinstance(nodes, list)
