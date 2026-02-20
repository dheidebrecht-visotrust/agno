import json
from hashlib import md5
from typing import List
from unittest.mock import MagicMock, patch

import pytest

from agno.filters import AND, EQ, GT, IN, LT, NOT, OR
from agno.knowledge.document import Document
from agno.vectordb.distance import Distance
from agno.vectordb.s3vectors import S3Vectors
from agno.vectordb.search import SearchType

# Configuration for tests
TEST_BUCKET_NAME = "test-vector-bucket"
TEST_INDEX_NAME = "test-index"
TEST_REGION = "us-east-1"
TEST_DIMENSIONS = 1024


class _NotFoundException(Exception):
    """Mock NotFoundException for S3 Vectors client."""

    pass


@pytest.fixture
def mock_s3vectors_client():
    """Create a mock boto3 s3vectors client."""
    client = MagicMock()

    # Set up exceptions
    exceptions = MagicMock()
    exceptions.NotFoundException = _NotFoundException
    client.exceptions = exceptions

    # Mock lifecycle operations
    client.get_vector_bucket.return_value = {"vectorBucketName": TEST_BUCKET_NAME}
    client.get_index.return_value = {"indexName": TEST_INDEX_NAME}
    client.create_vector_bucket.return_value = {}
    client.create_index.return_value = {}
    client.delete_index.return_value = {}
    client.delete_vector_bucket.return_value = {}

    # Mock vector operations
    client.put_vectors.return_value = {}
    client.delete_vectors.return_value = {}
    client.get_vectors.return_value = {"vectors": []}
    client.query_vectors.return_value = {"vectors": []}

    # Mock paginator for get_count
    paginator = MagicMock()
    paginator.paginate.return_value = [{"vectors": []}]
    client.get_paginator.return_value = paginator

    return client


@pytest.fixture
def mock_s3vectors_db(mock_s3vectors_client, mock_embedder):
    """Create an S3Vectors instance with mocked dependencies."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3") as mock_boto3:
        mock_boto3.client.return_value = mock_s3vectors_client
        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            region_name=TEST_REGION,
            distance=Distance.cosine,
            embedder=mock_embedder,
        )
        db._client = mock_s3vectors_client
        yield db


def create_test_documents(num_docs=3):
    """Helper to create test documents."""
    return [
        Document(
            id=f"doc_{i}",
            content=f"This is test document {i}",
            meta_data={"type": "test", "index": i},
            name=f"test_doc_{i}",
        )
        for i in range(num_docs)
    ]


@pytest.fixture
def sample_documents() -> List[Document]:
    """Fixture to create sample documents."""
    return [
        Document(
            content="Tom Kha Gai is a Thai coconut soup with chicken",
            meta_data={"cuisine": "Thai", "type": "soup"},
            name="tom_kha",
        ),
        Document(
            content="Pad Thai is a stir-fried rice noodle dish",
            meta_data={"cuisine": "Thai", "type": "noodles"},
            name="pad_thai",
        ),
        Document(
            content="Green curry is a spicy Thai curry with coconut milk",
            meta_data={"cuisine": "Thai", "type": "curry"},
            name="green_curry",
        ),
    ]


# ---------------------------------------------------------------------------
# Initialization Tests
# ---------------------------------------------------------------------------


def test_initialization(mock_embedder):
    """Test basic initialization with required and default parameters."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            region_name=TEST_REGION,
            embedder=mock_embedder,
        )

        assert db.vector_bucket_name == TEST_BUCKET_NAME
        assert db.index_name == TEST_INDEX_NAME
        assert db.region_name == TEST_REGION
        assert db.distance == Distance.cosine
        assert db.dimensions == TEST_DIMENSIONS
        assert db.create_vector_bucket_flag is True
        assert db.non_filterable_metadata_keys == ["text", "meta_data"]
        assert db._client is None
        assert db.reranker is None
        assert db.similarity_threshold is None


def test_initialization_with_l2_distance(mock_embedder):
    """Test initialization with L2 distance metric."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            distance=Distance.l2,
            embedder=mock_embedder,
        )

        assert db.distance == Distance.l2


def test_initialization_rejects_max_inner_product(mock_embedder):
    """Test that max_inner_product distance is rejected."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        with pytest.raises(ValueError, match="max_inner_product"):
            S3Vectors(
                vector_bucket_name=TEST_BUCKET_NAME,
                index_name=TEST_INDEX_NAME,
                distance=Distance.max_inner_product,
                embedder=mock_embedder,
            )


def test_initialization_requires_bucket_name(mock_embedder):
    """Test that empty vector_bucket_name raises ValueError."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        with pytest.raises(ValueError, match="vector_bucket_name"):
            S3Vectors(
                vector_bucket_name="",
                index_name=TEST_INDEX_NAME,
                embedder=mock_embedder,
            )


def test_initialization_requires_index_name(mock_embedder):
    """Test that empty index_name raises ValueError."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        with pytest.raises(ValueError, match="index_name"):
            S3Vectors(
                vector_bucket_name=TEST_BUCKET_NAME,
                index_name="",
                embedder=mock_embedder,
            )


def test_initialization_custom_non_filterable_keys(mock_embedder):
    """Test initialization with custom non-filterable metadata keys."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        custom_keys = ["text", "meta_data", "custom_field"]
        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            embedder=mock_embedder,
            non_filterable_metadata_keys=custom_keys,
        )

        assert db.non_filterable_metadata_keys == custom_keys


def test_initialization_with_aws_credentials(mock_embedder):
    """Test initialization with explicit AWS credentials."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3"):
        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            embedder=mock_embedder,
            aws_access_key_id="AKIAIOSFODNN7EXAMPLE",
            aws_secret_access_key="wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            aws_session_token="FwoGZXIvYXdzEBY",
        )

        assert db.aws_access_key_id == "AKIAIOSFODNN7EXAMPLE"
        assert db.aws_secret_access_key == "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        assert db.aws_session_token == "FwoGZXIvYXdzEBY"


# ---------------------------------------------------------------------------
# Client Property Tests
# ---------------------------------------------------------------------------


def test_client_property(mock_embedder):
    """Test lazy client initialization."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3") as mock_boto3:
        mock_client = MagicMock()
        mock_boto3.client.return_value = mock_client

        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            region_name=TEST_REGION,
            embedder=mock_embedder,
        )

        assert db._client is None
        client = db.client
        assert client is mock_client
        mock_boto3.client.assert_called_once_with(
            service_name="s3vectors",
            region_name=TEST_REGION,
        )


def test_client_property_cached(mock_s3vectors_db, mock_s3vectors_client):
    """Test that client property returns cached client on subsequent calls."""
    client1 = mock_s3vectors_db.client
    client2 = mock_s3vectors_db.client
    assert client1 is client2
    assert client1 is mock_s3vectors_client


# ---------------------------------------------------------------------------
# Helper Method Tests
# ---------------------------------------------------------------------------


def test_s3_distance_metric_cosine(mock_s3vectors_db):
    """Test cosine distance metric mapping."""
    mock_s3vectors_db.distance = Distance.cosine
    assert mock_s3vectors_db._s3_distance_metric() == "cosine"


def test_s3_distance_metric_l2(mock_s3vectors_db):
    """Test l2 distance metric mapping."""
    mock_s3vectors_db.distance = Distance.l2
    assert mock_s3vectors_db._s3_distance_metric() == "euclidean"


def test_vector_key():
    """Test deterministic vector key generation."""
    key1 = S3Vectors._vector_key("doc1", "hash1")
    key2 = S3Vectors._vector_key("doc1", "hash1")
    key3 = S3Vectors._vector_key("doc2", "hash1")

    assert key1 == key2  # Same inputs -> same key
    assert key1 != key3  # Different inputs -> different key
    assert key1 == md5("doc1_hash1".encode()).hexdigest()


def test_build_metadata(mock_s3vectors_db):
    """Test metadata construction for a document."""
    doc = Document(
        id="test_id",
        content="Hello world",
        meta_data={"key": "value"},
        name="test_doc",
        content_id="cid_123",
    )

    metadata = mock_s3vectors_db._build_metadata(doc, "content_hash_1")

    assert metadata["text"] == "Hello world"
    assert json.loads(metadata["meta_data"]) == {"key": "value"}
    assert metadata["name"] == "test_doc"
    assert metadata["content_id"] == "cid_123"
    assert metadata["content_hash"] == "content_hash_1"


def test_build_metadata_with_filters(mock_s3vectors_db):
    """Test metadata construction with user-supplied filters."""
    doc = Document(content="Hello", meta_data={})
    metadata = mock_s3vectors_db._build_metadata(doc, "hash", filters={"category": "test"})

    assert metadata["category"] == "test"


def test_build_metadata_no_name_or_content_id(mock_s3vectors_db):
    """Test metadata construction when name and content_id are None."""
    doc = Document(content="Hello", meta_data={})
    metadata = mock_s3vectors_db._build_metadata(doc, "hash")

    assert "name" not in metadata
    assert "content_id" not in metadata
    assert metadata["content_hash"] == "hash"


def test_document_from_vector(mock_s3vectors_db):
    """Test document reconstruction from S3 Vectors result."""
    vector = {
        "key": "vec_key_1",
        "metadata": {
            "text": "Some content",
            "meta_data": '{"cuisine": "Thai"}',
            "name": "my_doc",
            "content_id": "cid_1",
        },
        "distance": 0.1,
    }

    doc = mock_s3vectors_db._document_from_vector(vector)

    assert doc.id == "vec_key_1"
    assert doc.content == "Some content"
    assert doc.name == "my_doc"
    assert doc.content_id == "cid_1"
    assert doc.meta_data["cuisine"] == "Thai"
    assert "similarity_score" in doc.meta_data


def test_document_from_vector_invalid_json_metadata(mock_s3vectors_db):
    """Test document reconstruction with invalid JSON in meta_data."""
    vector = {
        "key": "vec_key_1",
        "metadata": {
            "text": "Content",
            "meta_data": "not-json",
        },
    }

    doc = mock_s3vectors_db._document_from_vector(vector)

    assert doc.content == "Content"
    assert doc.meta_data == {}


# ---------------------------------------------------------------------------
# FilterExpr Conversion Tests
# ---------------------------------------------------------------------------


def test_filter_expr_eq():
    """Test EQ filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(EQ("name", "test"))
    assert result == {"name": {"$eq": "test"}}


def test_filter_expr_gt():
    """Test GT filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(GT("score", 0.5))
    assert result == {"score": {"$gt": 0.5}}


def test_filter_expr_lt():
    """Test LT filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(LT("score", 0.9))
    assert result == {"score": {"$lt": 0.9}}


def test_filter_expr_in():
    """Test IN filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(IN("type", ["soup", "curry"]))
    assert result == {"type": {"$in": ["soup", "curry"]}}


def test_filter_expr_and():
    """Test AND filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(AND(EQ("a", 1), EQ("b", 2)))
    assert result == {"$and": [{"a": {"$eq": 1}}, {"b": {"$eq": 2}}]}


def test_filter_expr_or():
    """Test OR filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(OR(EQ("a", 1), EQ("b", 2)))
    assert result == {"$or": [{"a": {"$eq": 1}}, {"b": {"$eq": 2}}]}


def test_filter_expr_not_eq():
    """Test NOT(EQ) filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(NOT(EQ("name", "test")))
    assert result == {"name": {"$ne": "test"}}


def test_filter_expr_not_in():
    """Test NOT(IN) filter expression conversion."""
    result = S3Vectors._filter_expr_to_s3(NOT(IN("type", ["soup"])))
    assert result == {"type": {"$nin": ["soup"]}}


def test_filter_expr_not_unsupported():
    """Test NOT with unsupported inner expression returns empty dict."""
    result = S3Vectors._filter_expr_to_s3(NOT(GT("x", 5)))
    assert result == {}


def test_resolve_search_filter_none(mock_s3vectors_db):
    """Test resolving None filters."""
    assert mock_s3vectors_db._resolve_search_filter(None) is None


def test_resolve_search_filter_dict(mock_s3vectors_db):
    """Test resolving dict filters."""
    f = {"name": "test"}
    assert mock_s3vectors_db._resolve_search_filter(f) == {"name": "test"}


def test_resolve_search_filter_empty_dict(mock_s3vectors_db):
    """Test resolving empty dict returns None."""
    assert mock_s3vectors_db._resolve_search_filter({}) is None


def test_resolve_search_filter_single_expr(mock_s3vectors_db):
    """Test resolving a single FilterExpr in a list."""
    result = mock_s3vectors_db._resolve_search_filter([EQ("name", "test")])
    assert result == {"name": {"$eq": "test"}}


def test_resolve_search_filter_multiple_exprs(mock_s3vectors_db):
    """Test resolving multiple FilterExpr in a list combines with $and."""
    result = mock_s3vectors_db._resolve_search_filter([EQ("a", 1), EQ("b", 2)])
    assert result == {"$and": [{"a": {"$eq": 1}}, {"b": {"$eq": 2}}]}


# ---------------------------------------------------------------------------
# Lifecycle Tests
# ---------------------------------------------------------------------------


def test_exists(mock_s3vectors_db, mock_s3vectors_client):
    """Test exists method when both bucket and index exist."""
    assert mock_s3vectors_db.exists() is True
    mock_s3vectors_client.get_vector_bucket.assert_called_with(vectorBucketName=TEST_BUCKET_NAME)
    mock_s3vectors_client.get_index.assert_called_with(
        vectorBucketName=TEST_BUCKET_NAME,
        indexName=TEST_INDEX_NAME,
    )


def test_exists_bucket_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test exists returns False when bucket not found."""
    mock_s3vectors_client.get_vector_bucket.side_effect = _NotFoundException("Not found")
    assert mock_s3vectors_db.exists() is False


def test_exists_index_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test exists returns False when index not found."""
    mock_s3vectors_client.get_index.side_effect = _NotFoundException("Not found")
    assert mock_s3vectors_db.exists() is False


def test_create(mock_s3vectors_db, mock_s3vectors_client):
    """Test create method when neither bucket nor index exist."""
    mock_s3vectors_client.get_vector_bucket.side_effect = _NotFoundException("Not found")
    mock_s3vectors_client.get_index.side_effect = _NotFoundException("Not found")

    mock_s3vectors_db.create()

    mock_s3vectors_client.create_vector_bucket.assert_called_once_with(vectorBucketName=TEST_BUCKET_NAME)
    mock_s3vectors_client.create_index.assert_called_once()
    call_kwargs = mock_s3vectors_client.create_index.call_args[1]
    assert call_kwargs["vectorBucketName"] == TEST_BUCKET_NAME
    assert call_kwargs["indexName"] == TEST_INDEX_NAME
    assert call_kwargs["dimension"] == TEST_DIMENSIONS
    assert call_kwargs["distanceMetric"] == "cosine"
    assert call_kwargs["dataType"] == "float32"


def test_create_bucket_already_exists(mock_s3vectors_db, mock_s3vectors_client):
    """Test create skips bucket creation when it already exists."""
    # Bucket exists, index does not
    mock_s3vectors_client.get_index.side_effect = _NotFoundException("Not found")

    mock_s3vectors_db.create()

    mock_s3vectors_client.create_vector_bucket.assert_not_called()
    mock_s3vectors_client.create_index.assert_called_once()


def test_create_both_exist(mock_s3vectors_db, mock_s3vectors_client):
    """Test create does nothing when both bucket and index exist."""
    mock_s3vectors_db.create()

    mock_s3vectors_client.create_vector_bucket.assert_not_called()
    mock_s3vectors_client.create_index.assert_not_called()


def test_create_skip_bucket(mock_embedder, mock_s3vectors_client):
    """Test create with create_vector_bucket=False."""
    with patch("agno.vectordb.s3vectors.s3vectors.boto3") as mock_boto3:
        mock_boto3.client.return_value = mock_s3vectors_client
        db = S3Vectors(
            vector_bucket_name=TEST_BUCKET_NAME,
            index_name=TEST_INDEX_NAME,
            embedder=mock_embedder,
            create_vector_bucket=False,
        )
        db._client = mock_s3vectors_client
        mock_s3vectors_client.get_index.side_effect = _NotFoundException("Not found")

        db.create()

        mock_s3vectors_client.create_vector_bucket.assert_not_called()
        mock_s3vectors_client.create_index.assert_called_once()


def test_drop(mock_s3vectors_db, mock_s3vectors_client):
    """Test drop method when index exists."""
    mock_s3vectors_db.drop()

    mock_s3vectors_client.delete_index.assert_called_once_with(
        vectorBucketName=TEST_BUCKET_NAME,
        indexName=TEST_INDEX_NAME,
    )


def test_drop_index_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test drop does nothing when index doesn't exist."""
    mock_s3vectors_client.get_index.side_effect = _NotFoundException("Not found")

    mock_s3vectors_db.drop()

    mock_s3vectors_client.delete_index.assert_not_called()


# ---------------------------------------------------------------------------
# Existence Check Tests
# ---------------------------------------------------------------------------


def test_name_exists(mock_s3vectors_db, mock_s3vectors_client):
    """Test name_exists returns True when matching vectors found."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": [{"key": "vec_1", "metadata": {"name": "my_doc"}}]}

    assert mock_s3vectors_db.name_exists("my_doc") is True

    call_kwargs = mock_s3vectors_client.query_vectors.call_args[1]
    assert call_kwargs["filter"] == {"name": "my_doc"}
    assert call_kwargs["topK"] == 1


def test_name_exists_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test name_exists returns False when no matching vectors found."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    assert mock_s3vectors_db.name_exists("nonexistent") is False


def test_id_exists(mock_s3vectors_db, mock_s3vectors_client):
    """Test id_exists returns True when vector found."""
    mock_s3vectors_client.get_vectors.return_value = {"vectors": [{"key": "vec_key_1"}]}

    assert mock_s3vectors_db.id_exists("vec_key_1") is True

    mock_s3vectors_client.get_vectors.assert_called_with(
        vectorBucketName=TEST_BUCKET_NAME,
        indexName=TEST_INDEX_NAME,
        keys=["vec_key_1"],
        returnMetadata=False,
        returnData=False,
    )


def test_id_exists_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test id_exists returns False when vector not found."""
    mock_s3vectors_client.get_vectors.return_value = {"vectors": []}

    assert mock_s3vectors_db.id_exists("nonexistent") is False


def test_content_hash_exists(mock_s3vectors_db, mock_s3vectors_client):
    """Test content_hash_exists returns True when matching vectors found."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": [{"key": "vec_1"}]}

    assert mock_s3vectors_db.content_hash_exists("hash_123") is True

    call_kwargs = mock_s3vectors_client.query_vectors.call_args[1]
    assert call_kwargs["filter"] == {"content_hash": "hash_123"}


def test_content_hash_exists_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test content_hash_exists returns False when no match."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    assert mock_s3vectors_db.content_hash_exists("nonexistent") is False


# ---------------------------------------------------------------------------
# Insert / Upsert Tests
# ---------------------------------------------------------------------------


def test_insert(mock_s3vectors_db, mock_s3vectors_client, sample_documents):
    """Test inserting documents."""
    mock_s3vectors_db.insert(documents=sample_documents, content_hash="test_hash")

    mock_s3vectors_client.put_vectors.assert_called_once()
    call_kwargs = mock_s3vectors_client.put_vectors.call_args[1]
    assert call_kwargs["vectorBucketName"] == TEST_BUCKET_NAME
    assert call_kwargs["indexName"] == TEST_INDEX_NAME
    assert len(call_kwargs["vectors"]) == 3

    # Verify vector structure
    vec = call_kwargs["vectors"][0]
    assert "key" in vec
    assert "data" in vec
    assert "metadata" in vec
    assert vec["data"] == {"float32": [0.1] * TEST_DIMENSIONS}
    assert vec["metadata"]["content_hash"] == "test_hash"


def test_insert_with_filters(mock_s3vectors_db, mock_s3vectors_client):
    """Test inserting documents with user filters."""
    docs = create_test_documents(1)

    mock_s3vectors_db.insert(
        documents=docs,
        content_hash="test_hash",
        filters={"category": "recipes"},
    )

    call_kwargs = mock_s3vectors_client.put_vectors.call_args[1]
    vec_metadata = call_kwargs["vectors"][0]["metadata"]
    assert vec_metadata["category"] == "recipes"


def test_upsert(mock_s3vectors_db, mock_s3vectors_client):
    """Test upsert deletes existing vectors then inserts."""
    docs = create_test_documents(2)

    # Simulate content_hash already exists
    mock_s3vectors_client.query_vectors.side_effect = [
        # content_hash_exists check
        {"vectors": [{"key": "old_vec_1"}]},
        # _find_and_delete_by_filter query
        {"vectors": [{"key": "old_vec_1"}]},
        # _find_and_delete_by_filter second loop (no more results)
        {"vectors": []},
    ]

    mock_s3vectors_db.upsert(documents=docs, content_hash="test_hash")

    # Should have deleted old vectors and inserted new ones
    mock_s3vectors_client.delete_vectors.assert_called_once()
    mock_s3vectors_client.put_vectors.assert_called_once()


def test_upsert_no_existing(mock_s3vectors_db, mock_s3vectors_client):
    """Test upsert when no existing vectors with that content hash."""
    docs = create_test_documents(1)

    # content_hash_exists returns empty (no existing vectors)
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    mock_s3vectors_db.upsert(documents=docs, content_hash="new_hash")

    # Should not delete, just insert
    mock_s3vectors_client.delete_vectors.assert_not_called()
    mock_s3vectors_client.put_vectors.assert_called_once()


def test_upsert_available(mock_s3vectors_db):
    """Test upsert_available returns True."""
    assert mock_s3vectors_db.upsert_available() is True


# ---------------------------------------------------------------------------
# Search Tests
# ---------------------------------------------------------------------------


def test_search(mock_s3vectors_db, mock_s3vectors_client, mock_embedder):
    """Test search returns matching documents."""
    mock_s3vectors_client.query_vectors.return_value = {
        "vectors": [
            {
                "key": "vec_1",
                "metadata": {
                    "text": "Tom Kha Gai is a Thai coconut soup",
                    "meta_data": '{"cuisine": "Thai"}',
                    "name": "tom_kha",
                },
                "distance": 0.1,
            },
            {
                "key": "vec_2",
                "metadata": {
                    "text": "Pad Thai is a stir-fried noodle dish",
                    "meta_data": '{"cuisine": "Thai"}',
                    "name": "pad_thai",
                },
                "distance": 0.3,
            },
        ]
    }

    results = mock_s3vectors_db.search("Thai food", limit=5)

    assert len(results) == 2
    assert results[0].name == "tom_kha"
    assert results[0].content == "Tom Kha Gai is a Thai coconut soup"
    assert results[1].name == "pad_thai"

    mock_embedder.get_embedding.assert_called_with("Thai food")

    call_kwargs = mock_s3vectors_client.query_vectors.call_args[1]
    assert call_kwargs["vectorBucketName"] == TEST_BUCKET_NAME
    assert call_kwargs["indexName"] == TEST_INDEX_NAME
    assert call_kwargs["topK"] == 5
    assert call_kwargs["returnMetadata"] is True
    assert call_kwargs["returnDistance"] is True


def test_search_with_filters(mock_s3vectors_db, mock_s3vectors_client):
    """Test search with dict filters."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    mock_s3vectors_db.search("query", filters={"name": "tom_kha"})

    call_kwargs = mock_s3vectors_client.query_vectors.call_args[1]
    assert call_kwargs["filter"] == {"name": "tom_kha"}


def test_search_with_filter_expr(mock_s3vectors_db, mock_s3vectors_client):
    """Test search with FilterExpr filters."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    mock_s3vectors_db.search("query", filters=[EQ("cuisine", "Thai")])

    call_kwargs = mock_s3vectors_client.query_vectors.call_args[1]
    assert call_kwargs["filter"] == {"cuisine": {"$eq": "Thai"}}


def test_search_with_similarity_threshold(mock_s3vectors_db, mock_s3vectors_client):
    """Test search filters results by similarity threshold."""
    mock_s3vectors_db.similarity_threshold = 0.8

    mock_s3vectors_client.query_vectors.return_value = {
        "vectors": [
            {
                "key": "vec_1",
                "metadata": {"text": "Very relevant", "meta_data": "{}"},
                "distance": 0.05,  # cosine distance -> high similarity
            },
            {
                "key": "vec_2",
                "metadata": {"text": "Not relevant", "meta_data": "{}"},
                "distance": 0.9,  # cosine distance -> low similarity
            },
        ]
    }

    results = mock_s3vectors_db.search("query", limit=5)

    # Only the first result should pass the threshold
    assert len(results) == 1
    assert results[0].content == "Very relevant"


def test_search_no_embedding(mock_s3vectors_db, mock_embedder):
    """Test search returns empty when embedding fails."""
    original_return_value = mock_embedder.get_embedding.return_value
    mock_embedder.get_embedding.return_value = None
    try:
        results = mock_s3vectors_db.search("query")
        assert results == []
    finally:
        mock_embedder.get_embedding.return_value = original_return_value


def test_search_limit_capped(mock_s3vectors_db, mock_s3vectors_client):
    """Test search caps topK at 100."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    mock_s3vectors_db.search("query", limit=200)

    call_kwargs = mock_s3vectors_client.query_vectors.call_args[1]
    assert call_kwargs["topK"] == 100


def test_search_with_reranker(mock_s3vectors_db, mock_s3vectors_client):
    """Test search applies reranker to results."""
    mock_reranker = MagicMock()
    reranked_docs = [Document(content="Reranked")]
    mock_reranker.rerank.return_value = reranked_docs
    mock_s3vectors_db.reranker = mock_reranker

    mock_s3vectors_client.query_vectors.return_value = {
        "vectors": [
            {
                "key": "vec_1",
                "metadata": {"text": "Original", "meta_data": "{}"},
                "distance": 0.1,
            }
        ]
    }

    results = mock_s3vectors_db.search("query")

    assert results == reranked_docs
    mock_reranker.rerank.assert_called_once()


# ---------------------------------------------------------------------------
# Delete Tests
# ---------------------------------------------------------------------------


def test_delete(mock_s3vectors_db, mock_s3vectors_client):
    """Test delete drops and recreates the index."""
    # Index exists
    mock_s3vectors_client.get_index.return_value = {"indexName": TEST_INDEX_NAME}

    result = mock_s3vectors_db.delete()

    assert result is True
    mock_s3vectors_client.delete_index.assert_called_once()


def test_delete_index_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test delete returns True when index doesn't exist."""
    mock_s3vectors_client.get_index.side_effect = _NotFoundException("Not found")

    result = mock_s3vectors_db.delete()

    assert result is True
    mock_s3vectors_client.delete_index.assert_not_called()


def test_delete_by_id(mock_s3vectors_db, mock_s3vectors_client):
    """Test deleting a vector by its key."""
    result = mock_s3vectors_db.delete_by_id("vec_key_1")

    assert result is True
    mock_s3vectors_client.delete_vectors.assert_called_once_with(
        vectorBucketName=TEST_BUCKET_NAME,
        indexName=TEST_INDEX_NAME,
        keys=["vec_key_1"],
    )


def test_delete_by_name(mock_s3vectors_db, mock_s3vectors_client):
    """Test deleting vectors by document name."""
    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": [{"key": "vec_1"}, {"key": "vec_2"}]},
        {"vectors": []},  # Second query returns empty -> loop stops
    ]

    result = mock_s3vectors_db.delete_by_name("tom_kha")

    assert result is True
    call_kwargs = mock_s3vectors_client.query_vectors.call_args_list[0][1]
    assert call_kwargs["filter"] == {"name": "tom_kha"}
    mock_s3vectors_client.delete_vectors.assert_called_once_with(
        vectorBucketName=TEST_BUCKET_NAME,
        indexName=TEST_INDEX_NAME,
        keys=["vec_1", "vec_2"],
    )


def test_delete_by_name_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test delete_by_name returns True even when no vectors found."""
    mock_s3vectors_client.query_vectors.return_value = {"vectors": []}

    result = mock_s3vectors_db.delete_by_name("nonexistent")

    assert result is True
    mock_s3vectors_client.delete_vectors.assert_not_called()


def test_delete_by_metadata(mock_s3vectors_db, mock_s3vectors_client):
    """Test deleting vectors by metadata."""
    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": [{"key": "vec_1"}]},
        {"vectors": []},
    ]

    result = mock_s3vectors_db.delete_by_metadata({"cuisine": "Thai"})

    assert result is True
    call_kwargs = mock_s3vectors_client.query_vectors.call_args_list[0][1]
    assert call_kwargs["filter"] == {"cuisine": "Thai"}


def test_delete_by_metadata_multiple_keys(mock_s3vectors_db, mock_s3vectors_client):
    """Test delete_by_metadata with multiple keys uses $and filter."""
    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": [{"key": "vec_1"}]},
        {"vectors": []},
    ]

    result = mock_s3vectors_db.delete_by_metadata({"cuisine": "Thai", "type": "soup"})

    assert result is True
    call_kwargs = mock_s3vectors_client.query_vectors.call_args_list[0][1]
    s3_filter = call_kwargs["filter"]
    assert "$and" in s3_filter
    # The $and list should contain both key-value pairs
    filter_items = s3_filter["$and"]
    assert len(filter_items) == 2
    filter_keys = {list(f.keys())[0] for f in filter_items}
    assert filter_keys == {"cuisine", "type"}


def test_delete_by_content_id(mock_s3vectors_db, mock_s3vectors_client):
    """Test deleting vectors by content_id."""
    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": [{"key": "vec_1"}]},
        {"vectors": []},
    ]

    result = mock_s3vectors_db.delete_by_content_id("recipe_1")

    assert result is True
    call_kwargs = mock_s3vectors_client.query_vectors.call_args_list[0][1]
    assert call_kwargs["filter"] == {"content_id": "recipe_1"}


def test_delete_by_name_multiple_documents(mock_s3vectors_db, mock_s3vectors_client):
    """Test deleting multiple documents with the same name."""
    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": [{"key": "vec_1"}, {"key": "vec_2"}]},
        {"vectors": []},
    ]

    result = mock_s3vectors_db.delete_by_name("tom_kha")

    assert result is True
    mock_s3vectors_client.delete_vectors.assert_called_once_with(
        vectorBucketName=TEST_BUCKET_NAME,
        indexName=TEST_INDEX_NAME,
        keys=["vec_1", "vec_2"],
    )


def test_delete_by_metadata_complex(mock_s3vectors_db, mock_s3vectors_client):
    """Test deleting documents with complex metadata matching."""
    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": [{"key": "vec_1"}]},
        {"vectors": []},
    ]

    result = mock_s3vectors_db.delete_by_metadata({"cuisine": "Thai", "spicy": True})

    assert result is True
    call_kwargs = mock_s3vectors_client.query_vectors.call_args_list[0][1]
    s3_filter = call_kwargs["filter"]
    assert "$and" in s3_filter


def test_find_and_delete_by_filter_pagination(mock_s3vectors_db, mock_s3vectors_client):
    """Test _find_and_delete_by_filter loops when results == topK limit."""
    # First batch returns 100 (max), second returns fewer -> stops
    batch_100 = [{"key": f"vec_{i}"} for i in range(100)]
    batch_20 = [{"key": f"vec_{i}"} for i in range(100, 120)]

    mock_s3vectors_client.query_vectors.side_effect = [
        {"vectors": batch_100},
        {"vectors": batch_20},
    ]

    result = mock_s3vectors_db._find_and_delete_by_filter({"name": "test"})

    assert result is True
    assert mock_s3vectors_client.delete_vectors.call_count == 2


# ---------------------------------------------------------------------------
# Misc Tests
# ---------------------------------------------------------------------------


def test_get_count(mock_s3vectors_db, mock_s3vectors_client):
    """Test get_count uses paginator."""
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"vectors": [{"key": "v1"}, {"key": "v2"}]},
        {"vectors": [{"key": "v3"}]},
    ]
    mock_s3vectors_client.get_paginator.return_value = paginator

    count = mock_s3vectors_db.get_count()

    assert count == 3
    mock_s3vectors_client.get_paginator.assert_called_with("list_vectors")


def test_get_supported_search_types(mock_s3vectors_db):
    """Test get_supported_search_types returns only vector."""
    assert mock_s3vectors_db.get_supported_search_types() == [SearchType.vector]


def test_optimize_noop(mock_s3vectors_db):
    """Test optimize is a no-op."""
    mock_s3vectors_db.optimize()  # Should not raise


def test_drop_vector_bucket(mock_s3vectors_db, mock_s3vectors_client):
    """Test drop_vector_bucket deletes the bucket."""
    mock_s3vectors_db.drop_vector_bucket()

    mock_s3vectors_client.delete_vector_bucket.assert_called_once_with(
        vectorBucketName=TEST_BUCKET_NAME,
    )


def test_drop_vector_bucket_not_found(mock_s3vectors_db, mock_s3vectors_client):
    """Test drop_vector_bucket does nothing when bucket doesn't exist."""
    mock_s3vectors_client.get_vector_bucket.side_effect = _NotFoundException("Not found")

    mock_s3vectors_db.drop_vector_bucket()

    mock_s3vectors_client.delete_vector_bucket.assert_not_called()


# ---------------------------------------------------------------------------
# Async Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_exists(mock_s3vectors_db):
    """Test async_exists delegates to exists via to_thread."""
    with patch.object(mock_s3vectors_db, "exists", return_value=True), patch("asyncio.to_thread") as mock_to_thread:
        mock_to_thread.return_value = True

        result = await mock_s3vectors_db.async_exists()

        assert result is True
        mock_to_thread.assert_called_once_with(mock_s3vectors_db.exists)


@pytest.mark.asyncio
async def test_async_create(mock_s3vectors_db):
    """Test async_create delegates to create via to_thread."""
    with patch.object(mock_s3vectors_db, "create"), patch("asyncio.to_thread") as mock_to_thread:
        mock_to_thread.return_value = None

        await mock_s3vectors_db.async_create()

        mock_to_thread.assert_called_once_with(mock_s3vectors_db.create)


@pytest.mark.asyncio
async def test_async_drop(mock_s3vectors_db):
    """Test async_drop delegates to drop via to_thread."""
    with patch.object(mock_s3vectors_db, "drop"), patch("asyncio.to_thread") as mock_to_thread:
        mock_to_thread.return_value = None

        await mock_s3vectors_db.async_drop()

        mock_to_thread.assert_called_once_with(mock_s3vectors_db.drop)


@pytest.mark.asyncio
async def test_async_name_exists(mock_s3vectors_db):
    """Test async_name_exists delegates to name_exists via to_thread."""
    with (
        patch.object(mock_s3vectors_db, "name_exists", return_value=True),
        patch("asyncio.to_thread") as mock_to_thread,
    ):
        mock_to_thread.return_value = True

        result = await mock_s3vectors_db.async_name_exists("my_doc")

        assert result is True
        mock_to_thread.assert_called_once_with(mock_s3vectors_db.name_exists, "my_doc")


@pytest.mark.asyncio
async def test_async_insert(mock_s3vectors_db):
    """Test async_insert delegates to insert via to_thread."""
    docs = create_test_documents(1)

    with patch.object(mock_s3vectors_db, "insert"), patch("asyncio.to_thread") as mock_to_thread:
        mock_to_thread.return_value = None

        await mock_s3vectors_db.async_insert(content_hash="hash", documents=docs)

        mock_to_thread.assert_called_once_with(mock_s3vectors_db.insert, "hash", docs, None)


@pytest.mark.asyncio
async def test_async_upsert(mock_s3vectors_db):
    """Test async_upsert delegates to upsert via to_thread."""
    docs = create_test_documents(1)

    with patch.object(mock_s3vectors_db, "upsert"), patch("asyncio.to_thread") as mock_to_thread:
        mock_to_thread.return_value = None

        await mock_s3vectors_db.async_upsert(content_hash="hash", documents=docs)

        mock_to_thread.assert_called_once_with(mock_s3vectors_db.upsert, "hash", docs, None)


@pytest.mark.asyncio
async def test_async_search(mock_s3vectors_db):
    """Test async_search delegates to search via to_thread."""
    expected = [Document(content="Result")]

    with patch.object(mock_s3vectors_db, "search", return_value=expected), patch("asyncio.to_thread") as mock_to_thread:
        mock_to_thread.return_value = expected

        results = await mock_s3vectors_db.async_search("query", limit=3)

        assert results == expected
        mock_to_thread.assert_called_once_with(mock_s3vectors_db.search, "query", 3, None)
