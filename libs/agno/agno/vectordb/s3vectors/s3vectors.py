import asyncio
import json
from hashlib import md5
from typing import Any, Dict, List, Optional, Union

try:
    import boto3
except ImportError:
    raise ImportError("The `boto3` package is not installed. Please install it via `pip install boto3>=1.40.11`.")

from agno.filters import AND, EQ, GT, IN, LT, NOT, OR, FilterExpr
from agno.knowledge.document import Document
from agno.knowledge.embedder import Embedder
from agno.knowledge.reranker.base import Reranker
from agno.utils.log import log_debug, log_info, log_warning
from agno.vectordb.base import VectorDb
from agno.vectordb.distance import Distance
from agno.vectordb.score import normalize_cosine, normalize_l2
from agno.vectordb.search import SearchType

# Maximum batch sizes for S3 Vectors API calls
_PUT_BATCH_SIZE = 500
_DELETE_BATCH_SIZE = 500
_GET_BATCH_SIZE = 100
_QUERY_TOP_K_MAX = 100

# Default non-filterable metadata keys
_DEFAULT_NON_FILTERABLE_KEYS = ["text", "meta_data"]


class S3Vectors(VectorDb):
    """Vector database implementation using Amazon S3 Vectors.

    Amazon S3 Vectors is a purpose-built vector storage service within Amazon S3,
    offering vector buckets optimised for storing, accessing, and querying vector
    embeddings via the boto3 ``s3vectors`` client.

    Args:
        vector_bucket_name: Name of the S3 vector bucket (3-63 chars, lowercase).
        index_name: Name of the vector index within the bucket (3-63 chars, lowercase).
        name: Optional display name for the vector database.
        description: Optional description.
        id: Optional custom ID. If not provided, an id will be generated.
        embedder: Embedder for generating vectors. Defaults to OpenAIEmbedder.
        distance: Distance metric (``cosine`` or ``l2``). Defaults to cosine.
        region_name: AWS region (e.g. ``us-east-1``).
        aws_access_key_id: AWS access key. Falls back to environment / IAM role.
        aws_secret_access_key: AWS secret key.
        aws_session_token: AWS session token for temporary credentials.
        endpoint_url: Custom endpoint URL (useful for local testing).
        non_filterable_metadata_keys: Keys stored as non-filterable metadata on
            each vector. Defaults to ``["text", "meta_data"]``. The ``text`` key
            stores document content and ``meta_data`` stores the JSON-serialised
            document metadata dictionary. Up to 10 keys allowed by S3 Vectors.
        create_vector_bucket: If True, create the vector bucket automatically
            when ``create()`` is called. Defaults to True.
        reranker: Optional reranker for result refinement.
        similarity_threshold: Minimum similarity score (0.0-1.0) to filter results.

    Example:
        >>> from agno.vectordb.s3vectors import S3Vectors, Distance
        >>> from agno.knowledge.embedder.openai import OpenAIEmbedder
        >>>
        >>> db = S3Vectors(
        ...     vector_bucket_name="my-embeddings",
        ...     index_name="documents",
        ...     region_name="us-east-1",
        ...     distance=Distance.cosine,
        ...     embedder=OpenAIEmbedder(dimensions=1536),
        ... )
        >>> db.create()
    """

    def __init__(
        self,
        vector_bucket_name: str,
        index_name: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        id: Optional[str] = None,
        embedder: Optional[Embedder] = None,
        distance: Distance = Distance.cosine,
        region_name: Optional[str] = None,
        aws_access_key_id: Optional[str] = None,
        aws_secret_access_key: Optional[str] = None,
        aws_session_token: Optional[str] = None,
        endpoint_url: Optional[str] = None,
        non_filterable_metadata_keys: Optional[List[str]] = None,
        create_vector_bucket: bool = True,
        reranker: Optional[Reranker] = None,
        similarity_threshold: Optional[float] = None,
    ):
        if not vector_bucket_name:
            raise ValueError("vector_bucket_name must be provided.")
        if not index_name:
            raise ValueError("index_name must be provided.")
        if distance == Distance.max_inner_product:
            raise ValueError(
                "S3 Vectors does not support max_inner_product distance. Use Distance.cosine or Distance.l2."
            )

        # Generate deterministic id
        if id is None:
            from agno.utils.string import generate_id

            seed = f"s3vectors#{region_name or 'default'}#{vector_bucket_name}#{index_name}"
            id = generate_id(seed)

        super().__init__(
            id=id,
            name=name,
            description=description,
            similarity_threshold=similarity_threshold,
        )

        self.vector_bucket_name: str = vector_bucket_name
        self.index_name: str = index_name
        self.distance: Distance = distance
        self.create_vector_bucket_flag: bool = create_vector_bucket

        # AWS credentials / config
        self.region_name: Optional[str] = region_name
        self.aws_access_key_id: Optional[str] = aws_access_key_id
        self.aws_secret_access_key: Optional[str] = aws_secret_access_key
        self.aws_session_token: Optional[str] = aws_session_token
        self.endpoint_url: Optional[str] = endpoint_url

        # Non-filterable metadata keys (declared at index creation, immutable)
        self.non_filterable_metadata_keys: List[str] = (
            non_filterable_metadata_keys
            if non_filterable_metadata_keys is not None
            else list(_DEFAULT_NON_FILTERABLE_KEYS)
        )

        # Embedder
        _embedder = embedder
        if _embedder is None:
            from agno.knowledge.embedder.openai import OpenAIEmbedder

            _embedder = OpenAIEmbedder()
            log_debug("Embedder not provided, using OpenAIEmbedder as default.")
        self.embedder: Embedder = _embedder
        self.dimensions: int = self.embedder.dimensions or 1536

        # Reranker
        self.reranker: Optional[Reranker] = reranker

        # Lazy-initialised boto3 client
        self._client = None

    # ------------------------------------------------------------------
    # Client
    # ------------------------------------------------------------------

    @property
    def client(self):
        """Lazily create and return the boto3 s3vectors client."""
        if self._client is None:
            log_debug("Creating boto3 s3vectors client")
            kwargs: Dict[str, Any] = {"service_name": "s3vectors"}
            if self.region_name:
                kwargs["region_name"] = self.region_name
            if self.aws_access_key_id:
                kwargs["aws_access_key_id"] = self.aws_access_key_id
            if self.aws_secret_access_key:
                kwargs["aws_secret_access_key"] = self.aws_secret_access_key
            if self.aws_session_token:
                kwargs["aws_session_token"] = self.aws_session_token
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            self._client = boto3.client(**kwargs)
        return self._client

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _s3_distance_metric(self) -> str:
        """Map agno Distance enum to S3 Vectors distanceMetric string."""
        if self.distance == Distance.cosine:
            return "cosine"
        elif self.distance == Distance.l2:
            return "euclidean"
        raise ValueError(f"Unsupported distance metric for S3 Vectors: {self.distance}")

    def _normalize_distance(self, distance_value: float) -> float:
        """Normalize a raw distance value to a similarity score in [0, 1]."""
        if self.distance == Distance.cosine:
            return normalize_cosine(distance_value)
        elif self.distance == Distance.l2:
            return normalize_l2(distance_value)
        return 0.0

    @staticmethod
    def _vector_key(doc_id: str, content_hash: str) -> str:
        """Generate a deterministic vector key from doc id and content hash."""
        return md5(f"{doc_id}_{content_hash}".encode()).hexdigest()

    def _build_metadata(
        self,
        document: Document,
        content_hash: str,
        filters: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build the metadata dict to store on an S3 vector.

        Filterable keys: name, content_id, content_hash, user filters.
        Non-filterable keys: text (document content), meta_data (JSON).
        """
        metadata: Dict[str, Any] = {}

        # Non-filterable: document content
        metadata["text"] = document.content

        # Non-filterable: serialised meta_data
        if document.meta_data:
            metadata["meta_data"] = json.dumps(document.meta_data, default=str)
        else:
            metadata["meta_data"] = "{}"

        # Filterable: standard fields
        if document.name:
            metadata["name"] = document.name
        if document.content_id:
            metadata["content_id"] = document.content_id
        metadata["content_hash"] = content_hash

        # Filterable: user-supplied filters
        if filters:
            metadata.update(filters)

        return metadata

    def _document_from_vector(self, vector: Dict[str, Any]) -> Document:
        """Reconstruct a Document from an S3 Vectors result dict."""
        metadata = vector.get("metadata", {})

        content = metadata.get("text", "")
        meta_data_json = metadata.get("meta_data", "{}")
        try:
            meta_data = json.loads(meta_data_json) if isinstance(meta_data_json, str) else {}
        except (json.JSONDecodeError, TypeError):
            meta_data = {}

        # Inject similarity score into meta_data if available
        distance_val = vector.get("distance")
        if distance_val is not None:
            similarity = self._normalize_distance(distance_val)
            meta_data["similarity_score"] = similarity

        return Document(
            id=vector.get("key"),
            name=metadata.get("name"),
            content=content,
            meta_data=meta_data,
            embedder=self.embedder,
            content_id=metadata.get("content_id"),
        )

    def _query_by_filter(
        self,
        metadata_filter: Dict[str, Any],
        top_k: int = _QUERY_TOP_K_MAX,
    ) -> List[Dict[str, Any]]:
        """Run a query_vectors call with a zero vector and metadata filter.

        This is used for existence checks and delete-by-metadata operations
        where we need to find vectors matching certain metadata criteria.
        """
        zero_vector = [0.0] * self.dimensions
        try:
            response = self.client.query_vectors(
                vectorBucketName=self.vector_bucket_name,
                indexName=self.index_name,
                queryVector={"float32": zero_vector},
                topK=top_k,
                filter=metadata_filter,
                returnMetadata=True,
                returnDistance=False,
            )
            return response.get("vectors", [])
        except Exception as e:
            log_warning(f"Error querying vectors with filter {metadata_filter}: {e}")
            return []

    def _delete_keys(self, keys: List[str]) -> bool:
        """Delete vectors by their keys, batching as needed."""
        if not keys:
            return True
        try:
            for i in range(0, len(keys), _DELETE_BATCH_SIZE):
                batch = keys[i : i + _DELETE_BATCH_SIZE]
                self.client.delete_vectors(
                    vectorBucketName=self.vector_bucket_name,
                    indexName=self.index_name,
                    keys=batch,
                )
            return True
        except Exception as e:
            log_warning(f"Error deleting vectors: {e}")
            return False

    def _find_and_delete_by_filter(self, metadata_filter: Dict[str, Any]) -> bool:
        """Find all vectors matching a metadata filter and delete them.

        Loops until no more matching vectors are found (handles > 100 matches).
        """
        deleted_any = False
        while True:
            results = self._query_by_filter(metadata_filter, top_k=_QUERY_TOP_K_MAX)
            if not results:
                break
            keys = [v["key"] for v in results if "key" in v]
            if not keys:
                break
            self._delete_keys(keys)
            deleted_any = True
            if len(results) < _QUERY_TOP_K_MAX:
                break
        return deleted_any

    @staticmethod
    def _filter_expr_to_s3(expr: FilterExpr) -> Dict[str, Any]:
        """Convert an agno FilterExpr tree to S3 Vectors filter syntax."""
        if isinstance(expr, EQ):
            return {expr.key: {"$eq": expr.value}}
        elif isinstance(expr, GT):
            return {expr.key: {"$gt": expr.value}}
        elif isinstance(expr, LT):
            return {expr.key: {"$lt": expr.value}}
        elif isinstance(expr, IN):
            return {expr.key: {"$in": expr.values}}
        elif isinstance(expr, AND):
            return {"$and": [S3Vectors._filter_expr_to_s3(e) for e in expr.expressions]}
        elif isinstance(expr, OR):
            return {"$or": [S3Vectors._filter_expr_to_s3(e) for e in expr.expressions]}
        elif isinstance(expr, NOT):
            inner = expr.expression
            # S3 Vectors doesn't have a generic $not; handle common cases
            if isinstance(inner, EQ):
                return {inner.key: {"$ne": inner.value}}
            elif isinstance(inner, IN):
                return {inner.key: {"$nin": inner.values}}
            else:
                log_warning(
                    "S3 Vectors does not support arbitrary NOT expressions. "
                    "Only NOT(EQ(...)) and NOT(IN(...)) are supported. Filter ignored."
                )
                return {}
        else:
            log_warning(f"Unsupported filter expression type: {type(expr)}. Filter ignored.")
            return {}

    def _resolve_search_filter(
        self,
        filters: Optional[Union[Dict[str, Any], List[FilterExpr]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve search filters to S3 Vectors filter dict."""
        if filters is None:
            return None
        if isinstance(filters, dict):
            return filters if filters else None
        if isinstance(filters, list):
            if len(filters) == 0:
                return None
            if len(filters) == 1:
                return self._filter_expr_to_s3(filters[0])
            return {"$and": [self._filter_expr_to_s3(f) for f in filters]}
        if isinstance(filters, FilterExpr):
            return self._filter_expr_to_s3(filters)
        return None

    # ------------------------------------------------------------------
    # VectorDb interface -- lifecycle
    # ------------------------------------------------------------------

    def _bucket_exists(self) -> bool:
        """Check if the vector bucket exists."""
        try:
            self.client.get_vector_bucket(vectorBucketName=self.vector_bucket_name)
            return True
        except self.client.exceptions.NotFoundException:
            return False
        except Exception:
            return False

    def _index_exists(self) -> bool:
        """Check if the vector index exists within the bucket."""
        try:
            self.client.get_index(
                vectorBucketName=self.vector_bucket_name,
                indexName=self.index_name,
            )
            return True
        except self.client.exceptions.NotFoundException:
            return False
        except Exception:
            return False

    def create(self) -> None:
        """Create the vector bucket and index if they do not already exist."""
        if self.create_vector_bucket_flag and not self._bucket_exists():
            log_debug(f"Creating vector bucket: {self.vector_bucket_name}")
            self.client.create_vector_bucket(vectorBucketName=self.vector_bucket_name)

        if not self._index_exists():
            log_debug(
                f"Creating index: {self.index_name} (dimension={self.dimensions}, metric={self._s3_distance_metric()})"
            )
            create_kwargs: Dict[str, Any] = {
                "vectorBucketName": self.vector_bucket_name,
                "indexName": self.index_name,
                "dimension": self.dimensions,
                "distanceMetric": self._s3_distance_metric(),
                "dataType": "float32",
            }
            if self.non_filterable_metadata_keys:
                create_kwargs["metadataConfiguration"] = {
                    "nonFilterableMetadataKeys": self.non_filterable_metadata_keys
                }
            self.client.create_index(**create_kwargs)

    async def async_create(self) -> None:
        """Create the vector bucket and index asynchronously."""
        await asyncio.to_thread(self.create)

    def exists(self) -> bool:
        """Check if both the vector bucket and index exist."""
        return self._bucket_exists() and self._index_exists()

    async def async_exists(self) -> bool:
        """Check existence asynchronously."""
        return await asyncio.to_thread(self.exists)

    def drop(self) -> None:
        """Delete the vector index (the bucket is left intact)."""
        if self._index_exists():
            log_debug(f"Deleting index: {self.index_name}")
            self.client.delete_index(
                vectorBucketName=self.vector_bucket_name,
                indexName=self.index_name,
            )

    async def async_drop(self) -> None:
        """Drop the index asynchronously."""
        await asyncio.to_thread(self.drop)

    # ------------------------------------------------------------------
    # VectorDb interface -- existence checks
    # ------------------------------------------------------------------

    def name_exists(self, name: str) -> bool:
        """Check if a document with the given name exists."""
        results = self._query_by_filter({"name": name}, top_k=1)
        return len(results) > 0

    async def async_name_exists(self, name: str) -> bool:  # type: ignore[override]
        """Check if a document with the given name exists asynchronously."""
        return await asyncio.to_thread(self.name_exists, name)

    def id_exists(self, id: str) -> bool:
        """Check if a vector with the given key exists."""
        try:
            response = self.client.get_vectors(
                vectorBucketName=self.vector_bucket_name,
                indexName=self.index_name,
                keys=[id],
                returnMetadata=False,
                returnData=False,
            )
            return len(response.get("vectors", [])) > 0
        except Exception as e:
            log_warning(f"Error checking if id {id} exists: {e}")
            return False

    def content_hash_exists(self, content_hash: str) -> bool:
        """Check if any vectors with the given content hash exist."""
        results = self._query_by_filter({"content_hash": content_hash}, top_k=1)
        return len(results) > 0

    # ------------------------------------------------------------------
    # VectorDb interface -- insert / upsert
    # ------------------------------------------------------------------

    def upsert_available(self) -> bool:
        return True

    def insert(
        self,
        content_hash: str,
        documents: List[Document],
        filters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert documents into the S3 vector index."""
        log_debug(f"Inserting {len(documents)} documents")
        vectors: List[Dict[str, Any]] = []

        for document in documents:
            document.embed(embedder=self.embedder)
            cleaned_content = document.content.replace("\x00", "\ufffd")
            base_id = document.id or md5(cleaned_content.encode()).hexdigest()
            key = self._vector_key(base_id, content_hash)

            metadata = self._build_metadata(document, content_hash, filters)

            vectors.append(
                {
                    "key": key,
                    "data": {"float32": document.embedding},
                    "metadata": metadata,
                }
            )

        # Batch put_vectors (max 500 per call)
        for i in range(0, len(vectors), _PUT_BATCH_SIZE):
            batch = vectors[i : i + _PUT_BATCH_SIZE]
            self.client.put_vectors(
                vectorBucketName=self.vector_bucket_name,
                indexName=self.index_name,
                vectors=batch,
            )

        log_debug(f"Inserted {len(vectors)} vectors")

    async def async_insert(
        self,
        content_hash: str,
        documents: List[Document],
        filters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Insert documents asynchronously."""
        await asyncio.to_thread(self.insert, content_hash, documents, filters)

    def upsert(
        self,
        content_hash: str,
        documents: List[Document],
        filters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Upsert documents -- deletes existing vectors for the content hash, then inserts.

        S3 Vectors' ``put_vectors`` natively overwrites vectors with the same key,
        but the content hash may map to a different set of chunks on update,
        so we delete old vectors first for consistency.
        """
        if self.content_hash_exists(content_hash):
            self._delete_by_content_hash(content_hash)
        self.insert(content_hash=content_hash, documents=documents, filters=filters)

    async def async_upsert(
        self,
        content_hash: str,
        documents: List[Document],
        filters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Upsert documents asynchronously."""
        await asyncio.to_thread(self.upsert, content_hash, documents, filters)

    # ------------------------------------------------------------------
    # VectorDb interface -- search
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[Union[Dict[str, Any], List[FilterExpr]]] = None,
    ) -> List[Document]:
        """Search for similar documents using vector similarity.

        Args:
            query: The text query to search for.
            limit: Maximum number of results (1-100). Defaults to 5.
            filters: Optional metadata filters (dict or list of FilterExpr).

        Returns:
            A list of matching Document objects, ordered by similarity.
        """
        query_embedding = self.embedder.get_embedding(query)
        if query_embedding is None:
            log_warning(f"Failed to get embedding for query: {query}")
            return []

        top_k = min(limit, _QUERY_TOP_K_MAX)
        s3_filter = self._resolve_search_filter(filters)

        query_kwargs: Dict[str, Any] = {
            "vectorBucketName": self.vector_bucket_name,
            "indexName": self.index_name,
            "queryVector": {"float32": query_embedding},
            "topK": top_k,
            "returnMetadata": True,
            "returnDistance": True,
        }
        if s3_filter:
            query_kwargs["filter"] = s3_filter

        response = self.client.query_vectors(**query_kwargs)
        raw_vectors = response.get("vectors", [])

        search_results: List[Document] = []
        for vec in raw_vectors:
            doc = self._document_from_vector(vec)

            # Apply similarity threshold if configured
            if self.similarity_threshold is not None:
                distance_val = vec.get("distance")
                if distance_val is not None:
                    similarity = self._normalize_distance(distance_val)
                    if similarity < self.similarity_threshold:
                        continue

            search_results.append(doc)

        if self.reranker:
            search_results = self.reranker.rerank(query=query, documents=search_results)

        log_info(f"Found {len(search_results)} documents")
        return search_results

    async def async_search(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[Union[Dict[str, Any], List[FilterExpr]]] = None,
    ) -> List[Document]:
        """Search asynchronously."""
        return await asyncio.to_thread(self.search, query, limit, filters)

    # ------------------------------------------------------------------
    # VectorDb interface -- delete
    # ------------------------------------------------------------------

    def delete(self) -> bool:
        """Delete all vectors in the index by dropping and recreating it."""
        try:
            if self._index_exists():
                self.drop()
                self.create()
            return True
        except Exception as e:
            log_warning(f"Error deleting all vectors: {e}")
            return False

    def delete_by_id(self, id: str) -> bool:
        """Delete a vector by its key."""
        return self._delete_keys([id])

    def delete_by_name(self, name: str) -> bool:
        """Delete all vectors with the given document name."""
        try:
            self._find_and_delete_by_filter({"name": name})
            return True
        except Exception as e:
            log_warning(f"Error deleting vectors with name {name}: {e}")
            return False

    def delete_by_metadata(self, metadata: Dict[str, Any]) -> bool:
        """Delete all vectors matching the given metadata key-value pairs."""
        try:
            s3_filter: Dict[str, Any]
            if len(metadata) == 1:
                s3_filter = metadata
            else:
                s3_filter = {"$and": [{k: v} for k, v in metadata.items()]}
            self._find_and_delete_by_filter(s3_filter)
            return True
        except Exception as e:
            log_warning(f"Error deleting vectors with metadata {metadata}: {e}")
            return False

    def delete_by_content_id(self, content_id: str) -> bool:
        """Delete all vectors with the given content_id."""
        try:
            self._find_and_delete_by_filter({"content_id": content_id})
            return True
        except Exception as e:
            log_warning(f"Error deleting vectors with content_id {content_id}: {e}")
            return False

    def _delete_by_content_hash(self, content_hash: str) -> bool:
        """Delete all vectors with the given content_hash."""
        try:
            self._find_and_delete_by_filter({"content_hash": content_hash})
            return True
        except Exception as e:
            log_warning(f"Error deleting vectors with content_hash {content_hash}: {e}")
            return False

    # ------------------------------------------------------------------
    # VectorDb interface -- metadata update
    # ------------------------------------------------------------------

    def update_metadata(self, content_id: str, metadata: Dict[str, Any]) -> None:
        """Update metadata for all vectors with the given content_id.

        S3 Vectors does not have a native metadata-update API, so this reads the
        matching vectors, merges new metadata, and re-puts them.
        """
        try:
            # Find vectors matching content_id
            results = self._query_by_filter({"content_id": content_id}, top_k=_QUERY_TOP_K_MAX)
            if not results:
                log_debug(f"No vectors found with content_id: {content_id}")
                return

            keys = [v["key"] for v in results if "key" in v]
            if not keys:
                return

            # Get full vector data including embeddings
            updated_vectors: List[Dict[str, Any]] = []
            for i in range(0, len(keys), _GET_BATCH_SIZE):
                batch_keys = keys[i : i + _GET_BATCH_SIZE]
                response = self.client.get_vectors(
                    vectorBucketName=self.vector_bucket_name,
                    indexName=self.index_name,
                    keys=batch_keys,
                    returnData=True,
                    returnMetadata=True,
                )
                for vec in response.get("vectors", []):
                    existing_metadata = vec.get("metadata", {})
                    existing_metadata.update(metadata)
                    updated_vectors.append(
                        {
                            "key": vec["key"],
                            "data": vec["data"],
                            "metadata": existing_metadata,
                        }
                    )

            # Re-put with updated metadata
            for i in range(0, len(updated_vectors), _PUT_BATCH_SIZE):
                batch = updated_vectors[i : i + _PUT_BATCH_SIZE]
                self.client.put_vectors(
                    vectorBucketName=self.vector_bucket_name,
                    indexName=self.index_name,
                    vectors=batch,
                )

            log_debug(f"Updated metadata for {len(updated_vectors)} vectors with content_id: {content_id}")

        except Exception as e:
            log_warning(f"Error updating metadata for content_id '{content_id}': {e}")
            raise

    # ------------------------------------------------------------------
    # VectorDb interface -- misc
    # ------------------------------------------------------------------

    def optimize(self) -> None:
        """S3 Vectors is fully managed; no manual optimisation needed."""
        pass

    def get_count(self) -> int:
        """Get the approximate number of vectors in the index.

        Uses list_vectors to count all keys. May be slow for very large indexes.
        """
        count = 0
        try:
            paginator = self.client.get_paginator("list_vectors")
            for page in paginator.paginate(
                vectorBucketName=self.vector_bucket_name,
                indexName=self.index_name,
            ):
                count += len(page.get("vectors", []))
        except Exception as e:
            log_warning(f"Error getting vector count: {e}")
        return count

    def get_supported_search_types(self) -> List[str]:
        """S3 Vectors supports vector similarity search only."""
        return [SearchType.vector]

    def drop_vector_bucket(self) -> None:
        """Delete the entire vector bucket.

        The bucket must be empty (all indexes deleted) before it can be removed.
        """
        if self._bucket_exists():
            log_debug(f"Deleting vector bucket: {self.vector_bucket_name}")
            self.client.delete_vector_bucket(vectorBucketName=self.vector_bucket_name)
