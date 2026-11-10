from __future__ import annotations

from typing import Any, Sequence

import boto3

from rag.core.errors import ConfigError
from rag.core.interfaces import VectorStore
from rag.core.models import SearchHit, VectorRecord
from rag.core.settings import Settings


class S3VectorsStore(VectorStore):
    """Amazon S3 Vectors. La API devuelve DISTANCIA (menor = más cercano): se normaliza a score."""

    name = "s3vectors"
    BATCH = 500

    def __init__(self, vector_bucket: str, region: str | None = None):
        super().__init__()
        self.vector_bucket = vector_bucket
        self._metric = "cosine"
        self._c = boto3.client("s3vectors", region_name=region)

    @classmethod
    def from_settings(cls, settings: Settings, secrets=None) -> "S3VectorsStore":
        return cls(settings.require("S3VECTORS_BUCKET"), settings.get("AWS_REGION"))

    def ensure_index(self, dimensions: int, metric: str = "cosine") -> None:
        if metric not in ("cosine", "euclidean"):
            raise ConfigError("S3 Vectors solo soporta cosine o euclidean")
        self._metric = metric
        try:
            info = self._c.get_index(vectorBucketName=self.vector_bucket, indexName=self.index_name)
            existing = info["index"]["dimension"]
            if existing != dimensions:
                raise ConfigError(
                    f"El índice '{self.index_name}' tiene {existing} dimensiones; se esperaban {dimensions}")
        except self._c.exceptions.NotFoundException:
            self._c.create_index(
                vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
                dataType="float32",
                dimension=dimensions,
                distanceMetric=metric,
                metadataConfiguration={"nonFilterableMetadataKeys": ["text"]},
            )

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        for i in range(0, len(records), self.BATCH):
            batch = records[i:i + self.BATCH]
            self._c.put_vectors(
                vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
                vectors=[{"key": r.id, "data": {"float32": r.values}, "metadata": r.metadata}
                         for r in batch],
            )

    def query(self, vector: Sequence[float], top_k: int,
              filter: dict[str, Any] | None = None) -> list[SearchHit]:
        kwargs: dict[str, Any] = dict(
            vectorBucketName=self.vector_bucket, indexName=self.index_name,
            queryVector={"float32": list(vector)}, topK=top_k,
            returnMetadata=True, returnDistance=True,
        )
        if filter:
            kwargs["filter"] = filter
        resp = self._c.query_vectors(**kwargs)
        hits = []
        for v in resp.get("vectors", []):
            dist = float(v.get("distance", 0.0))
            score = 1.0 - dist if self._metric == "cosine" else -dist
            hits.append(SearchHit(v["key"], score, v.get("metadata") or {}))
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def delete(self, ids: Sequence[str]) -> None:
        ids = list(ids)
        for i in range(0, len(ids), self.BATCH):
            self._c.delete_vectors(vectorBucketName=self.vector_bucket, indexName=self.index_name,
                                   keys=ids[i:i + self.BATCH])
