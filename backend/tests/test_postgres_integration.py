"""Destructive PostgreSQL integration test; requires a dedicated *_test database."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

BACKEND = Path(__file__).resolve().parents[1]
POSTGRES_URL = os.getenv("POSTGRES_TEST_URL", "")


@unittest.skipUnless(
    POSTGRES_URL, "set POSTGRES_TEST_URL to a disposable PostgreSQL + pgvector test database"
)
class PostgresMigrationAndVectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parsed = make_url(POSTGRES_URL)
        if not parsed.database or "test" not in parsed.database.lower():
            raise RuntimeError(
                "Refusing destructive migration test: test database name must contain 'test'"
            )
        cls.engine = create_engine(POSTGRES_URL, pool_pre_ping=True)
        # This suite intentionally resets the public schema to prove an empty-database upgrade.
        with cls.engine.begin() as connection:
            connection.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
            connection.execute(text("CREATE SCHEMA public"))
        env = {**os.environ, "DATABASE_URL": POSTGRES_URL}
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=BACKEND,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "engine"):
            cls.engine.dispose()

    def test_migration_indexes_and_pgvector_cosine_query(self):
        with self.engine.begin() as connection:
            indexes = connection.execute(
                text("SELECT indexname, indexdef FROM pg_indexes WHERE schemaname='public'")
            ).all()
            definitions = {name: definition.lower() for name, definition in indexes}
            self.assertEqual(sum(name == "job_embeddings_model_idx" for name, _ in indexes), 1)
            self.assertIn("using hnsw", definitions["job_embeddings_cosine_hnsw_idx"])
            self.assertIn("vector_cosine_ops", definitions["job_embeddings_cosine_hnsw_idx"])
            self.assertIn("using gin", definitions["jobs_search_fts_idx"])
            self.assertIn("to_tsvector", definitions["jobs_search_fts_idx"])
            self.assertIn("model_name, model_revision", definitions["job_embeddings_model_idx"])
            self.assertEqual(
                connection.execute(
                    text("SELECT extname FROM pg_extension WHERE extname='vector'")
                ).scalar_one(),
                "vector",
            )

            now = datetime.now(timezone.utc)
            jobs = ["pgvector-test-a", "pgvector-test-b"]
            for job_id, title in zip(jobs, ["Near vector", "Far vector"]):
                connection.execute(
                    text("""
                        INSERT INTO jobs (id,title,company,location,work_mode,employment_type,experience,
                          description,search_document,source_url,last_updated_at,source_name,content_hash,
                          is_active,created_at)
                        VALUES (:id,:title,'Integration Test','Test City','Remote','Full-time','Unspecified',
                          'Vector test','Vector test','https://example.invalid/test',:now,'test-source',:hash,true,:now)
                    """),
                    {"id": job_id, "title": title, "now": now, "hash": job_id},
                )
            vector_a = [1.0] + [0.0] * 383
            vector_b = [0.0, 1.0] + [0.0] * 382
            for job_id, vector in zip(jobs, [vector_a, vector_b]):
                connection.execute(
                    text("""
                        INSERT INTO job_embeddings (job_id,model_name,model_revision,vector_dimension,
                          content_hash,embedding,created_at)
                        VALUES (:id,'test-model','test-revision',384,:hash,CAST(:vector AS vector),:now)
                    """),
                    {"id": job_id, "hash": job_id, "vector": str(vector), "now": now},
                )
            nearest = connection.execute(
                text("""
                    SELECT job_id, embedding <=> CAST(:query AS vector) AS distance
                    FROM job_embeddings WHERE job_id IN ('pgvector-test-a','pgvector-test-b')
                    ORDER BY embedding <=> CAST(:query AS vector) LIMIT 1
                """),
                {"query": str(vector_a)},
            ).one()
            self.assertEqual(nearest.job_id, "pgvector-test-a")
            self.assertAlmostEqual(nearest.distance, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
