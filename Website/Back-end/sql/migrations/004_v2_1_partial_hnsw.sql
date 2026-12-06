-- Migration 004: Add partial HNSW cosine index restricted to active templates (is_active = TRUE).
-- Ensures high-speed 1:N search on V2.1 while keeping inactive V1 rows preserved for MLOps rollback.

CREATE INDEX IF NOT EXISTS ix_face_templates_embedding_hnsw_active
  ON face_templates
  USING hnsw (embedding_vec vector_cosine_ops)
  WITH (m = 16, ef_construction = 64)
  WHERE is_active = TRUE AND embedding_vec IS NOT NULL;
