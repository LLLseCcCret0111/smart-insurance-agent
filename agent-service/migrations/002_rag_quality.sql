-- 在 001_agent_upgrade.sql 之后执行。旧构建保留空值，重新入库后补齐。
BEGIN;
ALTER TABLE rag_builds ADD COLUMN IF NOT EXISTS source_sha256 varchar(64);
ALTER TABLE rag_builds ADD COLUMN IF NOT EXISTS document_name varchar(300);
ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS clause_number varchar(40);
ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS source_page integer;
CREATE INDEX IF NOT EXISTS ix_parent_chunks_exact_clause
    ON parent_chunks(product_id, build_id, clause_number);
COMMIT;

