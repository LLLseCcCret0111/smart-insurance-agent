-- 在备份后由数据库管理员对目标数据库执行。旧向量集合及旧父块保留。
BEGIN;
ALTER TABLE parent_chunks ADD COLUMN IF NOT EXISTS build_id varchar(36);
CREATE INDEX IF NOT EXISTS ix_parent_chunks_build_id ON parent_chunks(build_id);
CREATE TABLE IF NOT EXISTS rag_builds (
    id varchar(36) PRIMARY KEY,
    product_id bigint NOT NULL,
    status varchar(20) NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_rag_builds_product_id ON rag_builds(product_id);
CREATE TABLE IF NOT EXISTS rag_publications (
    product_id bigint PRIMARY KEY,
    build_id varchar(36) NOT NULL REFERENCES rag_builds(id)
);
CREATE TABLE IF NOT EXISTS plan_operations (
    user_id bigint NOT NULL,
    operation_id varchar(36) NOT NULL,
    payload_hash varchar(64) NOT NULL,
    plan_id uuid REFERENCES insurance_plans(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, operation_id)
);
COMMIT;

