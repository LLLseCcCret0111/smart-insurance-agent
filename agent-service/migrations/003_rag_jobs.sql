BEGIN;
CREATE TABLE IF NOT EXISTS rag_jobs (
    id varchar(36) PRIMARY KEY,
    product_id bigint NOT NULL,
    status varchar(20) NOT NULL CHECK (status IN ('queued','running','succeeded','failed')),
    stage varchar(40) NOT NULL,
    progress integer NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 100),
    attempts integer NOT NULL DEFAULT 0,
    build_id varchar(36),
    error_code varchar(80),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_rag_jobs_product_id ON rag_jobs(product_id);
CREATE UNIQUE INDEX IF NOT EXISTS uq_rag_jobs_active_product
    ON rag_jobs(product_id) WHERE status IN ('queued','running');
COMMIT;
