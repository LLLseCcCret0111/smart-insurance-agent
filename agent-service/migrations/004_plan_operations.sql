-- 保存方案所需的幂等记录。可重复执行。
CREATE TABLE IF NOT EXISTS plan_operations (
    user_id bigint NOT NULL,
    operation_id varchar(36) NOT NULL,
    payload_hash varchar(64) NOT NULL,
    plan_id uuid REFERENCES insurance_plans(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, operation_id)
);
