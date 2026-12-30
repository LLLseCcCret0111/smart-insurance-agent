from uuid import UUID
from hashlib import sha256
import json
from decimal import Decimal, InvalidOperation
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from app.modules.insurance_plan.models import PlanOperation
from app.modules.product.models import Product

from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.insurance_plan.repository import InsuranceRepository
from app.modules.insurance_plan.schemas import InsurancePlanCreate


class PlanOperationConflict(ValueError):
    """同一确认编号对应了不同的方案内容。"""


class InsurancePlanService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.repository = InsuranceRepository(session)

    async def create_plan(
        self,
        user_id: int,
        data: InsurancePlanCreate,
        operation_id: UUID,
    ) -> UUID:
        try:
            payload = json.dumps(data.model_dump(mode="json"), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            digest = sha256(payload.encode()).hexdigest()
            key = str(operation_id)
            stmt = insert(PlanOperation).values(user_id=user_id, operation_id=key, payload_hash=digest)
            claimed = await self.session.scalar(stmt.on_conflict_do_nothing().returning(PlanOperation.operation_id))
            if not claimed:
                existing = await self.session.get(PlanOperation, (user_id, key))
                if not existing or existing.payload_hash != digest or not existing.plan_id:
                    raise PlanOperationConflict("确认编号对应的方案内容不一致，请重新生成方案")
                await self.session.commit()
                return existing.plan_id
            ids = [item.product_id for item in data.items]
            if len(ids) != len(set(ids)):
                raise ValueError("方案包含重复产品")
            products = (await self.session.scalars(
                select(Product).where(Product.id.in_(ids), Product.status == "active")
            )).all()
            by_id = {p.id: p for p in products}
            if len(by_id) != len(ids):
                raise ValueError("方案包含不存在或已下架的产品")
            # 当前系统没有可信的个人保费计算服务，禁止把模型估算写成已核实保费。
            if any(item.annual_premium_budget is not None for item in data.items):
                raise ValueError("缺少可靠报价来源，不能保存保费金额")
            try:
                budget = Decimal(str(data.insured_profile["annual_budget"]))
            except (KeyError, InvalidOperation, ValueError):
                raise ValueError("方案缺少有效预算") from None
            if not budget.is_finite() or budget < 0 or any(p.min_premium is None for p in products):
                raise ValueError("预算或产品最低保费无效")
            if sum((p.min_premium for p in products), Decimal("0")) > budget:
                raise ValueError("产品最低保费合计超过预算")
            normalized = data.model_copy(deep=True)
            for item in normalized.items:
                product = by_id[item.product_id]
                item.product_name, item.category = product.name, product.category
            plan = await self.repository.create(
                user_id=user_id,
                data=normalized,
            )
            operation = await self.session.get(PlanOperation, (user_id, key))
            operation.plan_id = plan.id
            await self.session.commit()
            return plan.id
        except Exception:
            await self.session.rollback()
            raise
