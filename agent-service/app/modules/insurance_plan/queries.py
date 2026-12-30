"""方案读取始终按当前用户过滤。"""
from sqlalchemy import select

from app.modules.insurance_plan.models import InsurancePlan, InsurancePlanItem
from app.modules.product.models import Product


async def list_owned_plans(session, user_id: int, limit: int = 20):
    rows = await session.scalars(select(InsurancePlan).where(InsurancePlan.user_id == user_id)
                                 .order_by(InsurancePlan.created_at.desc()).limit(limit))
    return [{"id": str(p.id), "name": p.plan_name, "profile": p.insured_profile,
             "status": p.status} for p in rows.all()]


async def get_owned_plan(session, user_id: int, plan_id):
    plan = await session.scalar(select(InsurancePlan).where(
        InsurancePlan.id == plan_id, InsurancePlan.user_id == user_id))
    if not plan:
        return None
    rows = await session.execute(select(InsurancePlanItem, Product).join(
        Product, Product.id == InsurancePlanItem.product_id
    ).where(InsurancePlanItem.plan_id == plan.id).order_by(InsurancePlanItem.priority))
    return {"id": str(plan.id), "name": plan.plan_name, "summary": plan.summary,
            "profile": plan.insured_profile, "status": plan.status,
            "annual_premium_budget": str(plan.annual_premium_budget) if plan.annual_premium_budget is not None else None,
            "items": [
                {"id": str(item.id), "plan_id": str(plan.id), "product_id": p.id,
                 "name": p.name, "category": p.category, "status": item.status,
                 "recommendation_reason": item.recommendation_reason,
                 "annual_premium_budget": str(item.annual_premium_budget) if item.annual_premium_budget is not None else None,
                 "min_premium": str(p.min_premium) if p.min_premium is not None else None}
                for item, p in rows.all()]}
