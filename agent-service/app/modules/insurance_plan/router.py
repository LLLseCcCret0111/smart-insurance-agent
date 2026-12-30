"""已认证用户的保险方案接口。"""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.infra.auth import get_current_user_id
from app.infra.database import get_session
from app.modules.insurance_plan.queries import get_owned_plan, list_owned_plans
from app.modules.insurance_plan.schemas import InsurancePlanCreate
from app.modules.insurance_plan.service import InsurancePlanService, PlanOperationConflict

router = APIRouter(prefix="/api/v1/insurance-plans", tags=["保险方案"])
CurrentUser = Annotated[int, Depends(get_current_user_id)]
Session = Annotated[AsyncSession, Depends(get_session)]


class SavedPlan(BaseModel):
    id: UUID


@router.post("", response_model=SavedPlan)
async def save_plan(data: InsurancePlanCreate, user_id: CurrentUser, session: Session,
                    operation_id: Annotated[UUID, Header(alias="Idempotency-Key")]):
    """同一用户使用同一幂等键和相同内容重复提交时返回原方案。"""
    try:
        plan_id = await InsurancePlanService(session).create_plan(user_id, data, operation_id)
    except PlanOperationConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return SavedPlan(id=plan_id)


@router.get("")
async def list_plans(user_id: CurrentUser, session: Session):
    return await list_owned_plans(session, user_id)


@router.get("/{plan_id}")
async def read_plan(plan_id: UUID, user_id: CurrentUser, session: Session):
    plan = await get_owned_plan(session, user_id, plan_id)
    if not plan:
        raise HTTPException(404, "方案不存在或无权访问")
    return plan
