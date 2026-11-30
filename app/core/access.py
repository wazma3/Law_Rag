"""行级权限：角色 -> 可见的 access_level 集合。

access_level 是「文档密级」，role 是「访问者身份」，两者用等级比较：
    public(0) < intern(1) < partner(2)

可见规则：访问者能看到等级 <= 自己等级的全部文档。
    public  -> [public]
    intern  -> [public, intern]
    partner -> [public, intern, partner]

等级从 config.ini 的 [access] 段读取（未配置的域默认 public），
角色名单从同一段读取；未知角色一律降级为 public（fail-closed）。
"""
from __future__ import annotations

from app.core.config import settings


def normalize_role(role: str | None) -> str:
    """把外部传入的 role 收敛到白名单内；非法值降级为 public。"""
    candidate = (role or "").strip().lower()
    return candidate if candidate in settings.ACCESS_ROLES else "public"


def visible_levels(role: str | None) -> list[str]:
    """返回该角色可见的 access_level 列表（按等级升序）。"""
    rank = settings.ACCESS_ROLES[normalize_role(role)]
    return [level for level, level_rank in settings.ACCESS_ROLES.items() if level_rank <= rank]
