"""角色 -> 可见密级：等级映射与 fail-closed 行为。"""
from app.core.access import normalize_role, visible_levels


def test_visible_levels_ladder():
    assert visible_levels("public") == ["public"]
    assert visible_levels("intern") == ["public", "intern"]
    assert visible_levels("partner") == ["public", "intern", "partner"]


def test_role_is_normalized_before_lookup():
    assert normalize_role("  PARTNER ") == "partner"
    assert visible_levels("  PARTNER ") == ["public", "intern", "partner"]


def test_unknown_or_empty_role_falls_back_to_public():
    # fail-closed：宁可见得少，不可越权
    for role in ("root", "admin", "", None):
        assert normalize_role(role) == "public"
        assert visible_levels(role) == ["public"]
