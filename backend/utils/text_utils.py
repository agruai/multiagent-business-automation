"""
Text utility helpers shared across services
"""
import re


def sanitize_template_name(name: str) -> str:
    """Sanitize a template name for safe use as a filename or graph node identifier"""
    safe_name = name.strip().lower()
    safe_name = re.sub(r"[^a-z0-9._-]+", "_", safe_name)
    safe_name = safe_name.strip("_")
    return safe_name or "template"
