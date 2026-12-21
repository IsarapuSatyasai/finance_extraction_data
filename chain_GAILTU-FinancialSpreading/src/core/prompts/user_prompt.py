"""Build metric instructions directly from CreditLens template fields."""


def get_user_prompt(metrics: list) -> str:
    lines = []
    active_worksheet = None

    for item in metrics:
        worksheet = item.get("worksheet") or ""
        if worksheet != active_worksheet:
            active_worksheet = worksheet
            lines.append(f"Worksheet: {worksheet}")

        lines.append(f"Variable: {item.get('variable') or ''}")
        for field, label in (
            ("description", "Description"),
            ("formula", "Formula"),
            ("remarks", "Remarks"),
        ):
            value = item.get(field)
            if value is not None and str(value).strip():
                lines.append(f"{label}: {str(value).strip()}")

        lines.append("")

    return "\n".join(lines).strip()
