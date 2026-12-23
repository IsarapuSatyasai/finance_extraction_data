
"""Build the dynamic user prompt for financial metric extraction."""


def get_user_prompt(metrics: list) -> str:
    """Format metric details for the RAG extraction prompt."""
    if not metrics:
        return ""

    prompt_sections = []

    for metric in metrics:
        worksheet = metric.get("worksheet") or ""
        variable = metric.get("variable") or ""
        description = metric.get("description") or ""
        formula = metric.get("formula") or ""

        section = [
            f"Worksheet: {worksheet}",
            f"Variable: {variable}",
        ]

        if description:
            section.append(f"Description: {description}")

        if formula:
            section.append(f"Formula: {formula}")

        prompt_sections.append("\n".join(section))

    return "\n\n".join(prompt_sections)
