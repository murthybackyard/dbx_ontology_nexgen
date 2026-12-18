class SemanticError(Exception):
    """The request cannot be expressed safely against the ontology.

    Messages are written to be fed back to the LLM, so they say how to fix the problem.
    """


class ValidationFailed(SemanticError):
    """SHACL or semantic lint rejected an ontology change."""
