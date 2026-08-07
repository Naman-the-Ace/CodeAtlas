"""Precise language specs for 18 hand-tuned tree-sitter grammars."""
from dataclasses import dataclass


@dataclass
class LangSpec:
    name: str
    node_types: set[str]        # AST node types that become chunk boundaries
    docstring_types: set[str]   # nodes that hold docstrings
    import_types: set[str]      # nodes that express imports


PRECISE_LANGS: dict[str, LangSpec] = {
    "python": LangSpec(
        name="python",
        node_types={"function_definition", "class_definition", "decorated_definition"},
        docstring_types={"expression_statement"},
        import_types={"import_statement", "import_from_statement"},
    ),
    "javascript": LangSpec(
        name="javascript",
        node_types={"function_declaration", "arrow_function", "class_declaration", "method_definition"},
        docstring_types={"comment"},
        import_types={"import_statement", "import_declaration"},
    ),
    "typescript": LangSpec(
        name="typescript",
        node_types={"function_declaration", "arrow_function", "class_declaration", "method_definition", "interface_declaration"},
        docstring_types={"comment"},
        import_types={"import_statement", "import_declaration"},
    ),
    "go": LangSpec(
        name="go",
        node_types={"function_declaration", "method_declaration", "type_declaration"},
        docstring_types={"comment"},
        import_types={"import_declaration"},
    ),
    "rust": LangSpec(
        name="rust",
        node_types={"function_item", "impl_item", "struct_item", "enum_item", "trait_item"},
        docstring_types={"line_comment", "block_comment"},
        import_types={"use_declaration"},
    ),
    "java": LangSpec(
        name="java",
        node_types={"method_declaration", "class_declaration", "interface_declaration"},
        docstring_types={"block_comment"},
        import_types={"import_declaration"},
    ),
}