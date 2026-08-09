"""tree-sitter grammar loader with graceful fallback."""
import logging

logger = logging.getLogger(__name__)
_cache: dict[str, object] = {}


def load_grammar(language: str):
    """Load a tree-sitter Language object, returning None on failure."""
    if language in _cache:
        return _cache[language]
    try:
        lang_obj = _try_load(language)
        _cache[language] = lang_obj
        return lang_obj
    except Exception as exc:
        logger.debug("Grammar not available for %s: %s", language, exc)
        _cache[language] = None
        return None


def _try_load(language: str):
    # Try tree-sitter-language-pack first (covers ~165 languages)
    try:
        import tree_sitter_language_pack as lp
        return lp.get_language(language)
    except (ImportError, KeyError):
        pass
    # Fall back to dedicated grammar packages
    try:
        mod = __import__(f"tree_sitter_{language}", fromlist=["language"])
        from tree_sitter import Language
        return Language(mod.language())
    except ImportError:
        return None