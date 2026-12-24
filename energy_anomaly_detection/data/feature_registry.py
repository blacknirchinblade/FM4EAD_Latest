"""
Dynamic Feature and Prompt Technique Registry
==============================================

Provides dynamic discovery and selection of:
1. Feature categories - from PromptBuilder.CATEGORY_TEMPLATES
2. Prompt techniques - from PromptBuilder template attributes

This enables runtime configuration without hardcoding options,
making it easy to add new features/techniques by simply updating PromptBuilder.

Usage:
    from energy_anomaly_detection.data.feature_registry import FeatureRegistry, PromptRegistry
    
    # Get available features
    features = FeatureRegistry.get_available_categories()
    
    # Parse user selection
    selected = FeatureRegistry.parse_feature_selection("building_characteristics,temporal")
    selected = FeatureRegistry.parse_feature_selection("all")
    selected = FeatureRegistry.parse_feature_selection("none")
    
    # Get available prompt techniques
    techniques = PromptRegistry.get_available_techniques()
"""
__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"


from typing import List, Dict, Optional, Set, Any
import logging


class FeatureRegistry:
    """
    Dynamic feature category registry.
    
    Discovers available feature categories from PromptBuilder.CATEGORY_TEMPLATES
    and provides utilities for parsing user selections.
    """
    
    # Cache for discovered categories
    _category_cache: Optional[Dict[str, str]] = None
    _logger = logging.getLogger(__name__)
    
    # Special keywords for feature selection
    KEYWORD_ALL = 'all'
    KEYWORD_NONE = 'none'
    
    @classmethod
    def _get_prompt_builder(cls):
        """Lazy import to avoid circular dependencies"""
        from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
        return PromptBuilder()
    
    @classmethod
    def get_available_categories(cls, force_refresh: bool = False) -> Dict[str, str]:
        """
        Get all available feature categories with descriptions.
        
        Returns:
            Dict mapping category_name -> description
        """
        if cls._category_cache is not None and not force_refresh:
            return cls._category_cache
        
        builder = cls._get_prompt_builder()
        
        # Extract categories from category_templates (instance variable)
        categories = {}
        
        # Try new format first (instance variable from YAML)
        if hasattr(builder, 'category_templates') and builder.category_templates:
            for name, template in builder.category_templates.items():
                if isinstance(template, str):
                    # Extract first line as description
                    lines = template.strip().split('\n')
                    desc = lines[0].replace(':', '').strip() if lines else name
                    categories[name] = desc
                elif isinstance(template, dict):
                    desc = template.get('description', name)
                    categories[name] = desc
        
        # Fallback to old CATEGORY_TEMPLATES format
        if not categories and hasattr(builder, 'CATEGORY_TEMPLATES'):
            for name, template in builder.CATEGORY_TEMPLATES.items():
                lines = template.strip().split('\n')
                desc = lines[0].replace(':', '').strip() if lines else name
                categories[name] = desc
        
        # Default categories if nothing found
        if not categories:
            categories = {
                'building_characteristics': 'Building Characteristics',
                'temporal': 'Temporal Context',
                'environmental': 'Environmental Conditions',
                'engineered': 'Grouped Target Encoding Features',
            }
        
        cls._category_cache = categories
        return categories
    
    @classmethod
    def get_category_names(cls) -> List[str]:
        """Get list of available category names"""
        return list(cls.get_available_categories().keys())
    
    @classmethod
    def get_category_template(cls, category_name: str) -> Optional[str]:
        """Get the template for a specific category"""
        builder = cls._get_prompt_builder()
        
        # Try new format first
        if hasattr(builder, 'category_templates') and builder.category_templates:
            return builder.category_templates.get(category_name)
        
        # Fallback to old format
        if hasattr(builder, 'CATEGORY_TEMPLATES'):
            return builder.CATEGORY_TEMPLATES.get(category_name)
        
        return None
    
    @classmethod
    def parse_feature_selection(cls, selection: str) -> List[str]:
        """
        Parse user feature selection string into list of categories.
        
        Args:
            selection: Comma-separated list of categories, 'all', or 'none'
        
        Returns:
            List of validated category names
        
        Examples:
            parse_feature_selection("all") -> ['building_characteristics', 'temporal', ...]
            parse_feature_selection("none") -> []
            parse_feature_selection("building_characteristics,temporal") -> ['building_characteristics', 'temporal']
        """
        selection = selection.strip().lower()
        
        if selection == cls.KEYWORD_ALL:
            return cls.get_category_names()
        
        if selection == cls.KEYWORD_NONE:
            return []
        
        # Parse comma-separated list
        requested = [s.strip() for s in selection.split(',') if s.strip()]
        available = set(cls.get_category_names())
        
        # Validate and filter
        validated = []
        for req in requested:
            if req in available:
                validated.append(req)
            else:
                cls._logger.warning(f"Unknown feature category '{req}'. Available: {list(available)}")
        
        return validated
    
    @classmethod
    def validate_selection(cls, selection: List[str]) -> tuple[bool, List[str]]:
        """
        Validate a list of category selections.
        
        Returns:
            Tuple of (is_valid, list_of_invalid_categories)
        """
        available = set(cls.get_category_names())
        invalid = [s for s in selection if s not in available]
        return (len(invalid) == 0, invalid)
    
    @classmethod
    def get_help_text(cls) -> str:
        """Generate help text for CLI arguments"""
        categories = cls.get_available_categories()
        
        lines = [
            "Available feature categories:",
            f"  {cls.KEYWORD_ALL}: Use all available features",
            f"  {cls.KEYWORD_NONE}: Use no additional features (baseline)",
            ""
        ]
        
        for name, desc in categories.items():
            lines.append(f"  {name}: {desc}")
        
        lines.append("")
        lines.append("Examples:")
        lines.append("  --features none")
        lines.append("  --features all")
        lines.append("  --features building_characteristics,temporal")
        
        return "\n".join(lines)
    
    @classmethod
    def format_for_display(cls) -> str:
        """Format categories for pretty display"""
        categories = cls.get_available_categories()
        
        lines = ["┌─ Available Feature Categories ─────────────────────────────┐"]
        for name, desc in categories.items():
            lines.append(f"│  • {name:<25} - {desc:<25} │")
        lines.append("├─────────────────────────────────────────────────────────────┤")
        lines.append("│  Special keywords: 'all', 'none'                           │")
        lines.append("└─────────────────────────────────────────────────────────────┘")
        
        return "\n".join(lines)


class PromptRegistry:
    """
    Dynamic prompt technique registry.
    
    Discovers available prompt techniques from PromptBuilder template attributes.
    """
    
    # Known technique patterns to look for in PromptBuilder
    _TECHNIQUE_PATTERNS = {
        'base': 'BASE_PROMPT_TEMPLATE',
        'chain_of_thought': 'CHAIN_OF_THOUGHT_TEMPLATE',
        'reasoning': 'REASONING_TEMPLATE',
    }
    
    # Additional techniques that don't have direct template attributes
    _ADDITIONAL_TECHNIQUES = {
        'multimodal': 'Multimodal prompt with visual pattern descriptions',
        'few_shot': 'Few-shot prompt with curated examples (use --num-few-shot)',
    }
    
    # Cache
    _technique_cache: Optional[Dict[str, str]] = None
    _logger = logging.getLogger(__name__)
    
    @classmethod
    def _get_prompt_builder(cls):
        """Lazy import to avoid circular dependencies"""
        from energy_anomaly_detection.prompts.prompt_builder import PromptBuilder
        return PromptBuilder()
    
    @classmethod
    def get_available_techniques(cls, force_refresh: bool = False) -> Dict[str, str]:
        """
        Get all available prompt techniques with descriptions.
        
        Returns:
            Dict mapping technique_name -> description
        """
        if cls._technique_cache is not None and not force_refresh:
            return cls._technique_cache
        
        builder = cls._get_prompt_builder()
        
        techniques = {}
        
        # Check for known patterns
        for technique_name, attr_name in cls._TECHNIQUE_PATTERNS.items():
            if hasattr(builder, attr_name):
                template = getattr(builder, attr_name, '')
                # Extract description from first few lines
                if template:
                    lines = template.strip().split('\n')[:3]
                    desc = ' '.join(line.strip() for line in lines if line.strip() and not line.strip().startswith('{'))
                    desc = desc[:80] + '...' if len(desc) > 80 else desc
                    techniques[technique_name] = desc or f"{technique_name} prompt technique"
        
        # Also look for any other *_TEMPLATE attributes
        for attr_name in dir(builder):
            if attr_name.endswith('_TEMPLATE') and attr_name not in cls._TECHNIQUE_PATTERNS.values():
                # Convert SOME_NAME_TEMPLATE to some_name
                technique_name = attr_name.replace('_TEMPLATE', '').lower()
                if technique_name not in techniques:
                    template = getattr(builder, attr_name, '')
                    if template and isinstance(template, str):
                        techniques[technique_name] = f"Auto-discovered: {technique_name}"
        
        # Add additional known techniques
        for tech_name, tech_desc in cls._ADDITIONAL_TECHNIQUES.items():
            if tech_name not in techniques:
                techniques[tech_name] = tech_desc
        
        cls._technique_cache = techniques
        return techniques
    
    @classmethod
    def get_technique_names(cls) -> List[str]:
        """Get list of available technique names"""
        return list(cls.get_available_techniques().keys())
    
    @classmethod
    def validate_technique(cls, technique: str) -> bool:
        """Check if a technique name is valid"""
        return technique in cls.get_technique_names()
    
    @classmethod
    def get_default_technique(cls) -> str:
        """Get the default technique (base)"""
        techniques = cls.get_technique_names()
        if 'base' in techniques:
            return 'base'
        return techniques[0] if techniques else 'base'
    
    @classmethod
    def get_help_text(cls) -> str:
        """Generate help text for CLI arguments"""
        techniques = cls.get_available_techniques()
        
        lines = ["Available prompt techniques:"]
        
        for name, desc in techniques.items():
            lines.append(f"  {name}: {desc}")
        
        return "\n".join(lines)
    
    @classmethod
    def format_for_display(cls) -> str:
        """Format techniques for pretty display"""
        techniques = cls.get_available_techniques()
        
        lines = ["┌─ Available Prompt Techniques ──────────────────────────────┐"]
        for name, desc in techniques.items():
            # Truncate description to fit
            desc_short = desc[:45] + '...' if len(desc) > 45 else desc
            lines.append(f"│  • {name:<20} - {desc_short:<35} │")
        lines.append("└─────────────────────────────────────────────────────────────┘")
        
        return "\n".join(lines)


def print_available_options():
    """Print all available features and prompt techniques"""
    print("\n" + "="*70)
    print("DYNAMIC FEATURE & PROMPT TECHNIQUE OPTIONS")
    print("="*70)
    print()

    print(FeatureRegistry.format_for_display())
    print()

    print(PromptRegistry.format_for_display())
    print()


# Convenience functions for CLI integration
def get_feature_choices() -> List[str]:
    """Get list of valid feature choices for argparse"""
    return [FeatureRegistry.KEYWORD_ALL, FeatureRegistry.KEYWORD_NONE] + FeatureRegistry.get_category_names()


def get_technique_choices() -> List[str]:
    """Get list of valid technique choices for argparse"""
    return PromptRegistry.get_technique_names()


if __name__ == '__main__':
    # Demo: print available options
    print_available_options()
    
    # Test parsing
    print("\nParsing tests:")
    print(f"  'all' -> {FeatureRegistry.parse_feature_selection('all')}")
    print(f"  'none' -> {FeatureRegistry.parse_feature_selection('none')}")
    print(f"  'building_characteristics,temporal' -> {FeatureRegistry.parse_feature_selection('building_characteristics,temporal')}")