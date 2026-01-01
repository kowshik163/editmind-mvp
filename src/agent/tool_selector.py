"""
Tool Selector Module
Handles the selection and validation of tools based on user intent
"""

import logging
import os
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path


class ToolSelector:
    """
    Manages tool selection and parameter validation for the agent
    """
    
    def __init__(self, tools_config: List[Dict]):
        """
        Initialize tool selector with available tools
        
        Args:
            tools_config: List of tool configurations from model_config.yaml
        """
        self.logger = logging.getLogger(__name__)
        self.tools = self._parse_tools(tools_config)
        self.tools_by_category = self._categorize_tools()
        self.logger.info(f"ToolSelector initialized with {len(self.tools)} tools")
    
    def _parse_tools(self, tools_config: List[Dict]) -> Dict[str, Dict]:
        """Parse tools configuration into a lookup dictionary"""
        tools_dict = {}
        for tool in tools_config:
            tools_dict[tool['name']] = tool
        return tools_dict
    
    def _categorize_tools(self) -> Dict[str, List[str]]:
        """Group tools by category for easier selection"""
        categories = {}
        for tool_name, tool_info in self.tools.items():
            category = tool_info.get('category', 'other')
            if category not in categories:
                categories[category] = []
            categories[category].append(tool_name)
        return categories
    
    def get_available_tools(self) -> List[str]:
        """Get list of available tool names"""
        return list(self.tools.keys())
    
    def get_tools_by_category(self, category: str) -> List[str]:
        """Get tools in a specific category"""
        return self.tools_by_category.get(category, [])
    
    def get_tool_info(self, tool_name: str) -> Optional[Dict]:
        """Get information about a specific tool"""
        return self.tools.get(tool_name)
    
    def select_tools_for_intent(self, intent: Dict[str, Any]) -> List[str]:
        """
        Select appropriate tools based on analyzed intent
        
        Args:
            intent: Intent dictionary with type and complexity
        
        Returns:
            List of tool names to use
        """
        intent_type = intent.get("type", "unknown")
        
        # Enhanced intent-to-tool mapping
        intent_tool_mapping = {
            "cut": ["cut_video"],
            "trim": ["cut_video"],
            "split": ["cut_video", "merge_videos"],
            "effect": ["apply_effect"],
            "filter": ["apply_effect"],
            "merge": ["merge_videos"],
            "concatenate": ["merge_videos"],
            "audio": ["add_audio"],
            "music": ["add_audio"],
            "text": ["add_text"],
            "subtitle": ["add_text"],
            "custom": ["run_python_code"],
            "analyze": ["analyze_video"],
            "compress": ["compress_video"],
            "extract": ["extract_frames"],
            "info": ["get_video_info"],
            "complex": ["analyze_video", "generate_timeline"]
        }
        
        selected_tools = intent_tool_mapping.get(intent_type, [])
        
        # Add additional tools based on complexity
        if intent.get("complexity") == "high":
            if "analyze_video" not in selected_tools:
                selected_tools.insert(0, "analyze_video")
            if "generate_timeline" not in selected_tools:
                selected_tools.append("generate_timeline")
        
        # Add utility tool for unknown requests
        if not selected_tools:
            selected_tools = ["get_video_info", "analyze_video"]
        
        self.logger.info(f"Selected tools for intent '{intent_type}': {selected_tools}")
        return selected_tools
    
    def validate_parameters(self, tool_name: str, parameters: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        Validate parameters for a tool with enhanced validation rules
        
        Args:
            tool_name: Name of the tool
            parameters: Parameters to validate
        
        Returns:
            Tuple of (is_valid, error_messages)
        """
        tool_info = self.tools.get(tool_name)
        if not tool_info:
            return False, [f"Unknown tool: {tool_name}"]
        
        errors = []
        tool_params = tool_info.get('parameters', [])
        
        # Check required parameters
        for param in tool_params:
            param_name = param['name']
            if param.get('required', False) and param_name not in parameters:
                errors.append(f"Missing required parameter: {param_name}")
        
        # Validate each provided parameter
        for param_name, param_value in parameters.items():
            param_def = next((p for p in tool_params if p['name'] == param_name), None)
            
            if not param_def:
                errors.append(f"Unknown parameter: {param_name}")
                continue
            
            # Type validation
            expected_type = param_def['type']
            if not self._validate_type(param_value, expected_type):
                errors.append(
                    f"Invalid type for {param_name}: expected {expected_type}, "
                    f"got {type(param_value).__name__}"
                )
                continue
            
            # Enhanced validation rules
            validation_rules = param_def.get('validation', {})
            param_errors = self._apply_validation_rules(
                param_name, param_value, validation_rules
            )
            errors.extend(param_errors)
        
        is_valid = len(errors) == 0
        return is_valid, errors
    
    def _apply_validation_rules(
        self, param_name: str, value: Any, rules: Dict[str, Any]
    ) -> List[str]:
        """Apply validation rules to a parameter value"""
        errors = []
        
        # Numeric range validation
        if 'min' in rules:
            if isinstance(value, (int, float)) and value < rules['min']:
                errors.append(f"{param_name} must be >= {rules['min']}")
        
        if 'max' in rules:
            if isinstance(value, (int, float)) and value > rules['max']:
                errors.append(f"{param_name} must be <= {rules['max']}")
        
        # String validation
        if 'max_length' in rules:
            if isinstance(value, str) and len(value) > rules['max_length']:
                errors.append(f"{param_name} exceeds max length of {rules['max_length']}")
        
        if 'allowed_values' in rules:
            if value not in rules['allowed_values']:
                errors.append(
                    f"{param_name} must be one of: {', '.join(map(str, rules['allowed_values']))}"
                )
        
        # Array validation
        if 'min_items' in rules:
            if isinstance(value, list) and len(value) < rules['min_items']:
                errors.append(f"{param_name} must have at least {rules['min_items']} items")
        
        if 'max_items' in rules:
            if isinstance(value, list) and len(value) > rules['max_items']:
                errors.append(f"{param_name} must have at most {rules['max_items']} items")
        
        # File validation
        if rules.get('file_exists'):
            if isinstance(value, str):
                if not os.path.exists(value):
                    errors.append(f"{param_name}: file does not exist: {value}")
        
        if 'extensions' in rules:
            if isinstance(value, str):
                file_ext = Path(value).suffix.lower().lstrip('.')
                if file_ext not in [ext.lower() for ext in rules['extensions']]:
                    errors.append(
                        f"{param_name}: invalid file extension. "
                        f"Allowed: {', '.join(rules['extensions'])}"
                    )
        
        return errors
    
    def _validate_type(self, value: Any, expected_type: str) -> bool:
        """Validate that a value matches expected type"""
        type_mapping = {
            'string': str,
            'float': (int, float),
            'integer': int,
            'boolean': bool,
            'object': dict,
            'array': list
        }
        
        expected_python_type = type_mapping.get(expected_type.lower())
        if expected_python_type is None:
            return True  # Unknown type, allow it
        
        return isinstance(value, expected_python_type)
    
    def fill_default_parameters(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fill in default values for missing optional parameters
        
        Args:
            tool_name: Name of the tool
            parameters: Current parameters
        
        Returns:
            Parameters dict with defaults filled in
        """
        tool_info = self.tools.get(tool_name)
        if not tool_info:
            return parameters
        
        filled_params = parameters.copy()
        
        for param in tool_info.get('parameters', []):
            param_name = param['name']
            if param_name not in filled_params and 'default' in param:
                filled_params[param_name] = param['default']
                self.logger.debug(f"Filled default for {param_name}: {param['default']}")
        
        return filled_params
    
    def create_tool_call(self, tool_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a validated tool call
        
        Args:
            tool_name: Name of the tool to call
            parameters: Parameters for the tool
        
        Returns:
            Tool call dictionary
        
        Raises:
            ValueError: If tool or parameters are invalid
        """
        # Validate tool exists
        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        # Fill defaults
        filled_params = self.fill_default_parameters(tool_name, parameters)
        
        # Validate parameters
        is_valid, errors = self.validate_parameters(tool_name, filled_params)
        if not is_valid:
            raise ValueError(f"Invalid parameters for {tool_name}: {', '.join(errors)}")
        
        tool_info = self.tools[tool_name]
        tool_call = {
            "tool": tool_name,
            "parameters": filled_params,
            "description": tool_info.get('description', ''),
            "category": tool_info.get('category', 'unknown')
        }
        
        self.logger.info(f"Created tool call: {tool_name} ({tool_info.get('category')})")
        return tool_call
    
    def get_tool_description(self, tool_name: str, detailed: bool = True) -> str:
        """Get human-readable description of a tool"""
        tool_info = self.tools.get(tool_name)
        if not tool_info:
            return f"Unknown tool: {tool_name}"
        
        desc = f"**{tool_name}** ({tool_info.get('category', 'unknown')})\n"
        desc += f"{tool_info.get('description', 'No description')}\n"
        
        if detailed:
            params = tool_info.get('parameters', [])
            if params:
                desc += "\nParameters:\n"
                for param in params:
                    required = " **(required)**" if param.get('required') else " (optional)"
                    default = f" [default: {param['default']}]" if 'default' in param else ""
                    param_desc = param.get('description', '')
                    desc += f"  - `{param['name']}` ({param['type']}){required}{default}\n"
                    if param_desc:
                        desc += f"    {param_desc}\n"
                    
                    # Show validation rules
                    if 'validation' in param and param['validation']:
                        rules = []
                        v = param['validation']
                        if 'min' in v: rules.append(f"min: {v['min']}")
                        if 'max' in v: rules.append(f"max: {v['max']}")
                        if 'allowed_values' in v: rules.append(f"values: {', '.join(map(str, v['allowed_values'][:3]))}...")
                        if rules:
                            desc += f"    Validation: {', '.join(rules)}\n"
        
        return desc
    
    def get_all_tools_description(self, by_category: bool = True) -> str:
        """Get description of all available tools"""
        if by_category:
            descriptions = []
            for category, tool_names in sorted(self.tools_by_category.items()):
                descriptions.append(f"\n## {category.upper()} TOOLS\n")
                for tool_name in tool_names:
                    descriptions.append(self.get_tool_description(tool_name, detailed=False))
                    descriptions.append("")
        else:
            descriptions = []
            for tool_name in sorted(self.tools.keys()):
                descriptions.append(self.get_tool_description(tool_name, detailed=False))
        
        return "\n".join(descriptions)
    
    def suggest_tools(self, user_prompt: str) -> List[str]:
        """
        Suggest relevant tools based on user prompt keywords
        
        Args:
            user_prompt: User's natural language request
        
        Returns:
            List of suggested tool names
        """
        prompt_lower = user_prompt.lower()
        suggestions = []
        
        # Keyword matching for tool suggestion
        tool_keywords = {
            "cut_video": ["cut", "trim", "clip", "extract", "segment"],
            "merge_videos": ["merge", "combine", "concat", "join", "stitch"],
            "apply_effect": ["effect", "filter", "style", "look", "grade", "cinematic"],
            "add_audio": ["audio", "music", "sound", "soundtrack"],
            "add_text": ["text", "title", "caption", "subtitle"],
            "analyze_video": ["analyze", "what", "describe", "detect", "find"],
            "compress_video": ["compress", "reduce", "smaller", "optimize"],
            "extract_frames": ["frame", "screenshot", "snapshot", "image"],
            "get_video_info": ["info", "details", "metadata", "properties", "duration"]
        }
        
        for tool_name, keywords in tool_keywords.items():
            if any(kw in prompt_lower for kw in keywords):
                if tool_name not in suggestions:
                    suggestions.append(tool_name)
        
        return suggestions if suggestions else ["analyze_video"]
