"""
DSPy Configuration Settings

This module provides configuration management for DSPy language models,
API keys, and other settings used throughout the project.

Author: DSPy Tuning Project
License: MIT
"""

import os
import dspy
from typing import Dict, Any, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def get_dspy_settings() -> Dict[str, Any]:
    """
    Get DSPy configuration settings from environment variables.
    
    Returns:
        dict: Configuration dictionary with model settings
        
    Example:
        >>> config = get_dspy_settings()
        >>> print(config['model_name'])
    """
    # Default configuration
    config = {
        'model_type': 'openai',  # 'openai', 'hf', 'ollama'
        'model_name': 'gpt-3.5-turbo',
        'max_tokens': 250,
        'temperature': 0.7,
        'api_key': None,
        'base_url': None,
        'timeout': 30,
        'retry_attempts': 3
    }
    
    # Override with environment variables
    config['model_type'] = os.getenv('DSPY_MODEL_TYPE', config['model_type'])
    config['model_name'] = os.getenv('DSPY_MODEL_NAME', config['model_name'])
    config['max_tokens'] = int(os.getenv('DSPY_MAX_TOKENS', config['max_tokens']))
    config['temperature'] = float(os.getenv('DSPY_TEMPERATURE', config['temperature']))
    config['api_key'] = os.getenv('OPENAI_API_KEY') or os.getenv('DSPY_API_KEY')
    config['base_url'] = os.getenv('DSPY_BASE_URL')
    config['timeout'] = int(os.getenv('DSPY_TIMEOUT', config['timeout']))
    config['retry_attempts'] = int(os.getenv('DSPY_RETRY_ATTEMPTS', config['retry_attempts']))
    
    return config


def configure_dspy(config: Optional[Dict[str, Any]] = None) -> bool:
    """
    Configure DSPy with the provided or default settings.
    
    Args:
        config: Optional configuration dictionary. If None, uses get_dspy_settings()
        
    Returns:
        bool: True if configuration was successful, False otherwise
        
    Example:
        >>> success = configure_dspy()
        >>> if success:
        ...     print("DSPy configured successfully")
    """
    if config is None:
        config = get_dspy_settings()
    
    try:
        if config['model_type'] == 'openai':
            if not config['api_key']:
                print("Warning: No OpenAI API key found. Set OPENAI_API_KEY environment variable.")
                return False
            
            # Set the API key as environment variable for LiteLLM
            import os
            os.environ['OPENAI_API_KEY'] = config['api_key']
            
            lm = dspy.LM(
                model=f"openai/{config['model_name']}",
                max_tokens=config['max_tokens'],
                temperature=config['temperature']
            )
            
        elif config['model_type'] == 'hf':
            # HuggingFace models (placeholder implementation)
            print("HuggingFace models not fully implemented in this example")
            return False
            
        elif config['model_type'] == 'ollama':
            # Ollama models (placeholder implementation)
            print("Ollama models not fully implemented in this example")
            return False
            
        else:
            print(f"Unknown model type: {config['model_type']}")
            return False
        
        # Configure DSPy with the language model
        dspy.settings.configure(lm=lm)
        print(f"✓ DSPy configured with {config['model_type']} model: {config['model_name']}")
        return True
        
    except Exception as e:
        print(f"✗ Error configuring DSPy: {e}")
        return False


def get_available_models() -> Dict[str, list]:
    """
    Get list of available models for each model type.
    
    Returns:
        dict: Dictionary mapping model types to lists of available models
    """
    return {
        'openai': [
            'gpt-3.5-turbo',
            'gpt-3.5-turbo-16k',
            'gpt-4',
            'gpt-4-turbo-preview',
            'gpt-4-32k'
        ],
        'hf': [
            'microsoft/DialoGPT-medium',
            'facebook/blenderbot-400M-distill',
            'google/flan-t5-large'
        ],
        'ollama': [
            'llama2',
            'codellama',
            'mistral'
        ]
    }


def validate_config(config: Dict[str, Any]) -> tuple[bool, list]:
    """
    Validate configuration settings.
    
    Args:
        config: Configuration dictionary to validate
        
    Returns:
        tuple: (is_valid, list_of_errors)
    """
    errors = []
    
    # Check required fields
    required_fields = ['model_type', 'model_name', 'max_tokens', 'temperature']
    for field in required_fields:
        if field not in config:
            errors.append(f"Missing required field: {field}")
    
    # Validate model type
    valid_types = ['openai', 'hf', 'ollama']
    if config.get('model_type') not in valid_types:
        errors.append(f"Invalid model_type. Must be one of: {valid_types}")
    
    # Validate numeric fields
    if config.get('max_tokens', 0) <= 0:
        errors.append("max_tokens must be positive")
    
    if not 0 <= config.get('temperature', 0) <= 2:
        errors.append("temperature must be between 0 and 2")
    
    # Check API key for OpenAI
    if config.get('model_type') == 'openai' and not config.get('api_key'):
        errors.append("OpenAI API key required for OpenAI models")
    
    return len(errors) == 0, errors
