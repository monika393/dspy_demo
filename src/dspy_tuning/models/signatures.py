"""
DSPy Signatures Module

This module defines various DSPy signatures that specify the input-output
behavior for different NLP tasks. Signatures act as interfaces that tell
DSPy what the language model should accomplish without specifying how.

Each signature defines:
- Input fields with descriptions
- Output fields with types and descriptions
- Task instructions for the language model

Author: DSPy Tuning Project
License: MIT
"""

import dspy
from typing import Dict


class SentimentAnalysis(dspy.Signature):
    """
    Signature for analyzing sentiment in text with confidence scoring.

    Handles binary and multi-class sentiment classification tasks.
    """

    text = dspy.InputField(desc="Text content to analyze for sentiment")
    sentiment = dspy.OutputField(desc="Sentiment classification: positive, negative, or neutral")
    confidence = dspy.OutputField(desc="Confidence score from 0.0 to 1.0")


class EmotionDetection(dspy.Signature):
    """
    Signature for detecting primary emotions in text.

    Classifies text into one of six basic emotions (Ekman's model) plus neutral.
    """

    text = dspy.InputField(desc="Text content to analyze for emotional content")
    emotion = dspy.OutputField(desc="Primary emotion: joy, anger, sadness, fear, surprise, disgust, or neutral")
    intensity = dspy.OutputField(desc="Emotional intensity score from 0.0 (mild) to 1.0 (intense)")


class TextSummarization(dspy.Signature):
    """
    Signature for generating concise text summaries.

    Handles both extractive and abstractive summarization tasks.
    """

    text = dspy.InputField(desc="Original text content to summarize")
    max_length = dspy.InputField(desc="Maximum summary length in words", default=50)
    summary = dspy.OutputField(desc="Concise summary capturing main ideas")
    key_points = dspy.OutputField(desc="Comma-separated list of key points from the text")


class QuestionAnswering(dspy.Signature):
    """
    Signature for context-based question answering.

    Answers must be grounded in the provided context.
    """

    context = dspy.InputField(desc="Context or document content containing relevant information")
    question = dspy.InputField(desc="Question to answer based on the provided context")
    answer = dspy.OutputField(desc="Answer derived from the context information")
    confidence = dspy.OutputField(desc="Confidence score from 0.0 to 1.0 for answer accuracy")
    source = dspy.OutputField(desc="Relevant text excerpt from context supporting the answer")


class TopicClassification(dspy.Signature):
    """
    Signature for classifying text into predefined topics or categories.

    Supports multi-class and hierarchical classification with confidence scoring.
    """

    text = dspy.InputField(desc="Text content to classify into topics")
    categories = dspy.InputField(desc="Available categories (comma-separated)", default="")
    topic = dspy.OutputField(desc="Assigned topic or category")
    confidence = dspy.OutputField(desc="Classification confidence from 0.0 to 1.0")
    reasoning = dspy.OutputField(desc="Brief explanation for the topic assignment")


class LanguageDetection(dspy.Signature):
    """
    Signature for detecting the language of input text.

    Identifies the primary language and provides an alternative candidate.
    """

    text = dspy.InputField(desc="Text content for language identification")
    language = dspy.OutputField(desc="Primary detected language (ISO code or full name)")
    confidence = dspy.OutputField(desc="Detection confidence from 0.0 to 1.0")
    alternative = dspy.OutputField(desc="Second most likely language, if applicable")


class TextGeneration(dspy.Signature):
    """
    Signature for creative text generation with constraints.

    Covers creative writing, structured text generation, and controlled style/length.
    """

    prompt = dspy.InputField(desc="Initial prompt or seed text for generation")
    style = dspy.InputField(desc="Desired writing style or tone (formal, casual, creative, etc.)")
    length = dspy.InputField(desc="Target length (short, medium, long, or word count)")
    generated_text = dspy.OutputField(desc="Generated text content")
    creativity_score = dspy.OutputField(desc="Creativity assessment score from 0.0 to 1.0")
    adherence = dspy.OutputField(desc="Constraint adherence score from 0.0 to 1.0")


class NamedEntityRecognition(dspy.Signature):
    """
    Signature for extracting named entities from text.

    Identifies persons, organizations, locations, dates, and custom entities.
    """

    text = dspy.InputField(desc="Text content for named entity extraction")
    entity_types = dspy.InputField(
        desc="Specific entity types to focus on (comma-separated)", default="PERSON,ORG,LOC,DATE"
    )
    entities = dspy.OutputField(desc="Extracted entities in format 'entity_text:entity_type'")
    count = dspy.OutputField(desc="Total number of entities extracted")
    confidence = dspy.OutputField(desc="Overall extraction confidence from 0.0 to 1.0")


class IntentClassification(dspy.Signature):
    """
    Signature for classifying user intent in conversational contexts.

    Designed for chatbots and assistants to detect user goals and next actions.
    """

    user_input = dspy.InputField(desc="User's message or query to classify")
    domain = dspy.InputField(desc="Application domain (e.g., ecommerce, support)", default="general")
    intent = dspy.OutputField(desc="Classified user intent (e.g., question, complaint, request)")
    confidence = dspy.OutputField(desc="Classification confidence from 0.0 to 1.0")
    entities = dspy.OutputField(desc="Relevant entities extracted from user input")
    next_action = dspy.OutputField(desc="Suggested next action or response strategy")


def get_available_signatures() -> Dict[str, type]:
    """
    Return all available signatures in this module.

    Returns:
        dict: Mapping of signature names to signature classes.
    """
    return {
        "SentimentAnalysis": SentimentAnalysis,
        "EmotionDetection": EmotionDetection,
        "TextSummarization": TextSummarization,
        "QuestionAnswering": QuestionAnswering,
        "TopicClassification": TopicClassification,
        "LanguageDetection": LanguageDetection,
        "TextGeneration": TextGeneration,
        "NamedEntityRecognition": NamedEntityRecognition,
        "IntentClassification": IntentClassification,
    }


def create_custom_signature(
    name: str, inputs: Dict[str, str], outputs: Dict[str, str], instructions: str = ""
) -> type:
    """
    Dynamically create a custom DSPy signature.

    Args:
        name: Name for the new signature class.
        inputs: Dictionary of input field names and descriptions.
        outputs: Dictionary of output field names and descriptions.
        instructions: Optional class docstring / instructions.

    Returns:
        type: New signature class.
    """
    attrs = {"__doc__": instructions}

    for field_name, desc in inputs.items():
        attrs[field_name] = dspy.InputField(desc=desc)

    for field_name, desc in outputs.items():
        attrs[field_name] = dspy.OutputField(desc=desc)

    return type(name, (dspy.Signature,), attrs)
