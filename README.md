# DSPy Complete Feature Demonstration

A comprehensive demonstration of Stanford's DSPy library showcasing automatic prompt generation, signature-based programming, and optimization techniques for Large Language Models.

## What is DSPy?

**DSPy** (Declarative Self-improving Python) is a revolutionary framework that transforms how we build AI software by **programming—not prompting—language models**. Developed by Stanford NLP, DSPy enables you to build modular AI applications using structured code instead of brittle prompt strings.

### Core Philosophy

Instead of manually crafting prompts or managing training jobs, DSPy allows you to:
- **Build AI software from natural-language modules** that can be generically composed
- **Iterate fast on structured code** rather than fragile prompt strings  
- **Automatically compile AI programs** into effective prompts and weights for your language models
- **Create reliable, maintainable, and portable** AI software across different models and strategies

Think of DSPy as a **higher-level language for AI programming** - like the shift from assembly to C, or from pointer arithmetic to SQL. It abstracts away the low-level prompt engineering and lets you focus on the logic of your AI application.

### Key DSPy Concepts

#### **1. Signatures** - Declarative Task Interfaces
Signatures define the input-output behavior for language model tasks without specifying how to achieve it:

```python
class SentimentAnalysis(dspy.Signature):
    """Analyze sentiment in text with confidence scoring."""
    text = dspy.InputField(desc="Text content to analyze")
    sentiment = dspy.OutputField(desc="positive, negative, or neutral") 
    confidence = dspy.OutputField(desc="Confidence score 0.0-1.0")
```

**Benefits:**
- Clean, declarative interface definition
- Automatic prompt generation from field descriptions
- Type safety and validation
- Reusable across different strategies

#### **2. Modules** - Composable AI Components
Modules implement different prompting strategies and can be easily swapped:

```python
# Simple prediction
basic = dspy.Predict(SentimentAnalysis)

# Add reasoning steps
chain_of_thought = dspy.ChainOfThought(SentimentAnalysis)

# Multi-step processing
class Pipeline(dspy.Module):
    def __init__(self):
        self.sentiment = dspy.ChainOfThought(SentimentAnalysis)
        self.emotion = dspy.Predict(EmotionDetection)
```

**Module Types:**
- **Predict** - Basic input-output prediction
- **ChainOfThought** - Adds intermediate reasoning steps
- **ReAct** - Reasoning and acting with tools
- **Parallel** - Process multiple inputs simultaneously
- **Custom modules** - Build your own composable components

#### **3. Optimizers** - Automatic Program Improvement
DSPy optimizers automatically tune prompts, select examples, and improve performance:

```python
# Automatic few-shot example selection
optimizer = dspy.BootstrapFewShot(metric=accuracy)
optimized_program = optimizer.compile(program, trainset=trainset)

# Advanced multi-prompt optimization  
optimizer = dspy.MIPROv2(metric=f1_score, num_candidates=20)
optimized_program = optimizer.compile(program, trainset=trainset)
```

**Available Optimizers:**
- **BootstrapFewShot** - Automatically generates effective few-shot examples
- **MIPROv2** - Multi-prompt instruction proposal and optimization
- **BootstrapFinetune** - Combines bootstrapping with model fine-tuning
- **BetterTogether** - Composable optimization strategies
- **Ensemble** - Combines multiple optimized programs

### DSPy's Unique Advantages

#### **Compared to Traditional Prompt Engineering:**

| Traditional Approach | DSPy Approach |
|---------------------|---------------|
| Manual prompt crafting | Automatic prompt generation |
| Trial-and-error optimization | Data-driven optimization |
| Hard to maintain and version | Modular, reusable components |
| Task-specific prompts | Signature-based abstraction |
| Difficult to measure improvement | Built-in evaluation metrics |

#### **Key Benefits:**

1. **Modularity** - Build complex AI systems from composable components
2. **Optimization** - Automatically improve performance with data
3. **Portability** - Same code works across different models and providers
4. **Maintainability** - Structured code is easier to debug and extend
5. **Reliability** - Consistent interfaces and error handling
6. **Scalability** - Compose optimizers and scale inference-time compute

### DSPy in Production

DSPy has been successfully used in:
- **Complex RAG pipelines** with multi-hop reasoning
- **AI agents** with tool use and planning
- **Classification systems** with automatic optimization
- **Code generation** for unfamiliar libraries
- **Financial analysis** and information extraction
- **Creative applications** like AI-powered games

The framework supports all major language model providers:
- **OpenAI** (GPT-3.5, GPT-4, GPT-4o)
- **Anthropic** (Claude 3 series)
- **Google** (Gemini models)
- **Local models** (Ollama, Transformers)
- **Enterprise providers** (Databricks, Azure OpenAI)

### DSPy Ecosystem & Research

Since its release, DSPy has:
- **250+ contributors** from the open-source community
- **Tens of thousands** of developers building modular LM programs
- **Extensive research** on optimizers, architectures, and applications
- **Production deployments** across various industries
- **Active community** on [GitHub](https://github.com/stanfordnlp/dspy) and Discord

The DSPy research effort started at Stanford NLP and continues to advance open-source AI research through modular, composable approaches to language model programming.

---

## What This Demo Shows

This project provides a **complete, educational demonstration** of DSPy's capabilities, including:

- **All 9 DSPy Signatures** with live predictions and complete generated prompts
- **All 6 Module Types** showing different prompting strategies  
- **Automatic Prompt Generation** - see exactly what prompts DSPy creates
- **Optimization Techniques** for improving model performance
- **Clean, Professional Output** with prominent visual separators
- **Complete Prompt Inspection** - no truncation, see full system and user messages

## Quick Start

### Prerequisites

- Python 3.8+
- OpenAI API key

### Installation

1. **Clone and setup:**
   ```bash
   git clone <repository-url>
   cd dspy-demo
   pip install -r requirement.txt
   ```

2. **Configure API key:**
   ```bash
   # Copy the example environment file
   cp .env.example .env
   
   # Edit .env and add your OpenAI API key
   OPENAI_API_KEY="your_actual_api_key_here"
   ```

3. **Run the complete demonstration:**
   ```bash
   python basic_example.py
   ```

## What You'll See

### 1. DSPy Signatures Overview
Complete listing of all 9 built-in signatures:
- **SentimentAnalysis** - Analyze sentiment with confidence scoring
- **EmotionDetection** - Detect emotions using Ekman's 6-emotion model
- **TextSummarization** - Generate concise summaries with key points
- **QuestionAnswering** - Context-based Q&A with source attribution
- **TopicClassification** - Classify text into predefined categories
- **LanguageDetection** - Identify text language with alternatives
- **TextGeneration** - Creative text generation with style control
- **NamedEntityRecognition** - Extract entities with type classification
- **IntentClassification** - Classify user intents for chatbots/assistants

### 2. Live Signature Examples with Complete Prompts

For each signature, you'll see:
```
████████████████████████████████████████████████████████████████████████████████████████████████
██████████████████████████████████████████████████ SIGNATURE 1: SentimentAnalysis ████████████████
████████████████████████████████████████████████████████████████████████████████████████████████

INPUT TEXT: I absolutely love this new restaurant!

▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
PREDICTION RESULTS:
▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
  SENTIMENT: positive
  CONFIDENCE: 0.95

▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼
COMPLETE GENERATED PROMPT:
▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼▼

  SYSTEM MESSAGE:
  ────────────────────────────────────────────────────────────────────────────────
  Your input fields are:
  1. `text` (str): Text content to analyze for sentiment
  Your output fields are:
  1. `sentiment` (str): Sentiment classification: positive, negative, or neutral
  2. `confidence` (str): Confidence score from 0.0 to 1.0
  [... complete prompt shown without truncation ...]
```

### 3. Module Types with Their Generated Prompts

See how different module types create different prompting strategies:
- **BasicPredictor** - Simple input-output prediction
- **ChainOfThoughtPredictor** - Adds reasoning steps automatically
- **AdaptivePredictor** - Chooses strategy based on input complexity
- **MultiStepAnalyzer** - Combines multiple analysis steps
- **EnsemblePredictor** - Combines multiple strategies with voting
- **RAGModule** - Retrieval-augmented generation (requires setup)

### 4. Optimization Techniques

Learn about DSPy's automatic optimization methods:
- **BootstrapFewShot** - Automatically generates few-shot examples
- **MIPRO** - Multi-prompt Instruction Proposal optimization
- **BootstrapFinetune** - Combines bootstrapping with model fine-tuning

## Project Structure

```
dspy-demo/
├── basic_example.py              # Main comprehensive demonstration
├── prompt_inspector.py           # Advanced prompt inspection utilities
├── requirement.txt              # Python dependencies
├── .env.example                 # Environment variables template
├── README.md                    # This file
└── src/dspy_tuning/
    ├── __init__.py
    ├── config/
    │   ├── __init__.py
    │   └── settings.py          # DSPy configuration management
    ├── models/
    │   ├── __init__.py
    │   ├── signatures.py        # All 9 DSPy signatures
    │   ├── modules.py           # All 6 module implementations
    │   └── optimizer.py         # Optimization strategies
    ├── utils/
    │   ├── __init__.py
    │   └── evaluation.py        # Evaluation metrics
    └── data/
        └── __init__.py
```

## Key Components Explained

### DSPy Signatures (`src/dspy_tuning/models/signatures.py`)

Signatures define the input/output interface for NLP tasks:

```python
class SentimentAnalysis(dspy.Signature):
    """Signature for analyzing sentiment in text with confidence scoring."""
    text = dspy.InputField(desc="Text content to analyze for sentiment")
    sentiment = dspy.OutputField(desc="Sentiment classification: positive, negative, or neutral")
    confidence = dspy.OutputField(desc="Confidence score from 0.0 to 1.0")
```

**Key Features:**
- Clean, declarative interface
- Automatic prompt generation from field descriptions
- Type safety and validation
- Reusable across different module types

### DSPy Modules (`src/dspy_tuning/models/modules.py`)

Modules implement different prompting strategies:

```python
class ChainOfThoughtPredictor(BaseModule):
    """Adds reasoning steps to improve complex task performance."""
    
    def __init__(self, signature: type):
        super().__init__(signature)
        # Add reasoning field to signature
        self.predictor = dspy.ChainOfThought(signature)
```

**Module Types:**
1. **BasicPredictor** - Direct input-output mapping
2. **ChainOfThoughtPredictor** - Adds intermediate reasoning steps
3. **AdaptivePredictor** - Selects strategy based on input complexity
4. **MultiStepAnalyzer** - Chains multiple signatures together
5. **EnsemblePredictor** - Combines multiple strategies with voting
6. **RAGModule** - Integrates retrieval with generation

### Prompt Capturing (`basic_example.py`)

The demo includes a custom `PromptCapturingLM` class that intercepts and displays the actual prompts DSPy generates:

```python
class PromptCapturingLM(dspy.BaseLM):
    """Wrapper to capture prompts sent to the language model."""
    
    def __call__(self, prompt=None, messages=None, **kwargs):
        # Capture prompts for inspection
        self.last_prompt = prompt
        self.last_messages = messages
        # Forward to actual LM
        return self.original_lm(prompt=prompt, messages=messages, **kwargs)
```

**This allows you to see:**
- Exact system messages DSPy generates
- How field descriptions become prompt instructions
- Structured input/output formatting
- Differences between module types

## Visual Features

### Prominent Separators
- **Major sections**: `####` borders for clear section division
- **Signature blocks**: `████` solid blocks for maximum visibility
- **End markers**: `▓▓▓▓` shaded blocks for clean transitions
- **Module separators**: Consistent visual hierarchy

### Complete Prompt Display
- **No truncation**: See full system and user messages
- **Proper formatting**: Clean borders and visual indicators
- **Role indicators**: System and user message labels
- **Line-by-line display**: Easy to read and understand

## Educational Value

This demo is perfect for:

### Learning DSPy Concepts
- **Signature-based programming** - declarative NLP task definition
- **Automatic prompt generation** - no manual prompt engineering needed
- **Module composition** - building complex workflows from simple components
- **Optimization techniques** - data-driven prompt improvement

### Understanding LLM Interactions
- **See actual prompts** generated by DSPy
- **Compare different strategies** (basic vs chain-of-thought vs ensemble)
- **Understand structured formatting** for reliable LLM outputs
- **Learn prompt engineering principles** through DSPy's automated approach

### Development Best Practices
- **Type-safe interfaces** with proper signatures
- **Modular architecture** with clear separation of concerns
- **Error handling** and graceful fallbacks
- **Configuration management** through environment variables

## Configuration Options

### Environment Variables (`.env`)
```bash
# OpenAI Configuration
OPENAI_API_KEY="your_api_key_here"
DSPY_MODEL_TYPE="openai"
DSPY_MODEL_NAME="gpt-3.5-turbo"
DSPY_MAX_TOKENS=250
DSPY_TEMPERATURE=0.0
```

### Supported Models
- **OpenAI**: GPT-3.5-turbo, GPT-4, GPT-4-turbo
- **Other providers**: Easily extensible through DSPy's LM interface

## Usage Examples

### Basic Usage
```python
from src.dspy_tuning.models.signatures import SentimentAnalysis
from src.dspy_tuning.models.modules import BasicPredictor

# Create a predictor
predictor = BasicPredictor(SentimentAnalysis)

# Make predictions
result = predictor("I love this product!")
print(f"Sentiment: {result.sentiment}")
print(f"Confidence: {result.confidence}")
```

### Advanced Usage
```python
from src.dspy_tuning.models.modules import create_module

# Dynamic module creation
module = create_module(SentimentAnalysis, "chain_of_thought")
result = module("Complex mixed sentiment text...")

# Access reasoning
print(f"Reasoning: {result.reasoning}")
print(f"Sentiment: {result.sentiment}")
```

## Learning Path

1. **Start with `basic_example.py`** - Run the complete demonstration
2. **Explore signatures** - Understand the 9 built-in task types
3. **Compare modules** - See how different strategies work
4. **Examine prompts** - Learn from DSPy's automatic prompt generation
5. **Try optimization** - Experiment with improving performance
6. **Build custom signatures** - Create your own NLP tasks

## Troubleshooting

### Common Issues

**"No API key configured"**
- Make sure `.env` file exists with valid `OPENAI_API_KEY`
- Check that the API key has sufficient credits

**"Module import errors"**
- Ensure all dependencies are installed: `pip install -r requirement.txt`
- Check Python version (3.8+ required)

**"Prompts not showing"**
- This indicates the prompt capturing isn't working
- Check DSPy version compatibility
- Ensure proper LM configuration

### Getting Help

1. **Check the output** - Error messages are descriptive
2. **Verify API key** - Most issues are authentication-related
3. **Review configuration** - Check `.env` file settings
4. **Examine logs** - The demo provides detailed error information

## Key Takeaways

After running this demo, you'll understand:

1. **DSPy eliminates manual prompt engineering** - signatures automatically generate optimal prompts
2. **Modular design enables flexibility** - same signature works with different module types
3. **Optimization is data-driven** - use examples to automatically improve performance
4. **Structured outputs are reliable** - consistent formatting for downstream processing
5. **Prompt inspection reveals insights** - see exactly how DSPy creates effective prompts

## Next Steps

1. **Create custom signatures** for your specific NLP tasks
2. **Experiment with optimization** using your own datasets
3. **Build complex pipelines** by chaining multiple modules
4. **Integrate with your applications** using DSPy's clean interfaces
5. **Explore advanced features** like RAG and tool integration

## License

MIT License - feel free to use this demo for learning and development.

## Acknowledgments

- **Stanford DSPy Team** for creating this amazing framework
- **OpenAI** for providing the language models
- **Community contributors** for feedback and improvements

---

**Ready to explore DSPy?** Run `python basic_example.py` and see the magic of automatic prompt generation in action!
