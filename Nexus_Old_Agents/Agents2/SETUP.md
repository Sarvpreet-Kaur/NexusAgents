# Setup Guide

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up Gemini API:**
   ```bash
   export GOOGLE_API_KEY='your-api-key-here'
   ```
   
   **Note:** You need to enable the Generative Language API in your Google Cloud project:
   - Visit: https://console.developers.google.com/apis/api/generativelanguage.googleapis.com/overview
   - Enable the API for your project
   - Wait a few minutes for the changes to propagate

3. **Run agents:**
   ```bash
   # Individual agents
   python -m src.agents.validator_agent
   python -m src.agents.reader_agent
   python -m src.agents.writer_agent
   
   # Full pipeline
   python example_usage.py
   ```

## RuntimeWarning Fix

The `RuntimeWarning` about module imports when running agents directly is expected behavior in Python's module system. The agents use lazy imports to minimize this, but the warning is harmless and doesn't affect functionality.

To suppress the warning, you can:
```bash
python -W ignore::RuntimeWarning -m src.agents.validator_agent
```

Or set the environment variable:
```bash
export PYTHONWARNINGS=ignore::RuntimeWarning
```

## API Errors & Fallbacks

If you see API errors (403 SERVICE_DISABLED), the agents will:
1. Log the error
2. Use intelligent fallback values based on prompt analysis
3. Continue processing with reduced functionality

**Fallback Behavior:**
- **ValidatorAgent**: Uses heuristic-based scoring when LLM calls fail
- **ReaderAgent**: Extracts intent from prompt keywords, creates basic architecture
- **WriterAgent**: Uses template-based code generation when LLM calls fail

The agents are designed to be resilient and will always return valid JSON output, even when external services are unavailable.

## Embedding Model

The agents try to use `Snowflake/snow-embed-multilingual-v1.0` but will automatically fall back to a compatible multilingual model if unavailable. This is handled transparently.

## Testing Without API

To test the agents without API access, the fallback mechanisms will activate automatically. The output will be less sophisticated but still functional.

## Troubleshooting

1. **Import errors**: Make sure you're in the project root directory
2. **API errors**: Enable the Gemini API in Google Cloud Console
3. **Model loading errors**: The agents will automatically use fallback models
4. **JSON parsing errors**: The agents include robust error handling and fallbacks


