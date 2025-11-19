import json
import os
from dotenv import load_dotenv
from src.agents import ValidatorAgent, ReaderAgent, WriterAgent


def load_prompt_from_file(filepath: str = "prompt") -> str:
    """Load prompt text from a file if it exists."""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read().strip()
            if content:
                print(f"Loaded prompt from '{filepath}' ({len(content)} characters)")
                return content
    print(f"No prompt file found at '{filepath}'. Using default prompt.")
    return None


def main():
    """Run the Validator → Reader → Writer agent pipeline."""
    load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("GOOGLE_API_KEY not found. Set it using:")
        print("export GOOGLE_API_KEY='your-key-here'")
        print("Continuing without it (Gemini features may not work).")

    print("=" * 70)
    print("Initializing Agents")
    print("=" * 70)
    validator = ValidatorAgent(gemini_api_key=api_key)
    reader = ReaderAgent(gemini_api_key=api_key)
    writer = WriterAgent(gemini_api_key=api_key)
    print("Agents initialized successfully.\n")

    prompt_text = load_prompt_from_file() or (
        "As a developer, build a weather forecasting application that provides "
        "7-day and hourly data using caching for speed and a REST API for access. "
        "The system should emphasize accuracy and handle large datasets efficiently."
    )

    input_data = {
        "prompt": prompt_text,
        "context": {
            "domain": "weather",
            "user_type": "developer",
            "requirements": ["forecasting", "caching", "API"]
        }
    }

    print("=" * 70)
    print("Step 1: Validation")
    print("=" * 70)
    print(f"Input Preview: {json.dumps(input_data, indent=2)[:600]}...\n")

    try:
        validation_result = validator.run(input_data)
        print("Validation Result:")
        print(f"  Verdict: {validation_result.get('verdict')}")
        print(f"  Total Score: {validation_result.get('total_score')}")
        print(f"  Recommendations: {validation_result.get('recommendations')}\n")

        if validation_result.get('verdict') == 'reject':
            print("Prompt rejected. Stopping pipeline.")
            return
    except Exception as e:
        print(f"Validation Error: {str(e)}")
        return

    print("=" * 70)
    print("Step 2: Reader (Planning)")
    print("=" * 70)

    try:
        reader_result = reader.run(validation_result)
        print("Reader Result:")
        print(f"  Problem: {reader_result.get('problem_analysis', {}).get('problem_statement', 'N/A')[:100]}...")
        print(f"  Confidence: {reader_result.get('self_evaluation', {}).get('confidence', 0)}")
        print(f"  Reasoning Depth: {reader_result.get('self_evaluation', {}).get('reasoning_depth', 0)}")
        print(f"  Recommended Libraries: {reader_result.get('problem_analysis', {}).get('recommended_libraries', [])}\n")
    except Exception as e:
        print(f"Reader Error: {str(e)}")
        return

    print("=" * 70)
    print("Step 3: Writer (Code Generation)")
    print("=" * 70)

    try:
        writer_result = writer.run(reader_result)
        print("Writer Result:")
        python_modules = writer_result.get('code_outputs', {}).get('python', {}).get('module_files', {})
        java_modules = writer_result.get('code_outputs', {}).get('java', {}).get('module_files', {})
        cpp_modules = writer_result.get('code_outputs', {}).get('cpp', {}).get('module_files', {})
        test_stubs = writer_result.get('test_stubs', {})

        print(f"  Python Modules: {list(python_modules.keys())}")
        print(f"  Java Modules: {list(java_modules.keys())}")
        print(f"  C++ Modules: {list(cpp_modules.keys())}")
        print(f"  Test Stubs: {list(test_stubs.keys())}\n")

        if python_modules:
            first_module = next(iter(python_modules))
            print(f"Sample from {first_module}:\n")
            print(python_modules[first_module][:400] + "...\n")
    except Exception as e:
        print(f"Writer Error: {str(e)}")
        return

    print("=" * 70)
    print("Pipeline Complete")
    print("=" * 70)
    print("All agents have processed the input successfully.")
    print("Output is ready for ImproverAgent or LangGraph coordinator.")


if __name__ == "__main__":
    main()
