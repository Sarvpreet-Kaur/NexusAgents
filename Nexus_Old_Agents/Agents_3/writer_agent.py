import os
import json
import time
from datetime import datetime
from typing import Dict, Any, Optional
from llm_validator import LLMValidator


class WriterAgent:
    """
    Writer Agent (Autonomous Code Constructor)
    ------------------------------------------
    - Takes a validated system plan from the ReaderAgent
    - Generates modular and runnable code for each component
    - Builds an orchestrator (main.py) based on the framework
    - Validates code structure and logic using LLMValidator
    - Saves generated code files in a timestamped subfolder
    """

    SUPPORTED_FRAMEWORKS = ["LangGraph", "CrewAI", "AutoGen", "LlamaIndex"]
    SUPPORTED_LANGUAGES = ["Python", "JavaScript"]

    def __init__(
        self,
        llm_client,
        validator: LLMValidator,
        base_output_dir: str = "./generated_code",
        auto_save: bool = True,
        max_retries: int = 2,
        retry_delay: float = 0.8
    ):
        self.llm = llm_client
        self.validator = validator
        self.base_output_dir = base_output_dir
        self.auto_save = auto_save
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Ensure base directory exists
        os.makedirs(self.base_output_dir, exist_ok=True)

        # Create a timestamped subfolder for the new system
        timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        self.output_dir = os.path.join(self.base_output_dir, f"GeneratedSystem_{timestamp}")
        os.makedirs(self.output_dir, exist_ok=True)

    def _build_component_prompt(self, component_name: str, details: Dict[str, Any], plan: Dict[str, Any]) -> str:
        """
        Construct the LLM prompt that defines what code to generate for each component.
        """
        framework = plan.get("framework", "LangGraph")
        language = plan.get("language", "Python")
        llm_model = plan.get("llm", "Unknown")
        embedding_model = plan.get("embedding_model", "None")

        return f"""
You are the Writer Agent, a senior {language} developer.

Your task is to implement the following component as part of an autonomous system.

Component Information:
- Name: {component_name}
- Description: {details.get('description', 'N/A')}
- Inputs: {details.get('inputs', [])}
- Outputs: {details.get('outputs', [])}
- Dependencies: {details.get('dependencies', [])}

System Context:
- Framework: {framework}
- Language: {language}
- LLM Model: {llm_model}
- Embedding Model: {embedding_model}

Guidelines:
1. Write clear, modular, executable {language} code.
2. Include helpful docstrings and type hints.
3. Follow the conventions of the selected framework.
4. Handle errors gracefully where necessary.
5. Return valid {language} code only, without explanations or markdown.
""".strip()

    def _generate_component_code(self, component_name: str, details: Dict[str, Any], plan: Dict[str, Any]) -> str:
        """
        Generate code for a single component using the LLM, validating it after each attempt.
        """
        prompt = self._build_component_prompt(component_name, details, plan)
        attempts = 0
        last_error = None

        while attempts <= self.max_retries:
            attempts += 1
            print(f"Generating code for component: {component_name} (Attempt {attempts})")

            try:
                llm_resp = self.llm.invoke(prompt)
                content = getattr(llm_resp, "content", None) or getattr(llm_resp, "text", None) or str(llm_resp)
                code = content.strip()

                # Validate the generated code using LLMValidator
                validation = self.validator.validate_response(
                    response_text=code,
                    expected_schema=None,
                    instruction=f"Code validation for {component_name}",
                    require_json=False,
                    run_llm_check=True
                )

                if validation.get("status") == "fail":
                    print(f"Validation failed for {component_name}. Retrying...")
                    time.sleep(self.retry_delay)
                    continue

                print(f"Code for {component_name} generated successfully.")
                return code

            except Exception as e:
                last_error = str(e)
                print(f"Error generating code for {component_name}: {last_error}")
                time.sleep(self.retry_delay)
                continue

        raise RuntimeError(f"Unable to generate valid code for component: {component_name}. Last error: {last_error}")

    def _generate_main_orchestrator(self, plan: Dict[str, Any]) -> str:
        """
        Build the main orchestrator script (main.py) that connects all generated components.
        """
        framework = plan.get("framework", "LangGraph").lower()
        components = list(plan.get("components", {}).keys())

        if not components:
            return "# No components defined in the provided plan.\n"

        if framework == "langgraph":
            lines = [
                "# Auto-generated LangGraph Orchestrator",
                "from langgraph.graph import StateGraph, END",
                "",
                "# Create a new LangGraph state graph",
                "graph = StateGraph()",
                ""
            ]

            # Import each component and add it as a node
            for comp in components:
                safe_name = comp.lower()
                lines.append(f"from {safe_name} import {comp}")
                lines.append(f'graph.add_node("{comp}", {comp})')

            # Connect components in sequence
            for i in range(len(components) - 1):
                lines.append(f'graph.add_edge("{components[i]}", "{components[i+1]}")')

            # Set entry and exit points
            lines.append(f'graph.set_entry_point("{components[0]}")')
            lines.append(f'graph.add_edge("{components[-1]}", END)')
            lines.append("")
            lines.append("if __name__ == '__main__':")
            lines.append("    result = graph.run({'input': 'start'})")
            lines.append("    print(result)")

            return "\n".join(lines)

        # Default orchestration structure for other frameworks
        return f"# Orchestrator template for {framework}\n# Implementation required.\n"

    def write_system_code(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate all components and orchestrator files, then save them to disk.
        """
        if "components" not in plan:
            raise ValueError("The plan is missing the 'components' key.")

        framework = plan.get("framework", "LangGraph")
        language = plan.get("language", "Python")

        print(f"Starting system generation for framework: {framework}, language: {language}")

        generated_files = {}

        # Generate code for each component
        for comp_name, details in plan["components"].items():
            code = self._generate_component_code(comp_name, details, plan)
            filename = f"{comp_name.lower()}.py"
            filepath = os.path.join(self.output_dir, filename)
            generated_files[filename] = code

            if self.auto_save:
                with open(filepath, "w", encoding="utf-8") as file:
                    file.write(code)
                print(f"Saved {filename} in {self.output_dir}")

        # Generate orchestrator file
        main_code = self._generate_main_orchestrator(plan)
        generated_files["main.py"] = main_code

        if self.auto_save:
            with open(os.path.join(self.output_dir, "main.py"), "w", encoding="utf-8") as file:
                file.write(main_code)
            print(f"Saved main.py in {self.output_dir}")

        print("Code generation completed successfully.")
        return {"status": "success", "output_dir": self.output_dir, "files": list(generated_files.keys())}
