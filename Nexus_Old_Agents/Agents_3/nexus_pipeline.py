# # nexus_pipeline.py
# # Project Nexus Orchestrator + Streamlit Interface
# # ------------------------------------------------
# # Flow:
# # RAGManager → DynamicPromptNode → ReaderAgent → WriterAgent → ImproverNode
# # Displays all outputs sequentially in Streamlit.

# import os
# import json
# import time
# import streamlit as st
# from typing import Optional

# from rag_manager import RAGManager
# from dynamic_node_prompt import DynamicPromptNode
# from llm_validator import LLMValidator
# from reader_agent import ReaderAgent
# from writer_agent import WriterAgent
# from improver_agent import ImproverNode
# from langchain_openai import AzureChatOpenAI


# # -----------------------------------------------------------
# # Utility: Create the LLM Client
# # -----------------------------------------------------------
# def make_llm_client() -> AzureChatOpenAI:
#     """Initialize AzureChatOpenAI using environment variables."""
#     return AzureChatOpenAI(
#         api_key=os.getenv("AZURE_OPENAI_API_KEY"),
#         azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
#         deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
#         api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
#         temperature=0.7
#     )


# # -----------------------------------------------------------
# # Main Orchestrator Pipeline
# # -----------------------------------------------------------
# def run_pipeline(user_query: str, rag_persist_dir: str = "./rag_memory", code_output_dir: str = "./generated_code"):
#     """
#     Executes the full multi-agent Nexus pipeline with Streamlit UI feedback.
#     """
#     st.title("🧠 Project Nexus Orchestrator Dashboard")

#     st.header("🔹 Step 1: User Query")
#     st.write(user_query)

#     # Initialize all required components
#     llm_client = make_llm_client()
#     rag = RAGManager(persist_dir=rag_persist_dir)
#     validator = LLMValidator(llm_client)
#     dp_node = DynamicPromptNode(rag)
#     reader = ReaderAgent(llm_client=llm_client, validator=validator)
#     writer = WriterAgent(llm_client=llm_client, validator=validator, base_output_dir=code_output_dir)
#     improver = ImproverNode(rag)

#     # -------------------------------------------------------
#     # Step 2: RAG Memory Fetch
#     # -------------------------------------------------------
#     st.header("🔹 Step 2: Fetching Context from RAG Memory")
#     retrieved_contexts = rag.fetch_context(user_query, k=3)
#     if retrieved_contexts:
#         for i, ctx in enumerate(retrieved_contexts, 1):
#             with st.expander(f"Memory Block {i} (Similarity: {ctx['similarity']:.3f})"):
#                 st.json(json.loads(ctx["text"]))
#     else:
#         st.warning("No previous contextual memory found. Using default instructions.")

#     # -------------------------------------------------------
#     # Step 3: Generate Dynamic Prompt
#     # -------------------------------------------------------
#     st.header("🔹 Step 3: Dynamic Prompt Generation")
#     enhanced_prompt = dp_node.generate_prompt(user_query, k=3)
#     st.code(enhanced_prompt, language="markdown")

#     # -------------------------------------------------------
#     # Step 4: ReaderAgent - Architecture Planning
#     # -------------------------------------------------------
#     st.header("🔹 Step 4: Reader Agent (System Planning)")
#     with st.spinner("Generating system architecture plan..."):
#         plan_result = reader.plan_from_prompt(enhanced_prompt, instruction=user_query)

#     if not plan_result.get("success"):
#         st.error("❌ ReaderAgent failed to produce a valid plan.")
#         st.json(plan_result)
#         return plan_result

#     plan = plan_result["plan"]
#     st.success("✅ ReaderAgent successfully generated a valid plan.")
#     st.json(plan)

#     # -------------------------------------------------------
#     # Step 5: WriterAgent - Code Generation
#     # -------------------------------------------------------
#     st.header("🔹 Step 5: Writer Agent (Code Generation)")
#     with st.spinner("Generating modular code for components..."):
#         write_result = writer.write_system_code(plan)

#     if write_result.get("status") != "success":
#         st.error("❌ WriterAgent failed to generate code.")
#         st.json(write_result)
#         return write_result

#     st.success("✅ Code generation completed successfully.")
#     for f in write_result.get("files", []):
#         fpath = os.path.join(write_result["output_dir"], f)
#         with st.expander(f"📄 {f}"):
#             try:
#                 with open(fpath, "r", encoding="utf-8") as file:
#                     st.code(file.read(), language="python")
#             except Exception:
#                 st.write("(Unable to read file contents.)")

#     # -------------------------------------------------------
#     # Step 6: ImproverNode - Feedback Assimilation
#     # -------------------------------------------------------
#     st.header("🔹 Step 6: Improver Node (Memory Assimilation)")
#     with st.spinner("Analyzing outputs and updating RAG memory..."):
#         improver_result = improver.assimilate_and_store(
#             reader_result=plan_result,
#             writer_result=write_result,
#             validator_report=plan_result.get("validation_report", {}),
#             user_query=user_query,
#             llm_used="gpt-4o-mini",
#             embedding_model="sentence-transformers/all-MiniLM-L6-v2",
#             framework=plan.get("framework", "LangGraph")
#         )

#     if improver_result.get("status") == "ok":
#         st.success("✅ RAG memory updated successfully.")
#     else:
#         st.warning("⚠️ Improver encountered an issue during assimilation.")

#     st.json(improver_result)

#     # -------------------------------------------------------
#     # Step 7: Final Summary
#     # -------------------------------------------------------
#     st.header("📊 Pipeline Summary")
#     summary = {
#         "user_query": user_query,
#         "framework": plan.get("framework"),
#         "language": plan.get("language"),
#         "generated_files": write_result.get("files", []),
#         "output_dir": write_result.get("output_dir"),
#         "alignment_status": improver_result.get("status")
#     }
#     st.json(summary)

#     return summary


# # -----------------------------------------------------------
# # Streamlit Entry Point
# # -----------------------------------------------------------
# def main():
#     st.sidebar.title("⚙️ Nexus Pipeline Control")
#     user_query = st.sidebar.text_area("Enter your task prompt:", placeholder="e.g. Build a LangGraph chatbot system")
#     run_button = st.sidebar.button("🚀 Run Pipeline")

#     if run_button and user_query.strip():
#         result = run_pipeline(user_query)
#         st.sidebar.success("Pipeline executed successfully.")
#     else:
#         st.sidebar.info("Enter a prompt and click 'Run Pipeline' to start.")


# if __name__ == "__main__":
#     main()








# nexus_pipeline.py (stable interactive version)
import os
import json
import streamlit as st

from rag_manager import RAGManager
from dynamic_node_prompt import DynamicPromptNode
from llm_validator import LLMValidator
from reader_agent import ReaderAgent
from writer_agent import WriterAgent
from improver_agent import ImproverNode
from langchain_openai import AzureChatOpenAI


def make_llm_client() -> AzureChatOpenAI:
    return AzureChatOpenAI(
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        temperature=0.7
    )


# Initialize once globally
if "initialized" not in st.session_state:
    st.session_state.initialized = True
    st.session_state.llm = make_llm_client()
    st.session_state.rag = RAGManager()
    st.session_state.validator = LLMValidator(st.session_state.llm)
    st.session_state.dp_node = DynamicPromptNode(st.session_state.rag)
    st.session_state.reader = ReaderAgent(st.session_state.llm, st.session_state.validator)
    st.session_state.writer = WriterAgent(st.session_state.llm, st.session_state.validator)
    st.session_state.improver = ImproverNode(st.session_state.rag)

    # State variables
    st.session_state.enhanced_prompt = None
    st.session_state.plan_result = None
    st.session_state.write_result = None
    st.session_state.feedback_saved = False


# ----------------------------------------------
# Streamlit UI
# ----------------------------------------------
st.title("🧠 Project Nexus Interactive Pipeline")

# Step 1: User Query
user_query = st.text_area("Enter your task:", placeholder="Build an agent that generates investment memos in QA")

if st.button("Generate Dynamic Prompt"):
    if user_query.strip():
        rag = st.session_state.rag
        dp_node = st.session_state.dp_node
        st.session_state.enhanced_prompt = dp_node.generate_prompt(user_query, k=3)
        st.session_state.user_query = user_query
        st.success("Enhanced prompt generated successfully.")
    else:
        st.warning("Please enter a task before continuing.")

if st.session_state.enhanced_prompt:
    st.subheader("🔹 Enhanced Dynamic Prompt")
    st.code(st.session_state.enhanced_prompt, language="markdown")

    # Step 2: Framework Selection
    st.subheader("🔹 Choose Framework (optional)")
    framework_choice = st.selectbox(
        "Select framework (or Auto-pick):",
        ["Auto-pick", "LangGraph", "CrewAI", "AutoGen"],
        key="framework_choice"
    )

    if st.button("Run Reader Agent"):
        reader = st.session_state.reader
        selected_framework = None if framework_choice == "Auto-pick" else framework_choice
        st.session_state.plan_result = reader.plan_from_prompt(
            st.session_state.enhanced_prompt,
            framework=selected_framework,
            instruction=user_query
        )

if st.session_state.plan_result:
    plan_result = st.session_state.plan_result
    if plan_result.get("success"):
        st.success("✅ ReaderAgent generated a valid plan.")
        st.json(plan_result["plan"])

        if st.button("Run Writer Agent"):
            writer = st.session_state.writer
            with st.spinner("Generating code..."):
                write_result = writer.write_system_code(plan_result["plan"])
                st.session_state.write_result = write_result
    else:
        st.error("❌ ReaderAgent failed to produce a plan.")
        st.json(plan_result)

if st.session_state.write_result:
    write_result = st.session_state.write_result
    st.success("✅ Code generated successfully.")
    for fname in write_result.get("files", []):
        path = os.path.join(write_result["output_dir"], fname)
        with st.expander(f"📄 {fname}"):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    st.code(f.read(), language="python")
            except Exception:
                st.text("(Unable to read file contents.)")

    # Step 4: Feedback & Assimilation
    st.subheader("🔹 Provide Feedback Before Saving Insights")
    user_feedback = st.text_area("Your feedback (optional):", key="feedback_text")
    consent_store = st.checkbox("✅ I consent to store feedback & results in memory (RAG).", key="consent_box")

    if st.button("Assimilate Feedback into RAG"):
        if not consent_store:
            st.warning("Please check the consent box to store your feedback.")
        else:
            improver = st.session_state.improver
            with st.spinner("Analyzing feedback and updating RAG memory..."):
                result = improver.assimilate_and_store(
                    reader_result=st.session_state.plan_result,
                    writer_result=st.session_state.write_result,
                    validator_report=plan_result.get("validation_report", {}),
                    user_query=st.session_state.user_query,
                    user_feedback=user_feedback.strip(),
                    framework=plan_result["plan"].get("framework", None),
                    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
                )
            st.session_state.feedback_saved = True
            st.success("✅ Feedback stored successfully in RAG.")
            st.json(result)

# Final summary only if all done
if st.session_state.feedback_saved:
    st.header("📊 Pipeline Summary")
    st.json({
        "user_query": st.session_state.user_query,
        "framework": st.session_state.plan_result["plan"].get("framework"),
        "files": st.session_state.write_result.get("files", []),
        "feedback": st.session_state.feedback_saved
    })
