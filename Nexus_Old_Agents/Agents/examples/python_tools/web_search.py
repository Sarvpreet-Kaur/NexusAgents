import requests
import json
import re
from threading import Lock


class GoogleSearchProvider:
    def __init__(self, api_key: str, search_engine_id: str):
        self.api_key = api_key
        self.search_engine_id = search_engine_id
        self.base_url = "https://www.googleapis.com/customsearch/v1"
    
    def search(self, query: str, top_k: int = 5) -> list:
        params = {
            'key': self.api_key,
            'cx': self.search_engine_id,
            'q': query,
            'num': min(top_k, 10)
        }
        
        response = requests.get(self.base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        return [
            {
                'title': item.get('title', ''),
                'url': item.get('link', ''),
                'snippet': item.get('snippet', '')
            }
            for item in data.get('items', [])
        ]


class LocalOllamaLLM:
    def __init__(self, model: str = "mistral"):
        self.model = model
        self._lock = Lock()
    
    def generate(self, prompt: str) -> str:
        payload = {
            'model': self.model,
            'prompt': prompt,
            'stream': False,
            'options': {
                'temperature': 0.3,
                'top_p': 0.9,
                'num_predict': 1000
            }
        }
        
        with self._lock:
            response = requests.post(
                'http://localhost:11434/api/generate',
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            return response.json().get('response', '')


class WebSearchAgent:
    def __init__(self, google_api_key: str, search_engine_id: str, ollama_model: str = "mistral"):
        self.search_provider = GoogleSearchProvider(google_api_key, search_engine_id)
        self.llm_provider = LocalOllamaLLM(ollama_model)

    def search_and_summarize(self, query: str, top_k: int = 5) -> dict:
        try:
            search_results = self.search_provider.search(query, top_k)
            
            if not search_results:
                return self._empty_result(query)
            
            for strictness_level in [1, 2, 3]:
                summary_data = self._summarize_with_llm(query, search_results, strictness_level)
                if summary_data and self._is_response_grounded(summary_data, search_results):
                    return {
                        "success": True,
                        "query": query,
                        "summary": summary_data["summary"],
                        "main_points": summary_data["main_points"],
                        "key_findings": summary_data["key_findings"],
                        "sources_verified": True
                    }
            
            return self._empty_result(query, "Could not generate grounded summary from search results")
            
        except Exception:
            return self._empty_result(query)

    def _summarize_with_llm(self, query: str, results: list, strictness: int = 1) -> dict:
        formatted_results = self._format_for_llm(results)
        prompt = self._create_anti_hallucination_prompt(query, formatted_results, strictness)
        
        try:
            llm_response = self.llm_provider.generate(prompt)
            parsed_data = self._parse_llm_response(llm_response)
            return parsed_data
        except:
            return None

    def _format_for_llm(self, results: list) -> str:
        formatted = []
        for i, result in enumerate(results, 1):
            formatted.append(
                f"RESULT {i}:\n"
                f"Title: {result.get('title', '')}\n"
                f"Content: {result.get('snippet', '')}\n"
            )
        return "\n".join(formatted)

    def _create_anti_hallucination_prompt(self, query: str, formatted_results: str, strictness: int) -> str:
        base_prompt = f"""
CRITICAL INSTRUCTIONS FOR NEXUS AI SUBAGENT:

YOU MUST FOLLOW THESE RULES:
1. USE ONLY THE PROVIDED SEARCH RESULTS BELOW
2. DO NOT USE ANY PRIOR KNOWLEDGE OR TRAINING DATA
3. IF INFORMATION IS MISSING FROM RESULTS, SAY "The search results do not contain information about [topic]"
4. DO NOT INVENT, SPECULATE, OR GUESS
5. ONLY SUMMARIZE WHAT IS ACTUALLY IN THE RESULTS

QUERY: {query}

SEARCH RESULTS:
{formatted_results}
"""
        
        if strictness == 1:
            return base_prompt + """
YOUR TASK: Summarize ONLY the information present in the search results above.

Respond with valid JSON:
{
  "summary": "Summary using ONLY the search results...",
  "main_points": ["point1", "point2", "point3", "point4", "point5"],
  "key_findings": ["finding1", "finding2", "finding3"]
}
"""
        elif strictness == 2:
            return base_prompt + """
STRICTER REQUIREMENTS:
- Every sentence in your summary MUST be directly supported by the search results
- If you cannot find specific information in the results, omit it entirely
- Do not make any inferences or connections not explicitly in the results

Respond with valid JSON:
{
  "summary": "Direct summary from search results only...",
  "main_points": ["point1", "point2", "point3"],
  "key_findings": ["finding1", "finding2"]
}
"""
        else:
            return base_prompt + """
MAXIMUM STRICTNESS - ZERO HALLUCINATION:
- Extract and rephrase ONLY what is explicitly stated in the search results
- If the results are contradictory, acknowledge the contradiction
- If information is incomplete, state what IS available from the results
- ABSOLUTELY NO ADDITIONAL INFORMATION

Respond with valid JSON:
{
  "summary": "Strict extraction from provided sources...",
  "main_points": ["point1", "point2"],
  "key_findings": ["finding1"]
}
"""

    def _parse_llm_response(self, llm_response: str) -> dict:
        try:
            data = json.loads(llm_response.strip())
            return {
                "summary": data.get("summary", ""),
                "main_points": data.get("main_points", []),
                "key_findings": data.get("key_findings", [])
            }
        except:
            pass
        
        json_match = re.search(r'\{[^{}]*\}', llm_response, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return {
                    "summary": data.get("summary", ""),
                    "main_points": data.get("main_points", []),
                    "key_findings": data.get("key_findings", [])
                }
            except:
                pass
        
        return None

    def _is_response_grounded(self, parsed_data: dict, search_results: list) -> bool:
        if not parsed_data:
            return False
            
        try:
            response_text = (
                parsed_data.get("summary", "") + " " +
                " ".join(parsed_data.get("main_points", [])) + " " +
                " ".join(parsed_data.get("key_findings", []))
            ).lower()
            
            source_text = " ".join([
                f"{result.get('title', '')} {result.get('snippet', '')}".lower()
                for result in search_results
            ])
            
            hallucination_indicators = [
                "according to my knowledge",
                "based on my training", 
                "I know that",
                "typically",
                "generally",
                "usually",
                "in most cases",
                "commonly"
            ]
            
            if any(indicator in response_text for indicator in hallucination_indicators):
                return False
            
            source_words = set([word for word in source_text.split() if len(word) > 4])
            response_words = set([word for word in response_text.split() if len(word) > 4])
            
            overlapping = source_words.intersection(response_words)
            
            return len(overlapping) >= 5 and len(response_text.strip()) > 50
            
        except:
            return False

    def _empty_result(self, query: str, reason: str = "") -> dict:
        return {
            "success": False,
            "query": query,
            "summary": "",
            "main_points": [],
            "key_findings": [],
            "error_reason": reason
        }


def create_web_search_agent(google_api_key: str, search_engine_id: str, ollama_model: str = "mistral") -> WebSearchAgent:
    return WebSearchAgent(google_api_key, search_engine_id, ollama_model)


if __name__ == "__main__":
    agent = create_web_search_agent(
        google_api_key="AIzaSyAdcmYtUyCYsmdsz4sHmw1SMjaAOPwI0zc",
        search_engine_id="43db05012c0e14a02",
        ollama_model="mistral"
    )
    
    result = agent.search_and_summarize("What is the current market value of INR in global market?", top_k=5)
    
    print(json.dumps(result, indent=2))