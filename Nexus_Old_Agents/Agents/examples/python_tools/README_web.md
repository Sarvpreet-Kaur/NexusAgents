# Imports Section
    1) requests: make API calls to Google Search and Ollama.
    2) json : Parse and generate JSON data since it goes like API->LLM->O/P.
    3) re : to extract text from irregular JSON format.
    4) threading->lock : just to put lock in multiple threads so they dont interfere therefore Single-threaded.

# GoogleSearchProvider
    1)It stores the Google API credentials and endpoint.
    2)We will have parameters which Goolge search API requires like key, search_engine_id, query, number of search results upto 10.
    3) taking response from the web and converting it to JSON format.
    {
        title:.............. or ''
        url  :.............. or ''
        snippet:............ or ''
    }

# LocalOllamaLLM
    1) will manage Ollama interactions 
    2) Issue was Ollama wasn't thread safe - causes Incosistency at multithreading hence we have to forcefully lock() ourselves and do the steps sequentially. 
    3) we request for LLM with less random summary so that agent processes consistent but not linear data. We take 0.9 of our total tokens and just limit the data to 1000 words.
    4) We put a lock ont the current request , 2 minutes waiting for response
    and extract text response from JSON response we get from Ollama.

# **WebSearchAgent** -> Main "Conductor" of the agent
    1) Joins the search_Provider and LLM
    2) We are also using the classic Dependency Injection which simply means instead of changing our 'Conductor' we just have to change its tools,
    i.e the search agent and llm when we feel necessary. thereby making it easier to integrate Nexus.
    3) 3-Levels of strictness to reduce Hallucination , if still fails return some fallback result.
    4) RAG usage: Format->make prompt->Generate result->Parse/summarise in JSON.
    5) removing the response if there are some common phrases which may hallucinate the LLM:
        
        i) {"according to my knowledge","based on my training", "I know that"} :
        LLM using training data.
        LLM not using search results rather telling what its already know.

        ii) {"typically","generally","usually","commonly"} :
        They describe patterns and not facts, "usually are" instead of the correct current search results say.

        iii)  {"in most cases"} :
        Describes that the LLM is falling back to probabilistic reasoning from training data.

        
