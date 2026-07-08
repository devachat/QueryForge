import os
import time
from typing import List, Dict, Any
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate

class GroqLLM:
    """Manages chat inference through the Groq LLaMA models"""
    
    def __init__(self, model_name: str = "llama-3.3-70b-versatile", api_key: str = None):
        """
        Initialize Groq LLM
        
        Args:
            model_name: Groq model name
            api_key: Groq API key (or set GROQ_API_KEY environment variable)
        """
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        
        if not self.api_key:
            raise ValueError("Groq API key is required. Set GROQ_API_KEY environment variable or pass api_key parameter.")
        
        self.llm = ChatGroq(
            groq_api_key=self.api_key,
            model_name=self.model_name,
            temperature=0.1,
            max_tokens=1024
        )
        print(f"Initialized Groq LLM with model: {self.model_name}")

    def generate_response(self, query: str, context: str) -> str:
        """Generate response using prompt templates and structured context"""
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""You are a helpful AI assistant. Use the following context to answer the question accurately and concisely.

Context:
{context}

Question: {question}

Answer:"""
        )
        formatted_prompt = prompt_template.format(context=context, question=query)
        try:
            messages = [HumanMessage(content=formatted_prompt)]
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"Error generating response: {str(e)}"

class AdvancedRAGPipeline:
    """Combines document retrieval and Groq LLM responses with citations"""
    
    def __init__(self, retriever, llm: GroqLLM):
        self.retriever = retriever
        self.llm = llm
        self.history = []

    def query(self, question: str, top_k: int = 5, min_score: float = 0.2, stream: bool = False, summarize: bool = False) -> Dict[str, Any]:
        """Query the advanced RAG pipeline"""
        # 1. Retrieve relevant documents
        results = self.retriever.retrieve(question, top_k=top_k, score_threshold=min_score)
        
        if not results:
            answer = "No relevant context found in the handbook."
            sources = []
            context = ""
        else:
            context = "\n\n".join([doc['content'] for doc in results])
            sources = [{
                'source': doc['metadata'].get('source_file', doc['metadata'].get('source', 'unknown')),
                'page': doc['metadata'].get('page', 'unknown'),
                'score': doc['similarity_score'],
                'preview': doc['content'][:120] + '...'
            } for doc in results]
            
            # Form prompt and run LLM
            prompt = f"""Use the following context to answer the question concisely.\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"""
            
            if stream:
                print("Streaming answer:")
                for i in range(0, len(prompt), 80):
                    print(prompt[i:i+80], end='', flush=True)
                    time.sleep(0.02)
                print()
                
            try:
                response = self.llm.llm.invoke([prompt])
                answer = response.content
            except Exception as e:
                answer = f"Error: {e}"

        # Form citations
        citations = [f"[{i+1}] {src['source']} (page {src['page']})" for i, src in enumerate(sources)]
        answer_with_citations = answer + "\n\nCitations:\n" + "\n".join(citations) if citations else answer

        # Handle summary option
        summary = None
        if summarize and answer and results:
            summary_prompt = f"Summarize the following answer in 2 sentences:\n{answer}"
            try:
                summary_resp = self.llm.llm.invoke([summary_prompt])
                summary = summary_resp.content
            except Exception as e:
                summary = f"Error: {e}"

        record = {
            'question': question,
            'answer': answer_with_citations,
            'sources': sources,
            'summary': summary
        }
        self.history.append(record)

        return {
            'question': question,
            'answer': answer,
            'answer_with_citations': answer_with_citations,
            'sources': sources,
            'summary': summary,
            'history': self.history
        }
