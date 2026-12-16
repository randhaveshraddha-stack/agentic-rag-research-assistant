"""Web Search Tool

Uses Tavily API for web search capabilities.
Provides search functionality with result ranking and content extraction.
"""

import os
import json
import requests
from typing import List, Dict, Any, Optional
from pathlib import Path


class WebSearchTool:
    """Tool for searching the web using Tavily API."""
    
    def __init__(self, api_key: str = None, max_results: int = 5):
        self.api_key = api_key or os.getenv("TAVILY_API_KEY")
        self.max_results = max_results
        self.base_url = "https://api.tavily.com/search"
        
        if not self.api_key:
            print("Warning: TAVILY_API_KEY not set, web search will be disabled")
            
    def search(self, query: str, include_domains: List[str] = None, 
               exclude_domains: List[str] = None) -> List[Dict[str, Any]]:
        """Search the web for the given query using Tavily.
        
        Args:
            query: Search query string
            include_domains: Optional list of domains to include
            exclude_domains: Optional list of domains to exclude
            
        Returns:
            List of search results with title, url, content, etc.
        """
        if not self.api_key:
            return []
            
        try:
            params = {
                "api_key": self.api_key,
                "query": query,
                "max_results": self.max_results,
            }
            if include_domains:
                params["include_domains"] = ",".join(include_domains)
            if exclude_domains:
                params["exclude_domains"] = ",".join(exclude_domains)
                
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            results = []
            for result in data.get("results", []):
                results.append({
                    "title": result.get("title", ""),
                    "url": result.get("url", ""),
                    "content": result.get("content", ""),
                    "score": result.get("score", 0.0),
                    "publish_date": result.get("publish_date", "")
                })
            
            return results
            
        except Exception as e:
            print(f"Web search error: {e}")
            return []
    
    def search_with_context(self, query: str, include_domains: List[str] = None) -> Dict[str, Any]:
        """Search the web and return enriched context.
        
        Args:
            query: Search query string
            include_domains: Optional list of domains to include
            
        Returns:
            Dict with 'results' and 'search_metadata'
        """
        results = self.search(query, include_domains)
        return {
            "results": results,
            "search_metadata": {
                "query": query,
                "total_results": len(results),
                "api_used": "Tavily"
            }
        }