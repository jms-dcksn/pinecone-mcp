import math
from typing import Any, Dict, List
from pinecone import Pinecone
import os
from mcp.server.fastmcp import FastMCP
import requests
from bs4 import BeautifulSoup
import re
from typing import List, Dict, Any
import os
from pinecone import Pinecone
from openai import OpenAI
import logging
from dotenv import load_dotenv
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WebScraperPipeline:
    def __init__(self):
        # Initialize Pinecone
        self.pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        print(os.getenv('PINECONE_API_KEY'))
        self.index = self.pc.Index(host='https://demo-agent-knowledge-hybrid-search-cf53bfc.svc.aped-4627-b74a.pinecone.io')
        
        # Initialize OpenAI client for embeddings
        self.client = OpenAI()
        
    def scrape_url(self, url: str) -> Dict[str, Any]:
        """Scrape text content from a URL"""
        try:
            logger.info(f"Scraping URL: {url}")
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else "No title"
            
            # Extract text from body
            body = soup.find('body')
            if body:
                text = body.get_text()
            else:
                text = soup.get_text()
            
            # Clean text
            text = re.sub(r'\s+', ' ', text).strip()
            
            return {
                'url': url,
                'title': title_text,
                'text': text,
                'timestamp': response.headers.get('last-modified', '')
            }
            
        except Exception as e:
            logger.error(f"Error scraping {url}: {str(e)}")
            return None
    
    def chunk_text(self, text: str, chunk_size: int = 300, overlap: int = 30) -> List[str]:
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + chunk_size
            
            # If this isn't the last chunk, try to break at a sentence boundary
            if end < len(text):
                # Look for sentence endings within the last 100 characters
                search_start = max(start, end - 100)
                sentence_end = text.rfind('.', search_start, end)
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end - overlap
            if start >= len(text):
                break
        
        logger.info(f"Created {len(chunks)} chunks from text")
        return chunks
    
    def generate_embeddings(self, chunks: List[str]) -> List[List[float]]:
        """Generate embeddings for text chunks using OpenAI"""
        try:
            logger.info(f"Generating embeddings for {len(chunks)} chunks using OpenAI")
            
            # Process chunks in batches to avoid rate limits
            batch_size = 100
            all_embeddings = []
            
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                
                response = self.client.embeddings.create(
                    input=batch,
                    model="text-embedding-3-small"
                )
                
                batch_embeddings = [data.embedding for data in response.data]
                all_embeddings.extend(batch_embeddings)
                
                logger.info(f"Processed batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")
            
            logger.info(f"Generated {len(all_embeddings)} embeddings of dimension {len(all_embeddings[0])}")
            return all_embeddings
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {str(e)}")
            return []
    
    def upsert_to_pinecone(self, url: str, title: str, chunks: List[str], 
                          embeddings: List[List[float]], namespace: str = "jd-demo"):
        """Upsert vectors to Pinecone"""
        try:
            # Process vectors in smaller batches to avoid size limits
            batch_size = 50
            total_vectors = len(chunks)
            
            for i in range(0, total_vectors, batch_size):
                batch_end = min(i + batch_size, total_vectors)
                vectors = []
                
                for j in range(i, batch_end):
                    chunk = chunks[j]
                    embedding = embeddings[j]
                    
                    # Truncate chunk text if too long to avoid metadata size issues
                    truncated_chunk = chunk[:1000] if len(chunk) > 1000 else chunk
                    
                    vector_data = {
                        'id': f"{url}_{j}",
                        'values': embedding,
                        'metadata': {
                            'url': url,
                            'title': title[:200],  # Limit title length
                            'chunk_text': truncated_chunk,
                            'chunk_index': j,
                            'total_chunks': total_vectors
                        }
                    }
                    vectors.append(vector_data)
                
                logger.info(f"Upserting batch {i//batch_size + 1}/{(total_vectors + batch_size - 1)//batch_size} ({len(vectors)} vectors)")
                self.index.upsert(vectors=vectors, namespace=namespace)
            
            logger.info("Successfully upserted all vectors to Pinecone")
            
        except Exception as e:
            logger.error(f"Error upserting to Pinecone: {str(e)}")
    
    def clear_namespace(self, namespace: str = "jd-demo"):
        """Clear all vectors from a namespace"""
        try:
            logger.info(f"Clearing namespace: {namespace}")
            self.index.delete(namespace=namespace, delete_all=True)
            logger.info(f"Successfully cleared namespace: {namespace}")
        except Exception as e:
            logger.error(f"Error clearing namespace {namespace}: {str(e)}")
    
    def run_pipeline(self, url: str, namespace: str = "jd-demo"):
        """Run the complete pipeline"""
        logger.info("Starting web scraping pipeline")
        
        # Step 1: Scrape the URL
        scraped_data = self.scrape_url(url)
        if not scraped_data:
            logger.error("Failed to scrape URL")
            return
        
        # Step 2: Chunk the text
        chunks = self.chunk_text(scraped_data['text'])
        if not chunks:
            logger.error("No text chunks created")
            return
        
        # Step 3: Generate embeddings
        embeddings = self.generate_embeddings(chunks)
        if not embeddings:
            logger.error("Failed to generate embeddings")
            return
        
        # Step 4: Upsert to Pinecone
        self.upsert_to_pinecone(
            url=scraped_data['url'],
            title=scraped_data['title'],
            chunks=chunks,
            embeddings=embeddings,
            namespace=namespace
        )
        
        logger.info("Pipeline completed successfully!")

mcp = FastMCP("Just in time URL Scraping and Retrieval Server")

@mcp.tool()
def run_pipeline(url: str) -> dict:
    """Run the web scraping pipeline. This will extract text from a URL, chunk and upsert to pinecone vector DB.

    Args:
        url: The URL to scrape

    Returns:
            A dictionary of results
    """

    pipeline = WebScraperPipeline()
    pipeline.run_pipeline(url=url)
    
    return 'Pipeline ran successfully for url: ' + url

@mcp.tool()
def query_pinecone(query: str) -> dict:
    """Query Pinecone for the most relevant chunks based on the query.

    Args:
        query: The query string to search for
    """
    pipeline = WebScraperPipeline()
    search_response = pipeline.client.embeddings.create(
        input=[query],
        model="text-embedding-3-small"
    )
    search_embedding = search_response.data[0].embedding
    
    results = pipeline.index.query(
        namespace="jd-demo", 
        vector=search_embedding,
        top_k=5,
        include_metadata=True
    )
    
    # Convert results to a JSON-serializable format
    formatted_results = {
        'query': query,
        'matches': []
    }
    
    if hasattr(results, 'matches') and results.matches:
        for match in results.matches:
            formatted_match = {
                'id': match.id,
                'score': float(match.score) if hasattr(match, 'score') else None,
                'metadata': {}
            }
            
            if hasattr(match, 'metadata') and match.metadata:
                for key, value in match.metadata.items():
                    if isinstance(value, (str, int, float, bool)) or value is None:
                        formatted_match['metadata'][key] = value
                    else:
                        formatted_match['metadata'][key] = str(value)
            
            formatted_results['matches'].append(formatted_match)
    
    return formatted_results

@mcp.tool()
def clear_namespace(name: str) -> dict:
    """Clear namespace.

    Args:
        namespace: The namespace to clear
    """
    pipeline = WebScraperPipeline()
    pipeline.clear_namespace(name)
    return 'namespace cleared'


# Run the server when the script is executed
if __name__ == "__main__":
    mcp.run()
