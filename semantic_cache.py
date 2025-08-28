"""
Semantic Caching Module for Voice Conversation Bot

This module implements semantic caching to detect when a user's prompt is similar
to a recent one, allowing the system to skip LLM processing and reuse cached responses.
"""

import os
import time
import json
import hashlib
import numpy as np
from pathlib import Path
from collections import OrderedDict

# Default parameters
MAX_CACHE_SIZE = 20  # Maximum number of entries to keep in cache
SIMILARITY_THRESHOLD = 0.85  # Minimum similarity to consider a cache hit (0.0 to 1.0)
CACHE_EXPIRY_TIME = 24 * 60 * 60  # Cache entries expire after 24 hours

class SemanticCache:
    def __init__(self, cache_dir=None, model_name=None, max_entries=MAX_CACHE_SIZE, 
                 similarity_threshold=SIMILARITY_THRESHOLD, cache_expiry=CACHE_EXPIRY_TIME):
        """
        Initialize the semantic cache.
        
        Args:
            cache_dir: Directory to store cache files
            model_name: Name of the model being used (for namespacing caches)
            max_entries: Maximum number of entries to keep in cache
            similarity_threshold: Minimum similarity score to consider a cache hit (0.0 to 1.0)
            cache_expiry: Time in seconds after which cache entries expire
        """
        # Set up cache directory
        if cache_dir is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            cache_dir = os.path.join(current_dir, "cache")
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        
        # Model-specific namespace
        self.model_name = model_name or "default"
        
        # Cache parameters
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self.cache_expiry = cache_expiry
        
        # Initialize embedding model
        self.embedding_model = None
        
        # In-memory cache (OrderedDict preserves insertion order for LRU behavior)
        self.cache = OrderedDict()
        
        # Load existing cache from disk
        self._load_cache()
    
    def _load_embedding_model(self):
        """Load the embedding model for semantic similarity"""
        try:
            # First try to use SentenceTransformers if available (better quality)
            from sentence_transformers import SentenceTransformer
            print("Loading SentenceTransformer model for semantic caching...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            return True
        except ImportError:
            try:
                # Fall back to spaCy if available
                import spacy
                print("Loading spaCy model for semantic caching...")
                self.embedding_model = spacy.load("en_core_web_md")
                return True
            except ImportError:
                print("Warning: Neither SentenceTransformers nor spaCy is available for semantic caching.")
                print("Installing SentenceTransformers (smaller model)...")
                
                try:
                    import subprocess
                    import sys
                    subprocess.run([sys.executable, "-m", "pip", "install", "sentence-transformers"], check=True)
                    
                    # Try loading again after installation
                    from sentence_transformers import SentenceTransformer
                    print("Successfully installed and loaded SentenceTransformer model")
                    self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                    return True
                except Exception as e:
                    print(f"Failed to install embedding model: {e}")
                    print("Semantic caching will be disabled")
                    return False
    
    def _get_embedding(self, text):
        """Get embedding vector for a text string"""
        if self.embedding_model is None:
            if not self._load_embedding_model():
                return None
        
        try:
            # For SentenceTransformer
            if hasattr(self.embedding_model, 'encode'):
                # Truncate text if it's too long (typical limit for transformer models)
                if len(text) > 512:
                    text = text[:512]
                embedding = self.embedding_model.encode(text)
                return embedding
            
            # For spaCy
            elif hasattr(self.embedding_model, 'pipe'):
                doc = self.embedding_model(text)
                return doc.vector
            
            return None
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None
    
    def _calculate_similarity(self, embed1, embed2):
        """Calculate cosine similarity between two embedding vectors"""
        if embed1 is None or embed2 is None:
            return 0.0
        
        # Normalize vectors to unit length
        norm1 = np.linalg.norm(embed1)
        norm2 = np.linalg.norm(embed2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
            
        # Compute cosine similarity
        return np.dot(embed1, embed2) / (norm1 * norm2)
    
    def _generate_cache_key(self, text):
        """Generate a unique key for a prompt"""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def _load_cache(self):
        """Load the cache from disk"""
        cache_file = self.cache_dir / f"semantic_cache_{self.model_name}.json"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cache_data = json.load(f)
                
                # Convert to OrderedDict and load into memory
                for entry in cache_data:
                    key = entry["key"]
                    # Skip expired entries
                    if time.time() - entry["timestamp"] <= self.cache_expiry:
                        # Convert embedding back to numpy array
                        if entry["embedding"]:
                            entry["embedding"] = np.array(entry["embedding"])
                        self.cache[key] = entry
                
                print(f"Loaded {len(self.cache)} entries from semantic cache")
            except Exception as e:
                print(f"Error loading cache: {e}")
                self.cache = OrderedDict()
        else:
            print("No existing cache found. Creating new cache.")
            self.cache = OrderedDict()
    
    def _save_cache(self):
        """Save the cache to disk"""
        cache_file = self.cache_dir / f"semantic_cache_{self.model_name}.json"
        
        try:
            # Convert to a list for JSON serialization
            cache_data = []
            for key, entry in self.cache.items():
                # Convert numpy arrays to lists for JSON serialization
                entry_copy = entry.copy()
                if entry_copy["embedding"] is not None:
                    entry_copy["embedding"] = entry_copy["embedding"].tolist()
                cache_data.append(entry_copy)
            
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving cache: {e}")
    
    def add_to_cache(self, prompt, response, audio_file=None):
        """
        Add a prompt-response pair to the cache
        
        Args:
            prompt: The user's prompt text
            response: The LLM's response text
            audio_file: Path to the audio file of the response
        """
        # Generate embedding for the prompt
        embedding = self._get_embedding(prompt)
        
        # Generate cache key
        key = self._generate_cache_key(prompt)
        
        # Create cache entry
        entry = {
            "key": key,
            "prompt": prompt,
            "response": response,
            "audio_file": audio_file,
            "embedding": embedding,
            "timestamp": time.time(),
            "usage_count": 1
        }
        
        # Add to cache (or update if exists)
        self.cache[key] = entry
        
        # If we exceeded max entries, remove oldest entry (LRU eviction)
        while len(self.cache) > self.max_entries:
            self.cache.popitem(last=False)
        
        # Save updated cache to disk
        self._save_cache()
        
        return key
    
    def get_from_cache(self, prompt):
        """
        Check if a prompt has a similar match in the cache
        
        Args:
            prompt: The user's prompt text
            
        Returns:
            Cache entry if a similar prompt is found, None otherwise
        """
        # Generate embedding for the prompt
        embedding = self._get_embedding(prompt)
        
        if embedding is None:
            return None
        
        # First check for exact match (using hash)
        key = self._generate_cache_key(prompt)
        if key in self.cache:
            entry = self.cache[key]
            
            # Check if entry has expired
            if time.time() - entry["timestamp"] > self.cache_expiry:
                # Remove expired entry
                del self.cache[key]
                self._save_cache()
                return None
            
            # Update usage statistics
            entry["usage_count"] += 1
            entry["timestamp"] = time.time()  # Reset expiry time
            
            # Move to end of OrderedDict (MRU position)
            self.cache.move_to_end(key)
            self._save_cache()
            
            print(f"Exact cache hit for prompt: '{prompt[:50]}...'")
            return entry
        
        # If no exact match, look for semantic similarity
        best_match = None
        best_similarity = 0
        
        for entry_key, entry in self.cache.items():
            # Skip entries without embeddings
            if entry["embedding"] is None:
                continue
            
            # Check if entry has expired
            if time.time() - entry["timestamp"] > self.cache_expiry:
                continue
            
            # Calculate similarity
            similarity = self._calculate_similarity(embedding, entry["embedding"])
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = entry
        
        # If best similarity exceeds threshold, return the match
        if best_similarity >= self.similarity_threshold:
            # Update usage statistics
            best_match["usage_count"] += 1
            best_match["timestamp"] = time.time()  # Reset expiry time
            
            # Move to end of OrderedDict (MRU position)
            self.cache.move_to_end(best_match["key"])
            self._save_cache()
            
            print(f"Semantic cache hit (similarity: {best_similarity:.2f}) for prompt: '{prompt[:50]}...'")
            print(f"Original cached prompt: '{best_match['prompt'][:50]}...'")
            return best_match
        
        return None
    
    def clear_cache(self):
        """Clear the entire cache"""
        self.cache = OrderedDict()
        cache_file = self.cache_dir / f"semantic_cache_{self.model_name}.json"
        
        if cache_file.exists():
            try:
                os.remove(cache_file)
                print("Cache cleared successfully")
            except Exception as e:
                print(f"Error clearing cache file: {e}")

# Global instance for easy access
_cache = None

def get_cache(model_name=None, similarity_threshold=None):
    """Get the global cache instance"""
    global _cache
    
    if _cache is None:
        _cache = SemanticCache(model_name=model_name, similarity_threshold=similarity_threshold)
    
    return _cache

def add_to_cache(prompt, response, audio_file=None):
    """Add an entry to the global cache"""
    cache = get_cache()
    return cache.add_to_cache(prompt, response, audio_file)

def get_from_cache(prompt):
    """Get an entry from the global cache"""
    cache = get_cache()
    return cache.get_from_cache(prompt)

def clear_cache():
    """Clear the global cache"""
    cache = get_cache()
    cache.clear_cache()
