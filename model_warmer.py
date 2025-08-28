"""
Model Warmer Module

This module keeps Ollama models "hot" and ready to generate text immediately 
when needed by sending periodic warmup prompts. This significantly reduces 
the initial latency when using LLMs.
"""

import threading
import time
import os
import sys
import random

# Global variables for model warming
MODEL_WARM_ACTIVE = False
MODEL_WARM_THREAD = None
MODEL_READY = False
MODEL_READY_EVENT = threading.Event()

# Dummy prompts for warming up the model
WARMUP_PROMPTS = [
    "Write a short greeting.",
    "Give me a brief definition of machine learning.",
    "What's a one-sentence summary of your capabilities?",
    "Provide a quick tip about productivity.",
    "What's your name?",
    "Tell me a very short joke."
]

def initialize_model_warmer(model_name="mistral:latest"):
    """Initialize the model warming system
    
    Args:
        model_name: The name of the model to keep warm
    
    Returns:
        bool: True if successfully initialized
    """
    global MODEL_WARM_ACTIVE, MODEL_WARM_THREAD, MODEL_READY, MODEL_READY_EVENT
    
    # Reset event
    MODEL_READY_EVENT.clear()
    
    # Don't start a new thread if one is already running
    if MODEL_WARM_ACTIVE and MODEL_WARM_THREAD and MODEL_WARM_THREAD.is_alive():
        print(f"Model warmer already running for {model_name}")
        return True
    
    try:
        # Start the warming thread
        MODEL_WARM_ACTIVE = True
        MODEL_WARM_THREAD = threading.Thread(
            target=_model_warm_thread, 
            args=(model_name,)
        )
        MODEL_WARM_THREAD.daemon = True
        MODEL_WARM_THREAD.start()
        print(f"Model warmer started - keeping {model_name} hot")
        
        # Wait for the model to be ready (with timeout)
        if MODEL_READY_EVENT.wait(timeout=5.0):
            print(f"Model {model_name} warmed and ready for immediate response")
            return True
        else:
            print("Model warming still in progress, continuing...")
            return True
            
    except Exception as e:
        print(f"Error initializing model warmer: {e}")
        MODEL_WARM_ACTIVE = False
        return False

def _model_warm_thread(model_name):
    """Background thread that keeps the model warm and ready
    
    Args:
        model_name: The name of the model to keep warm
    """
    global MODEL_WARM_ACTIVE, MODEL_READY
    
    try:
        try:
            import ollama
        except ImportError as e:
            print(f"Error importing ollama: {e}")
            MODEL_WARM_ACTIVE = False
            return
            
        # Initial warmup - generate a short response to warm up the model
        print(f"Performing initial model warmup for {model_name}...")
        
        # Optimized options for warmup (minimal generation)
        options = {
            "num_predict": 10,      # Very small, just enough to warm the model
            "temperature": 0.0,     # Deterministic
            "top_k": 1,             # Highly deterministic
            "seed": 42,             # Fixed seed
            "num_ctx": 512,         # Smaller context
            "num_thread": 4         # Optimized thread usage
        }
        
        # Initial warmup with simplest prompt
        try:
            warmup_prompt = "Hello"
            response = ollama.generate(
                model=model_name,
                prompt=warmup_prompt,
                options=options
            )
            
            # Set model as ready and signal any waiting threads
            MODEL_READY = True
            MODEL_READY_EVENT.set()
            
            print(f"Model {model_name} warmed and ready!")
        except Exception as e:
            print(f"Initial model warmup failed: {e}")
            # Continue anyway, as the next warmup might succeed
        
        # Keep the model warm by periodically sending prompts
        warm_count = 0
        while MODEL_WARM_ACTIVE:
            try:
                # Send a warmup prompt every 30 seconds to keep the model warm
                time.sleep(30)
                
                if MODEL_WARM_ACTIVE:
                    # Use a different warmup prompt each time
                    warmup_prompt = WARMUP_PROMPTS[warm_count % len(WARMUP_PROMPTS)]
                    warm_count += 1
                    
                    # Generate a short response (num_predict=1 is enough to keep model loaded)
                    _ = ollama.generate(
                        model=model_name,
                        prompt=warmup_prompt,
                        options={"num_predict": 1, "temperature": 0.0}
                    )
                    
                    if not MODEL_READY:
                        MODEL_READY = True
                        MODEL_READY_EVENT.set()
            except Exception as e:
                print(f"Warning: Model warmup iteration failed: {e}")
                
    except Exception as e:
        print(f"Error in model warming thread: {e}")
    finally:
        MODEL_WARM_ACTIVE = False

def stop_model_warmer():
    """Stop the model warming thread"""
    global MODEL_WARM_ACTIVE
    
    MODEL_WARM_ACTIVE = False
    print("Model warmer stopped")

def wait_for_model_ready(timeout=5.0):
    """Wait for the model to be ready
    
    Args:
        timeout: Maximum time to wait in seconds
        
    Returns:
        bool: True if model is ready, False if timeout occurred
    """
    return MODEL_READY_EVENT.wait(timeout=timeout)

def get_model_ready_state():
    """Get the current ready state of the model
    
    Returns:
        bool: True if model is ready
    """
    return MODEL_READY
