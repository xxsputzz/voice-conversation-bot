"""
TTS Prewarmer Module

This module preloads and initializes the TTS system before it's needed,
keeping it "hot" and ready to generate speech immediately when text arrives.
This significantly reduces the latency between receiving LLM tokens and
starting to speak.
"""

import threading
import time
import queue
import sys
import os

# Global variables for TTS prewarming
TTS_PREWARM_ACTIVE = False
TTS_PREWARM_THREAD = None
TTS_PIPELINE_READY = False
TTS_READY_EVENT = threading.Event()

# Dummy text templates for warming up the TTS system
WARMUP_TEXTS = [
    "I'm thinking about your question.",
    "Let me respond to that.",
    "Here's what I found.",
    "That's an interesting question.",
    "I'll explain this clearly.",
    "There are several aspects to consider.",
    "I understand what you're asking.",
    "Let me give you a comprehensive answer."
]

def initialize_tts_prewarmer(kokoro_global_pipeline=None):
    """Initialize the TTS prewarming system
    
    Args:
        kokoro_global_pipeline: Optional reference to an existing Kokoro pipeline
    
    Returns:
        bool: True if successfully initialized
    """
    global TTS_PREWARM_ACTIVE, TTS_PREWARM_THREAD, TTS_PIPELINE_READY, TTS_READY_EVENT
    
    # Reset event
    TTS_READY_EVENT.clear()
    
    # Don't start a new thread if one is already running
    if TTS_PREWARM_ACTIVE and TTS_PREWARM_THREAD and TTS_PREWARM_THREAD.is_alive():
        print("TTS prewarmer already running")
        return True
    
    try:
        # Start the prewarming thread
        TTS_PREWARM_ACTIVE = True
        TTS_PREWARM_THREAD = threading.Thread(
            target=_tts_prewarm_thread, 
            args=(kokoro_global_pipeline,)
        )
        TTS_PREWARM_THREAD.daemon = True
        TTS_PREWARM_THREAD.start()
        print("TTS prewarmer started - warming up speech synthesis")
        
        # Wait for the TTS system to be ready (with timeout)
        if TTS_READY_EVENT.wait(timeout=10.0):
            print("TTS system prewarmed and ready for immediate response")
            return True
        else:
            print("TTS prewarming still in progress, continuing...")
            return True
            
    except Exception as e:
        print(f"Error initializing TTS prewarmer: {e}")
        TTS_PREWARM_ACTIVE = False
        return False

def _tts_prewarm_thread(kokoro_global_pipeline=None):
    """Background thread that keeps the TTS system warm and ready
    
    Args:
        kokoro_global_pipeline: Optional reference to an existing Kokoro pipeline
    """
    global TTS_PREWARM_ACTIVE, TTS_PIPELINE_READY
    
    try:
        # Import Kokoro if available
        try:
            from kokoro import KPipeline
            import torch
        except ImportError as e:
            print(f"Error importing Kokoro: {e}")
            TTS_PREWARM_ACTIVE = False
            return
            
        # Initialize the Kokoro pipeline if not provided
        kokoro_pipeline = None
        if kokoro_global_pipeline is not None:
            print("Using existing Kokoro pipeline for prewarming")
            kokoro_pipeline = kokoro_global_pipeline
        else:
            print("Initializing Kokoro pipeline for prewarming...")
            kokoro_pipeline = KPipeline(lang_code='a')
        
        # Initial warmup - generate some text to warm up the system
        print("Performing initial TTS warmup...")
        warmup_text = "Hello, I'm warming up the speech system."
        _ = list(kokoro_pipeline(warmup_text, voice="af_heart"))
        
        # Set TTS as ready and signal any waiting threads
        TTS_PIPELINE_READY = True
        TTS_READY_EVENT.set()
        
        print("TTS system prewarmed and ready!")
        
        # Keep the system warm by periodically generating small audio segments
        warm_count = 0
        while TTS_PREWARM_ACTIVE:
            try:
                # Generate a small audio sample every 60 seconds to keep the system warm
                time.sleep(60)
                
                if TTS_PREWARM_ACTIVE:
                    # Use a different warmup text each time
                    warmup_text = WARMUP_TEXTS[warm_count % len(WARMUP_TEXTS)]
                    warm_count += 1
                    
                    # Generate a small audio segment
                    _ = list(kokoro_pipeline(warmup_text, voice="af_heart"))
                    
                    # Cleanup to prevent memory buildup
                    if hasattr(torch, 'cuda') and torch.cuda.is_available():
                        torch.cuda.empty_cache()
            except Exception as e:
                print(f"Warning: TTS warmup iteration failed: {e}")
                
    except Exception as e:
        print(f"Error in TTS prewarming thread: {e}")
    finally:
        TTS_PREWARM_ACTIVE = False

def stop_tts_prewarmer():
    """Stop the TTS prewarming thread"""
    global TTS_PREWARM_ACTIVE
    
    TTS_PREWARM_ACTIVE = False
    print("TTS prewarmer stopped")
    
    # Extra cleanup
    try:
        import torch
        if hasattr(torch, 'cuda') and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except:
        pass

def wait_for_tts_ready(timeout=5.0):
    """Wait for the TTS system to be ready
    
    Args:
        timeout: Maximum time to wait in seconds
        
    Returns:
        bool: True if TTS is ready, False if timeout occurred
    """
    return TTS_READY_EVENT.wait(timeout=timeout)

def get_tts_ready_state():
    """Get the current ready state of the TTS system
    
    Returns:
        bool: True if TTS is ready
    """
    return TTS_PIPELINE_READY
