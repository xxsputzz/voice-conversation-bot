"""
Incremental Streaming Module for Voice Conversation Bot

This module adds support for:
1. Incremental STT: Whisper streams partial transcriptions as audio comes in
2. Streaming Prompting: Partial chunks are fed into the LLM before the user finishes speaking
3. Early Intent Detection: Triggers LLM reasoning based on partial input

This allows the LLM to start processing before the user finishes speaking,
significantly reducing response time.
"""

import os
import time
import wave
import tempfile
import threading
import numpy as np
import torch
from queue import Queue

# Global models for incremental processing
INCREMENTAL_WHISPER_MODEL = None
INCREMENTAL_LLM_THREAD = None
SPEECH_BUFFER = []
TRANSCRIPTION_BUFFER = []
INCREMENTAL_RESPONSE = None
LAST_TRANSCRIPTION = ""
IS_PROCESSING = False
PROCESSING_COMPLETE = threading.Event()

def initialize_incremental_models(whisper_model_size="base"):
    """Initialize the incremental models"""
    global INCREMENTAL_WHISPER_MODEL
    
    try:
        import whisper
        
        if INCREMENTAL_WHISPER_MODEL is None:
            print(f"Loading incremental Whisper model ({whisper_model_size})...")
            INCREMENTAL_WHISPER_MODEL = whisper.load_model(whisper_model_size)
            print("✓ Incremental Whisper model loaded")
        
        return True
    except Exception as e:
        print(f"Error initializing incremental models: {e}")
        return False

def incremental_transcribe(audio_data, language=None, buffer_id=0):
    """
    Transcribe a chunk of audio data to text using Whisper
    Returns the transcribed text
    """
    global INCREMENTAL_WHISPER_MODEL, LAST_TRANSCRIPTION
    
    try:
        if INCREMENTAL_WHISPER_MODEL is None:
            initialize_incremental_models()
            
        # Save audio chunk to temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix=f'_chunk_{buffer_id}.wav', delete=False)
        temp_file_path = temp_file.name
        temp_file.close()
        
        # Convert audio data to wav file
        with wave.open(temp_file_path, 'wb') as wf:
            wf.setnchannels(1)  # Mono
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(16000)  # 16kHz
            wf.writeframes(audio_data)
        
        # Transcribe the audio chunk
        result = INCREMENTAL_WHISPER_MODEL.transcribe(
            temp_file_path,
            language=language,
            fp16=False,
            initial_prompt=LAST_TRANSCRIPTION  # Use previous text as context
        )
        
        # Clean up temporary file
        os.unlink(temp_file_path)
        
        # Get transcribed text
        transcribed_text = result["text"].strip()
        
        # Store as last transcription for context in next chunk
        if transcribed_text:
            LAST_TRANSCRIPTION = transcribed_text
            
        return transcribed_text
    
    except Exception as e:
        print(f"Error in incremental transcription: {e}")
        return ""

def incremental_llm_process(transcription_queue, response_queue, model="mistral:latest"):
    """
    Process transcriptions incrementally with LLM
    - transcription_queue: Queue for receiving new transcription chunks
    - response_queue: Queue for sending incremental responses
    """
    global IS_PROCESSING, PROCESSING_COMPLETE
    
    try:
        import ollama
        
        print("Starting incremental LLM processing...")
        
        combined_text = ""
        last_process_time = 0
        debounce_seconds = 0.5  # Wait at least this long between LLM calls
        
        # Options optimized for incremental processing
        options = {
            "num_predict": 30,     # Smaller for faster responses during incremental
            "temperature": 0.3,    # Very low temperature for minimal rambling and faster token generation
            "top_k": 20,           # Lower for faster responses
            "top_p": 0.7,          # Lower for more focused responses
            "repeat_penalty": 1.1, # Slight penalty
        }
        
        while not PROCESSING_COMPLETE.is_set() or not transcription_queue.empty():
            # Process new transcriptions
            if not transcription_queue.empty():
                new_text = transcription_queue.get()
                
                # Skip empty updates
                if not new_text.strip():
                    continue
                    
                combined_text = new_text  # Use only latest complete transcription
                
                current_time = time.time()
                
                # Implement debouncing to avoid too many LLM calls
                if current_time - last_process_time < debounce_seconds:
                    continue
                    
                last_process_time = current_time
                
                # Only process if we have meaningful content (more than just a couple words)
                if len(combined_text.split()) > 3:
                    IS_PROCESSING = True
                    
                    try:
                        print(f"\n[Incremental processing]: '{combined_text}'")
                        
                        # Create a system prompt specifically for incremental processing
                        system_prompt = """You are receiving partial speech input. As I speak, respond to what you understand so far.
                        Keep early responses brief and focus on understanding the topic or intent. 
                        Don't make final conclusions until you have complete context."""
                        
                        combined_prompt = f"{system_prompt}\n\nPartial input: {combined_text}"
                        
                        # Generate response with streaming disabled for partial text
                        response = ollama.generate(
                            model=model,
                            prompt=combined_prompt,
                            options=options,
                            stream=False
                        )
                        
                        generated_text = response.get("response", "")
                        
                        if generated_text:
                            # Put the response in the queue
                            response_queue.put({
                                "partial_prompt": combined_text,
                                "response": generated_text,
                                "is_final": False
                            })
                            
                    except Exception as e:
                        print(f"Error in incremental LLM processing: {e}")
                    finally:
                        IS_PROCESSING = False
        
        # Final processing after all transcription is complete
        if combined_text:
            try:
                print(f"\n[Final processing]: '{combined_text}'")
                
                # For final processing, use standard system prompt
                system_prompt = """You are a helpful, concise AI assistant in a voice conversation. 
                Provide accurate, thoughtful responses while keeping them brief."""
                
                combined_prompt = f"{system_prompt}\n\nUser: {combined_text}"
                
                # Use different options for final response - more comprehensive
                final_options = {
                    "num_predict": 175,    # Larger for final response
                    "temperature": 0.3,    # Low temperature for minimal rambling and faster token generation
                    "top_k": 35,
                    "top_p": 0.85,
                    "repeat_penalty": 1.1,
                }
                
                # Generate final response
                response = ollama.generate(
                    model=model,
                    prompt=combined_prompt,
                    options=final_options,
                    stream=False
                )
                
                generated_text = response.get("response", "")
                
                if generated_text:
                    # Put the final response in the queue
                    response_queue.put({
                        "partial_prompt": combined_text,
                        "response": generated_text,
                        "is_final": True
                    })
                    
            except Exception as e:
                print(f"Error in final LLM processing: {e}")
                
        print("Incremental LLM processing completed")
        
    except ImportError:
        print("Ollama module not found. Please install it.")
    except Exception as e:
        print(f"Error in incremental LLM thread: {e}")

def start_incremental_processing(model="mistral:latest"):
    """Start the incremental processing thread"""
    global INCREMENTAL_LLM_THREAD, PROCESSING_COMPLETE
    
    # Create queues for communication between threads
    transcription_queue = Queue()
    response_queue = Queue()
    
    # Reset completion event
    PROCESSING_COMPLETE.clear()
    
    # Create and start the LLM thread
    INCREMENTAL_LLM_THREAD = threading.Thread(
        target=incremental_llm_process,
        args=(transcription_queue, response_queue, model),
        daemon=True
    )
    INCREMENTAL_LLM_THREAD.start()
    
    return transcription_queue, response_queue

def stop_incremental_processing():
    """Stop the incremental processing thread"""
    global PROCESSING_COMPLETE
    
    # Signal the thread to stop
    PROCESSING_COMPLETE.set()
    
    # Wait for the thread to finish
    if INCREMENTAL_LLM_THREAD and INCREMENTAL_LLM_THREAD.is_alive():
        INCREMENTAL_LLM_THREAD.join(timeout=2.0)
        
    return True

def process_audio_buffer(buffer_data, transcription_queue, language=None, buffer_id=0):
    """Process an audio buffer and add transcription to the queue"""
    transcription = incremental_transcribe(buffer_data, language, buffer_id)
    
    if transcription:
        # Add to transcription queue for LLM processing
        transcription_queue.put(transcription)
        
    return transcription
