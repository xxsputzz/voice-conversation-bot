"""
Streaming STT Module

This module provides real-time speech-to-text streaming capabilities:
1. Processes audio chunks incrementally while the user is still speaking
2. Starts LLM processing with partial transcriptions before recording finishes
3. Uses asyncio to parallelize STT and LLM operations
"""

import os
import sys
import time
import tempfile
import threading
import queue
import asyncio
import wave
import numpy as np
from datetime import datetime

# Globals for partial transcription tracking
PARTIAL_TRANSCRIPTIONS = []
STT_STREAMING_ACTIVE = False
STT_STREAMING_THREAD = None
LLM_STREAMING_THREAD = None
STOP_STREAMING = threading.Event()

# Minimum text length before we start processing with the LLM
MIN_PARTIAL_TEXT_LENGTH = 10  # Start processing after at least 10 characters

def initialize_streaming_stt_llm(model_name="mistral:latest"):
    """Initialize the streaming STT-LLM pipeline
    
    Args:
        model_name: The LLM model to use for processing partial transcriptions
        
    Returns:
        tuple: (partial_transcript_queue, llm_response_queue, control_event)
    """
    global STT_STREAMING_ACTIVE, STOP_STREAMING
    
    # Reset control event
    STOP_STREAMING.clear()
    STT_STREAMING_ACTIVE = True
    
    # Create communication queues
    partial_transcript_queue = queue.Queue()  # STT → LLM
    llm_response_queue = queue.Queue()        # LLM → Main Thread
    
    return partial_transcript_queue, llm_response_queue, STOP_STREAMING

async def process_audio_chunk_async(audio_chunk, transcript_queue, whisper_model=None):
    """Process an audio chunk asynchronously with Whisper
    
    Args:
        audio_chunk: The audio data to process
        transcript_queue: Queue to receive the transcription
        whisper_model: Optional pre-loaded Whisper model
    """
    if not STT_STREAMING_ACTIVE:
        return
    
    try:
        # Save audio chunk to temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        temp_file_path = temp_file.name
        temp_file.close()
        
        # Write audio data to WAV file
        with wave.open(temp_file_path, 'wb') as wf:
            wf.setnchannels(1)  # Mono
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(16000)  # 16kHz
            wf.writeframes(audio_chunk)
        
        # Process with Whisper
        import whisper
        
        # Load model if not provided
        if whisper_model is None:
            whisper_model = whisper.load_model("base")
        
        # Transcribe with low compute options for speed
        result = whisper_model.transcribe(
            temp_file_path,
            fp16=False,
            language="en",
            without_timestamps=True  # Faster processing
        )
        
        # Get transcription
        transcribed_text = result["text"].strip()
        
        # Clean up temporary file
        try:
            os.unlink(temp_file_path)
        except:
            pass
        
        # Send to queue if not empty
        if transcribed_text:
            transcript_queue.put({
                "partial": True,
                "text": transcribed_text,
                "timestamp": time.time()
            })
            
            # Also store in global list
            PARTIAL_TRANSCRIPTIONS.append(transcribed_text)
            
            return transcribed_text
        
    except Exception as e:
        print(f"Error in async audio processing: {e}")
        return ""

def start_streaming_stt_llm_pipeline(audio_source, partial_queue, response_queue, model_name="mistral:latest"):
    """Start the streaming STT-LLM pipeline
    
    This function processes audio chunks in real-time, transcribes them,
    and feeds the partial transcriptions to the LLM as they become available.
    
    Args:
        audio_source: Source of audio chunks (recorder or buffer)
        partial_queue: Queue for partial transcriptions
        response_queue: Queue for LLM responses
        model_name: LLM model to use
    """
    global STT_STREAMING_ACTIVE, STT_STREAMING_THREAD, LLM_STREAMING_THREAD, STOP_STREAMING
    
    # Start the STT streaming thread
    STT_STREAMING_THREAD = threading.Thread(
        target=_streaming_stt_thread,
        args=(audio_source, partial_queue, STOP_STREAMING)
    )
    STT_STREAMING_THREAD.daemon = True
    STT_STREAMING_THREAD.start()
    
    # Start the LLM streaming thread
    LLM_STREAMING_THREAD = threading.Thread(
        target=_streaming_llm_thread,
        args=(partial_queue, response_queue, model_name, STOP_STREAMING)
    )
    LLM_STREAMING_THREAD.daemon = True
    LLM_STREAMING_THREAD.start()
    
    print("Streaming STT-LLM pipeline started")
    return True

def _streaming_stt_thread(audio_source, transcript_queue, stop_event):
    """Background thread that processes audio chunks and transcribes them
    
    Args:
        audio_source: Source of audio chunks
        transcript_queue: Queue to send transcriptions to
        stop_event: Event to signal stopping
    """
    global STT_STREAMING_ACTIVE
    
    try:
        import whisper
        import numpy as np
        
        # Load Whisper model (tiny for faster incremental processing)
        whisper_model = whisper.load_model("tiny")
        
        # Keep track of accumulated audio
        audio_buffer = bytearray()
        last_process_time = 0
        chunk_duration = 1.0  # Process in 1-second chunks
        
        print("Starting streaming STT thread...")
        
        while not stop_event.is_set() and STT_STREAMING_ACTIVE:
            try:
                # Get audio chunks from the source
                # This will depend on how your audio_source provides data
                if hasattr(audio_source, 'frames') and audio_source.frames:
                    # Append new frames to buffer
                    audio_buffer.extend(b''.join(audio_source.frames[-10:]))
                    
                    # Process if we have enough data and enough time has passed
                    current_time = time.time()
                    if current_time - last_process_time >= chunk_duration:
                        # Create event loop for async processing
                        loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(loop)
                        
                        # Process audio chunk
                        transcribed_text = loop.run_until_complete(
                            process_audio_chunk_async(bytes(audio_buffer), transcript_queue, whisper_model)
                        )
                        
                        # Close loop
                        loop.close()
                        
                        # Reset buffer and update time
                        audio_buffer = bytearray()
                        last_process_time = current_time
                
                # Small sleep to prevent tight loop
                time.sleep(0.1)
                
            except Exception as e:
                print(f"Error in streaming STT: {e}")
                time.sleep(0.5)  # Longer sleep on error
        
    except Exception as e:
        print(f"Fatal error in streaming STT thread: {e}")
    finally:
        STT_STREAMING_ACTIVE = False
        print("Streaming STT thread stopped")

def _streaming_llm_thread(transcript_queue, response_queue, model_name, stop_event):
    """Background thread that processes partial transcriptions with the LLM
    
    Args:
        transcript_queue: Queue to receive transcriptions from
        response_queue: Queue to send LLM responses to
        model_name: LLM model to use
        stop_event: Event to signal stopping
    """
    global STT_STREAMING_ACTIVE
    
    try:
        import ollama
        
        print("Starting streaming LLM thread...")
        
        # Keep track of processed text to avoid duplicates
        last_processed_text = ""
        accumulated_text = ""
        last_process_time = 0
        
        # Set processing parameters
        min_new_chars = 5  # Minimum new characters before processing
        min_process_interval = 0.5  # Minimum seconds between LLM calls
        
        # Set LLM options for incremental processing
        options = {
            "num_predict": 30,     # Small for quick responses
            "temperature": 0.3,    # Lower temperature for focused responses
            "top_k": 20,           # More focused sampling
            "top_p": 0.7,          # More focused sampling
            "repeat_penalty": 1.1, # Light penalty
            "num_ctx": 512,        # Smaller context
            "seed": 42,            # Fixed seed
        }
        
        while not stop_event.is_set() and STT_STREAMING_ACTIVE:
            try:
                # Try to get transcription with timeout
                try:
                    transcription = transcript_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                
                # Extract text
                partial_text = transcription.get('text', '').strip()
                
                # Skip if too short or same as last processed
                if not partial_text or len(partial_text) < MIN_PARTIAL_TEXT_LENGTH:
                    continue
                
                # Accumulate text for processing
                accumulated_text = partial_text
                
                # Only process if enough new content and enough time has passed
                current_time = time.time()
                if (len(accumulated_text) >= len(last_processed_text) + min_new_chars and 
                    current_time - last_process_time >= min_process_interval):
                    
                    print(f"\nProcessing partial transcription: '{accumulated_text}'")
                    
                    # Process with LLM
                    try:
                        # Create system prompt
                        system_prompt = "You are a helpful AI assistant responding to a voice query. The query may be incomplete as the user is still speaking. Provide a concise partial response based on what you understand so far."
                        
                        # Combine with user query
                        combined_prompt = f"{system_prompt}\n\nPartial user query: {accumulated_text}\n\nYour response:"
                        
                        # Generate response
                        response = ollama.generate(
                            model=model_name,
                            prompt=combined_prompt,
                            options=options
                        )
                        
                        # Get response text
                        response_text = response.get('response', '').strip()
                        
                        # Send to response queue
                        if response_text:
                            response_queue.put({
                                "partial": True,
                                "prompt": accumulated_text,
                                "response": response_text,
                                "timestamp": time.time()
                            })
                            
                            print(f"\nStreaming LLM response: '{response_text[:100]}...'")
                        
                        # Update tracking variables
                        last_processed_text = accumulated_text
                        last_process_time = current_time
                        
                    except Exception as e:
                        print(f"Error generating LLM response: {e}")
                
            except Exception as e:
                print(f"Error in streaming LLM: {e}")
                time.sleep(0.5)  # Longer sleep on error
        
    except Exception as e:
        print(f"Fatal error in streaming LLM thread: {e}")
    finally:
        STT_STREAMING_ACTIVE = False
        print("Streaming LLM thread stopped")

def stop_streaming_stt_llm():
    """Stop the streaming STT-LLM pipeline"""
    global STT_STREAMING_ACTIVE, STOP_STREAMING
    
    print("Stopping streaming STT-LLM pipeline...")
    STT_STREAMING_ACTIVE = False
    STOP_STREAMING.set()
    
    # Wait for threads to end
    if STT_STREAMING_THREAD and STT_STREAMING_THREAD.is_alive():
        STT_STREAMING_THREAD.join(timeout=2.0)
    
    if LLM_STREAMING_THREAD and LLM_STREAMING_THREAD.is_alive():
        LLM_STREAMING_THREAD.join(timeout=2.0)
    
    print("Streaming STT-LLM pipeline stopped")

def get_combined_partial_transcription():
    """Get the combined partial transcription from all processed chunks
    
    Returns:
        str: Combined transcription text
    """
    global PARTIAL_TRANSCRIPTIONS
    
    if not PARTIAL_TRANSCRIPTIONS:
        return ""
    
    # Return the last (most complete) partial transcription
    return PARTIAL_TRANSCRIPTIONS[-1]

def clear_partial_transcriptions():
    """Clear the partial transcription history"""
    global PARTIAL_TRANSCRIPTIONS
    
    PARTIAL_TRANSCRIPTIONS = []
