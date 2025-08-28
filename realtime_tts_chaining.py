"""
Real-Time LLM → TTS Chaining Module

This module enhances the Voice Conversation Bot with:
1. Token-Level Streaming: Stream LLM tokens directly to TTS as they're generated
2. Overlap Playback: Kokoro begins speaking the first words while the LLM is generating more
3. Low-Latency Buffering: Buffer just enough tokens to avoid pauses in speech

This creates a more natural, responsive conversation experience.
"""

import os
import re
import time
import threading
import queue
import numpy as np
import torch
from collections import deque

# Global objects for real-time LLM → TTS chaining
TTS_PIPELINE = None  # Will hold the Kokoro pipeline
AUDIO_PLAYBACK_QUEUE = queue.Queue()  # Queue for audio chunks ready for playback
PLAYBACK_THREAD = None  # Thread for continuous audio playback
PLAYBACK_ACTIVE = False  # Flag to control playback thread
CURRENT_GENERATION_ID = None  # Unique ID for the current generation
MAX_SILENCE_DURATION = 0.25  # Maximum silence between speech chunks (seconds)

# Set up a lock for thread safety
TTS_LOCK = threading.Lock()

def initialize_realtime_tts(kokoro_pipeline=None):
    """Initialize the real-time TTS system"""
    global TTS_PIPELINE, PLAYBACK_THREAD, PLAYBACK_ACTIVE
    
    try:
        # If Kokoro pipeline is provided, use it
        if kokoro_pipeline is not None:
            TTS_PIPELINE = kokoro_pipeline
        else:
            # Import and initialize Kokoro
            from kokoro import KPipeline
            print("Initializing Kokoro TTS pipeline for real-time streaming...")
            TTS_PIPELINE = KPipeline(lang_code='a')
        
        # Start the playback thread if not already running
        if PLAYBACK_THREAD is None or not PLAYBACK_THREAD.is_alive():
            PLAYBACK_ACTIVE = True
            PLAYBACK_THREAD = threading.Thread(target=_continuous_audio_playback)
            PLAYBACK_THREAD.daemon = True
            PLAYBACK_THREAD.start()
            print("Real-time TTS playback thread started")
            
        return True
    except Exception as e:
        print(f"Error initializing real-time TTS: {e}")
        return False

def _continuous_audio_playback():
    """Background thread for continuous audio playback"""
    global PLAYBACK_ACTIVE
    
    try:
        import sounddevice as sd
        import time
        
        print("Starting continuous audio playback thread")
        last_playback_end = time.time()
        
        while PLAYBACK_ACTIVE:
            try:
                # Try to get an audio chunk with a timeout to allow checking PLAYBACK_ACTIVE
                try:
                    audio_item = AUDIO_PLAYBACK_QUEUE.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                audio_data = audio_item['audio']
                text = audio_item['text']
                sample_rate = audio_item.get('sample_rate', 24000)
                
                # Calculate time since last playback ended
                current_time = time.time()
                silence_duration = current_time - last_playback_end
                
                # If we've had a long pause, print a notification
                if silence_duration > MAX_SILENCE_DURATION:
                    print(f"\n[Real-time TTS continuing...]")
                
                # Convert to numpy array if it's a torch tensor
                if hasattr(audio_data, 'numpy'):
                    audio_data = audio_data.numpy()
                
                # Play the audio
                if len(audio_data.shape) == 1:  # Mono audio
                    sd.play(audio_data, sample_rate)
                    
                    # Update last playback time
                    duration = len(audio_data) / sample_rate
                    
                    # Print what we're saying if it's more than just a few characters
                    if len(text.strip()) > 5:
                        print(f"\n[Speaking: '{text}']")
                    
                    # Wait for playback to finish
                    time.sleep(duration)
                    last_playback_end = time.time()
                    
                    # Mark as done
                    AUDIO_PLAYBACK_QUEUE.task_done()
                
            except Exception as e:
                print(f"Error in continuous playback: {e}")
                time.sleep(0.1)  # Avoid tight loop on error
    
    except Exception as e:
        print(f"Fatal error in playback thread: {e}")
        PLAYBACK_ACTIVE = False

def realtime_tts_process(text_chunk, generation_id=None, voice="af_heart", speed=1.0):
    """Process a chunk of text for real-time TTS
    
    Args:
        text_chunk: Text to convert to speech
        generation_id: Unique ID to track the current generation
        voice: Voice to use
        speed: Speech speed
    """
    global TTS_PIPELINE, CURRENT_GENERATION_ID
    
    # Skip empty chunks
    if not text_chunk.strip():
        return
    
    # Set or update the generation ID
    if generation_id is not None:
        CURRENT_GENERATION_ID = generation_id
    
    try:
        # Make sure TTS pipeline is initialized
        if TTS_PIPELINE is None:
            initialize_realtime_tts()
            if TTS_PIPELINE is None:
                print("Failed to initialize TTS pipeline")
                return
        
        # Generate speech for this chunk
        with TTS_LOCK:  # Ensure thread safety
            generator = TTS_PIPELINE(
                text_chunk, voice=voice,
                speed=speed
            )
            
            # Process each part and add to playback queue
            for gs, ps, audio in generator:
                # Skip if we've switched to a new generation
                if generation_id != CURRENT_GENERATION_ID and generation_id is not None:
                    print(f"Skipping outdated TTS chunk: '{gs}'")
                    break
                
                # Add to playback queue
                AUDIO_PLAYBACK_QUEUE.put({
                    'text': gs,
                    'audio': audio,
                    'sample_rate': 24000
                })
    
    except Exception as e:
        print(f"Error in real-time TTS processing: {e}")

def stop_realtime_tts():
    """Stop the real-time TTS system"""
    global PLAYBACK_ACTIVE, AUDIO_PLAYBACK_QUEUE
    
    PLAYBACK_ACTIVE = False
    
    # Clear the queue
    while not AUDIO_PLAYBACK_QUEUE.empty():
        try:
            AUDIO_PLAYBACK_QUEUE.get_nowait()
            AUDIO_PLAYBACK_QUEUE.task_done()
        except:
            break
    
    # Wait for playback thread to end
    if PLAYBACK_THREAD and PLAYBACK_THREAD.is_alive():
        PLAYBACK_THREAD.join(timeout=1.0)
    
    print("Real-time TTS stopped")

class RealtimeTTSProcessor:
    """Class to handle real-time LLM → TTS processing with smart buffering"""
    
    def __init__(self, voice="af_heart", speed=1.0, generation_id=None):
        """Initialize the processor
        
        Args:
            voice: Voice to use for TTS
            speed: Speed of speech
            generation_id: Unique ID for this generation run
        """
        self.voice = voice
        self.speed = speed
        self.generation_id = generation_id or str(int(time.time()))
        
        # Buffer for collecting tokens into meaningful chunks
        self.text_buffer = ""
        
        # Token buffer for more natural phrasing - this avoids awkward partial phrases
        self.token_buffer = []
        self.token_buffer_size = 10  # Buffer 10 tokens before starting playback
        self.token_buffer_active = True
        self.first_chunk_processed = False
        
        # Minimum size for processing (to avoid tiny chunks)
        self.min_chunk_size = 2  # characters (reduced from 3 to 2 for ultra-fast response)
        
        # Patterns for detecting good breakpoints
        self.sentence_pattern = re.compile(r'([.!?:;]+[\s"'']*)') 
        self.phrase_pattern = re.compile(r'([,][\s"'']*)') 
        self.word_boundary_pattern = re.compile(r'(\s+)')
        
        # Maximum buffer size before forcing processing
        self.max_buffer_size = 30  # characters (reduced from 50 to 30 for ultra-fast response)
        
        # Maximum words before processing regardless of punctuation
        self.max_words = 3  # (reduced from 5 to 3 for ultra-fast response)
        
        # Counter to track when we started buffering
        self.buffer_start_time = time.time()
        self.max_buffer_time = 0.1  # seconds (reduced from 0.25 to 0.1 for ultra-fast response)
        
        # Initialize the real-time TTS system
        initialize_realtime_tts()
    
    def process_token(self, token):
        """Process a new token from the LLM
        
        Args:
            token: New text token from the LLM
        """
        # Skip if token is whitespace-only
        if token.strip() == "":
            return
        
        # Add token to token buffer for initial buffering
        if self.token_buffer_active:
            self.token_buffer.append(token)
            
            # Check if we should switch from buffering to active processing
            if len(self.token_buffer) >= self.token_buffer_size:
                # We have enough tokens to start processing with good context
                self.text_buffer = ''.join(self.token_buffer)
                self.token_buffer = []
                self.token_buffer_active = False
                print(f"\n[TTS: Initial buffer filled, starting speech]")
            else:
                # Keep buffering
                return
        else:
            # Normal operation after initial buffering - add token to text buffer
            self.text_buffer += token
        
        # Don't process if buffer is too small
        if len(self.text_buffer.strip()) < self.min_chunk_size:
            return
        
        # Check if we should process based on buffer content
        should_process = False
        process_text = ""
        current_time = time.time()
        
        # Priority 1: Complete sentences (highest natural breakpoints)
        sentence_matches = list(self.sentence_pattern.finditer(self.text_buffer))
        if sentence_matches:
            # Process up to the last sentence terminator
            last_match = sentence_matches[-1]
            last_pos = last_match.end()
            process_text = self.text_buffer[:last_pos]
            self.text_buffer = self.text_buffer[last_pos:]
            should_process = True
            
            # After processing the first complete sentence, we can be more aggressive
            # with processing smaller chunks
            if not self.first_chunk_processed:
                self.first_chunk_processed = True
                print(f"\n[TTS: First complete sentence detected, speech flowing]")
        
        # Priority 2: Phrases (commas for natural pauses)
        elif len(self.text_buffer.split()) >= 4 and list(self.phrase_pattern.finditer(self.text_buffer)):
            phrase_matches = list(self.phrase_pattern.finditer(self.text_buffer))
            last_match = phrase_matches[-1]
            last_pos = last_match.end()
            process_text = self.text_buffer[:last_pos]
            self.text_buffer = self.text_buffer[last_pos:]
            should_process = True
        
        # Priority 3: Maximum word count exceeded
        elif len(self.text_buffer.split()) >= self.max_words:
            # Find the last word boundary to process cleanly
            word_matches = list(self.word_boundary_pattern.finditer(self.text_buffer))
            if word_matches:
                # Process up to the last complete word
                last_match = word_matches[-1]
                last_pos = last_match.end()
                process_text = self.text_buffer[:last_pos]
                self.text_buffer = self.text_buffer[last_pos:]
            else:
                # No word boundaries, process everything
                process_text = self.text_buffer
                self.text_buffer = ""
            should_process = True
        
        # Priority 4: Maximum buffer size exceeded
        elif len(self.text_buffer) >= self.max_buffer_size:
            # Find the last word boundary to process cleanly
            word_matches = list(self.word_boundary_pattern.finditer(self.text_buffer))
            if word_matches:
                # Process up to the last complete word
                last_match = word_matches[-1]
                last_pos = last_match.end()
                process_text = self.text_buffer[:last_pos]
                self.text_buffer = self.text_buffer[last_pos:]
            else:
                # No word boundaries, process half the buffer
                mid_point = len(self.text_buffer) // 2
                process_text = self.text_buffer[:mid_point]
                self.text_buffer = self.text_buffer[mid_point:]
            should_process = True
        
        # Priority 5: Buffer has been waiting too long
        elif current_time - self.buffer_start_time > self.max_buffer_time and len(self.text_buffer.strip()) > 0:
            # Find the last word boundary if possible
            word_matches = list(self.word_boundary_pattern.finditer(self.text_buffer))
            if word_matches:
                # Process up to the last complete word
                last_match = word_matches[-1]
                last_pos = last_match.end()
                process_text = self.text_buffer[:last_pos]
                self.text_buffer = self.text_buffer[last_pos:]
            else:
                # No word boundaries, process everything
                process_text = self.text_buffer
                self.text_buffer = ""
            should_process = True
        
        # Process the text if needed
        if should_process and process_text.strip():
            realtime_tts_process(
                process_text.strip(),
                generation_id=self.generation_id,
                voice=self.voice,
                speed=self.speed
            )
            # Reset buffer timer
            self.buffer_start_time = current_time
    
    def finalize(self):
        """Process any remaining text in the buffer"""
        if self.text_buffer.strip():
            realtime_tts_process(
                self.text_buffer.strip(),
                generation_id=self.generation_id,
                voice=self.voice,
                speed=self.speed
            )
            self.text_buffer = ""
