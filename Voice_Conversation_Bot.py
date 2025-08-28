"""
Voice Conversation Bot - Complete Workflow

This script provides a complete voice conversation experience:
1. Records audio from your microphone
2. Transcribes the audio using Whisper
3. Sends the transcription to GPT for a response
4. Converts the GPT response to speech using Kokoro
5. Plays the audio response

Everything in one seamless workflow!
"""

import os
import sys
import time
import wave
import tempfile
import argparse
import subprocess
import threading
import signal
import numpy as np
from datetime import datetime

# Add modules directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
modules_dir = os.path.join(current_dir, "modules")
if os.path.exists(modules_dir) and modules_dir not in sys.path:
    sys.path.append(modules_dir)

# Global model caches for faster response
WHISPER_MODEL = None
KOKORO_PIPELINE = None
MODELS_LOADED = False
TTS_PREWARMED = False
MODEL_PREWARMED = False
STREAMING_STT_LLM_ACTIVE = False

def ensure_kokoro_environment():
    """Make sure we're running in the correct environment for Kokoro"""
    # Check if we should restart with kokoro Python
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    kokoro_python = os.path.join(parent_dir, "kokoro-env", "Scripts", "python.exe")
    
    if os.path.exists(kokoro_python) and not sys.executable.lower() == kokoro_python.lower():
        print(f"Restarting with kokoro Python interpreter: {kokoro_python}")
        script_path = os.path.abspath(__file__)
        
        # Use Popen instead of run to avoid waiting for the process to complete
        subprocess.Popen([kokoro_python, script_path], shell=False)
        sys.exit(0)
    
    # Ensure kokoro module can be found
    kokoro_site_packages = os.path.join(parent_dir, "kokoro-env", "Lib", "site-packages")
    if kokoro_site_packages not in sys.path:
        sys.path.insert(0, kokoro_site_packages)
    
    print(f"Using Python interpreter: {sys.executable}")
    print(f"Added to Python path: {kokoro_site_packages}")

def install_requirements():
    """Install required packages"""
    packages = [
        "pyaudio",
        "openai-whisper",
        "numpy",
        "ollama",
        "sounddevice"  # For streaming audio playback
    ]
    
    print("Checking and installing required packages...")
    for package in packages:
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", package], check=True)
            print(f"Successfully installed/verified {package}")
        except subprocess.SubprocessError as e:
            print(f"Error installing {package}: {e}")
            return False
    
    # Check for ffmpeg
    try:
        import shutil
        if shutil.which("ffmpeg") is None:
            print("\nWARNING: ffmpeg executable not found in PATH.")
            print("Whisper requires ffmpeg to be installed for processing audio files.")
            print("Please install ffmpeg from: https://ffmpeg.org/download.html")
            print("Or use your system's package manager (e.g., apt, brew, etc.)")
            return False
    except Exception as e:
        print(f"Error checking for ffmpeg: {e}")
    
    return True

class MicrophoneRecorder:
    def __init__(self, rate=16000, channels=1, chunk_size=1024, audio_format=None, silence_threshold=500, silence_duration=0.5, debug=False, auto_threshold=False, smart_silence=False, no_timeout=False, filler_words_mode=False, incremental_mode=False, initial_timeout=3.0):
        # Import pyaudio here to allow for installation if needed
        import pyaudio
        
        self.rate = rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.format = audio_format or pyaudio.paInt16
        self.pyaudio = pyaudio
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.frames = []
        self.is_recording = False
        self.stop_event = threading.Event()
        self.debug = debug  # Debug mode flag
        
        # Initial timeout (longer timeout before first speech is detected)
        self.initial_timeout = initial_timeout
        self.initial_timeout_active = True
        self.started_speaking = False
        
        # Incremental processing mode
        self.incremental_mode = incremental_mode
        self.incremental_buffer = bytearray()
        self.incremental_buffer_frames = 0
        self.incremental_buffer_max_frames = int(2.0 * self.rate / self.chunk_size)  # 2 seconds buffer
        self.incremental_processing_callback = None
        self.incremental_buffer_id = 0
        self.transcription_queue = None  # Queue for sending transcriptions
        self.response_queue = None  # Queue for receiving responses
        
        # Silence detection parameters
        self.silence_threshold = silence_threshold  # RMS threshold for silence
        self.silence_duration = silence_duration  # seconds of silence to trigger stop
        self.silence_frames = 0  # consecutive silent frames
        self.frames_per_second = self.rate / self.chunk_size  # frames per second
        self.max_silence_frames = int(self.silence_duration * self.frames_per_second)  # max silent frames
        
        # Auto threshold detection
        self.auto_threshold = auto_threshold
        self.rms_values = []  # Store recent RMS values for auto-threshold
        self.last_rms = 0  # For smoothing
        
        # Smart silence detection (speech recognition based)
        self.smart_silence = smart_silence
        self.buffer_duration = 3.0  # seconds of audio to buffer for speech recognition
        self.buffer_size = int(self.buffer_duration * self.rate / self.chunk_size)
        self.speech_detected = False
        self.last_speech_time = time.time()
        self.speech_timeout = 2.0  # seconds of no speech before stopping
        
        # No timeout mode - will record until manually stopped
        self.no_timeout = no_timeout
        
        # Filler words mode - more forgiving about pauses and filler words
        self.filler_words_mode = filler_words_mode
        # If filler words mode is enabled, use a longer timeout and buffer
        if filler_words_mode:
            self.speech_timeout = 3.5  # Extend timeout for filler words mode
            self.silence_duration = silence_duration * .5  # Increase silence duration
            self.max_silence_frames = int(self.silence_duration * self.frames_per_second)  # Recalculate
        
    def start_recording(self):
        """Start recording from the microphone"""
        if self.is_recording:
            print("Already recording!")
            return
            
        # Open the microphone stream
        self.stream = self.audio.open(
            format=self.format,
            channels=self.channels,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        self.frames = []
        self.is_recording = True
        self.stop_event.clear()
        self.silence_frames = 0  # Reset silence counter
        
        # If incremental mode is enabled, reset the buffer
        if self.incremental_mode:
            self.incremental_buffer = bytearray()
            self.incremental_buffer_frames = 0
            self.incremental_buffer_id = 0
        
        # If auto-threshold is enabled, calibrate the silence threshold
        if self.auto_threshold:
            self._calibrate_silence_threshold()
        
        # Start the recording thread
        self.recording_thread = threading.Thread(target=self._record)
        self.recording_thread.daemon = True
        self.recording_thread.start()
        
        print("Recording started... (Will stop after a pause of ~{:.1f} seconds)".format(self.silence_duration))
        if self.auto_threshold:
            print(f"Using auto-calibrated silence threshold: {self.silence_threshold}")
        if self.incremental_mode:
            print("Incremental processing mode enabled. Processing speech while you talk...")
        
    def _calibrate_silence_threshold(self):
        """Calibrate the silence threshold based on ambient noise"""
        if not self.stream:
            return
            
        print("Calibrating silence threshold... Please remain silent for 2 seconds.")
        
        # Collect 2 seconds of ambient noise
        ambient_frames = []
        for _ in range(int(2 * self.rate / self.chunk_size)):
            try:
                data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                ambient_frames.append(np.frombuffer(data, dtype=np.int16))
            except Exception as e:
                if self.debug:
                    print(f"Error during calibration: {e}")
                break
        
        if ambient_frames:
            # Calculate the RMS of ambient noise
            ambient_data = np.concatenate(ambient_frames)
            ambient_rms = np.sqrt(np.mean(np.square(ambient_data.astype(np.float32))))
            
            # Set threshold to be 1.2x the ambient noise level - lower multiplier to be more sensitive
            # Also cap the threshold at a reasonable level to ensure speech is detected
            self.silence_threshold = max(200, min(800, int(ambient_rms * 1.2)))
            print(f"Ambient noise level: {int(ambient_rms)}, new silence threshold: {self.silence_threshold}")
            
            # Now ask user to say something to calibrate speech level
            print("\nNow please say something for 2 seconds to calibrate speech detection...")
            speech_frames = []
            for _ in range(int(2 * self.rate / self.chunk_size)):
                try:
                    data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                    speech_frames.append(np.frombuffer(data, dtype=np.int16))
                except Exception as e:
                    if self.debug:
                        print(f"Error during speech calibration: {e}")
                    break
            
            if speech_frames:
                # Calculate the RMS of speech
                speech_data = np.concatenate(speech_frames)
                speech_rms = np.sqrt(np.mean(np.square(speech_data.astype(np.float32))))
                
                # Adjust threshold based on speech level if it's significantly higher than ambient
                if speech_rms > ambient_rms * 1.5:
                    # Set threshold to be halfway between ambient noise and speech
                    self.silence_threshold = int((ambient_rms + speech_rms) / 3)
                    print(f"Speech level: {int(speech_rms)}, adjusted silence threshold: {self.silence_threshold}")
        else:
            print("Calibration failed, using default threshold.")
            self.silence_threshold = 300  # Lower default threshold
            
        # Reset rms values
        self.rms_values = []
        
    def _detect_speech_in_buffer(self, audio_data):
        """Use speech recognition to determine if there's speech in the audio buffer"""
        if not self.smart_silence:
            return False
            
        try:
            # Save buffer to a temporary WAV file
            temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
            temp_file_path = temp_file.name
            temp_file.close()
            
            with wave.open(temp_file_path, 'wb') as wf:
                wf.setnchannels(self.channels)
                wf.setsampwidth(self.audio.get_sample_size(self.format))
                wf.setframerate(self.rate)
                wf.writeframes(audio_data)
            
            # Use whisper to check for speech
            import whisper
            
            # Use the tiny model for quick checks
            model = whisper.load_model("tiny")
            result = model.transcribe(
                temp_file_path,
                fp16=False,
                language="en"
            )
            
            # Clean up temp file
            os.unlink(temp_file_path)
            
            # Check if any text was detected
            transcribed_text = result["text"].strip()
            
            # When in filler words mode, be more lenient with detected speech
            # Consider filler words as valid speech indicators
            if self.filler_words_mode:
                # Common filler words and sounds
                filler_words = ["um", "uh", "er", "hmm", "like", "you know", "so", "well", "actually", "basically"]
                
                # Check if the transcription contains any filler words
                # or if it's very short (could be a partial word or utterance)
                has_speech = (len(transcribed_text) > 0 or 
                             any(filler in transcribed_text.lower() for filler in filler_words))
                
                if has_speech and self.debug:
                    if transcribed_text:
                        print(f"\nDEBUG: Speech detected in buffer: '{transcribed_text}'")
                    else:
                        print(f"\nDEBUG: Possible filler words or utterance detected")
                
                return has_speech
            else:
                # Standard speech detection
                has_speech = len(transcribed_text) > 0
                
                if has_speech and self.debug:
                    print(f"\nDEBUG: Speech detected in buffer: '{transcribed_text}'")
                
                return has_speech
            
        except Exception as e:
            if self.debug:
                print(f"\nDEBUG: Error in speech detection: {e}")
            return False
            
    def set_incremental_processing(self, transcription_queue, response_queue):
        """Set up incremental processing mode with queues for communication"""
        self.incremental_mode = True
        self.transcription_queue = transcription_queue
        self.response_queue = response_queue
        
    def _process_incremental_buffer(self):
        """Process the current incremental buffer for speech-to-text"""
        if not self.incremental_mode or not self.transcription_queue:
            return
            
        try:
            # Only process if we have enough audio data
            if len(self.incremental_buffer) > 0:
                # Import here to prevent circular imports
                from incremental_streaming_module import process_audio_buffer
                
                # Process the buffer
                process_audio_buffer(
                    self.incremental_buffer, 
                    self.transcription_queue,
                    buffer_id=self.incremental_buffer_id
                )
                
                # Increment buffer ID
                self.incremental_buffer_id += 1
                
                # Reset buffer after processing
                self.incremental_buffer = bytearray()
                self.incremental_buffer_frames = 0
                
        except Exception as e:
            if self.debug:
                print(f"\nDEBUG: Error in incremental processing: {e}")
    
    def _record(self):
        """Thread function that reads audio data from the microphone"""
        try:
            # Initialize variables for speech detection
            speaking_frames = 0  # Count of frames with speech detected
            min_speaking_frames = 2  # Reduced from 3 to 2 for better sensitivity to soft speech
            
            # Keep track of last several RMS values for better speech detection
            rms_history = []
            
            # For smart silence detection
            audio_buffer = bytearray()
            buffer_frames = 0
            last_check_time = time.time()
            
            # Incremental processing variables
            last_incremental_process_time = time.time()
            incremental_process_interval = 1.0  # Process every 1 second for incremental mode
            
            while self.is_recording and not self.stop_event.is_set():
                try:
                    data = self.stream.read(self.chunk_size, exception_on_overflow=False)
                    self.frames.append(data)
                    
                    # Add to incremental buffer if in incremental mode
                    if self.incremental_mode:
                        self.incremental_buffer += data
                        self.incremental_buffer_frames += 1
                        
                        # Process incremental buffer at regular intervals
                        current_time = time.time()
                        if (current_time - last_incremental_process_time >= incremental_process_interval and 
                            self.incremental_buffer_frames >= self.incremental_buffer_max_frames / 2):  # At least half a buffer
                            self._process_incremental_buffer()
                            last_incremental_process_time = current_time
                    
                    # Add to buffer for smart silence detection
                    if self.smart_silence:
                        audio_buffer.extend(data)
                        buffer_frames += 1
                        
                        # If buffer is full, remove oldest chunk
                        if buffer_frames > self.buffer_size:
                            audio_buffer = audio_buffer[len(data):]
                            buffer_frames -= 1
                        
                        # Check for speech every 1 second
                        current_time = time.time()
                        if current_time - last_check_time > 1.0:
                            if self._detect_speech_in_buffer(bytes(audio_buffer)):
                                self.speech_detected = True
                                self.last_speech_time = current_time
                                self.silence_frames = 0  # Reset silence counter
                                if self.debug:
                                    print(f"\nDEBUG: Speech detected, resetting silence counter")
                            elif (not self.no_timeout) and self.speech_detected and current_time - self.last_speech_time > self.speech_timeout:
                                # No speech detected for speech_timeout seconds after speech was detected
                                # Skip this check if no_timeout is enabled
                                if self.debug:
                                    print(f"\nDEBUG: No speech for {self.speech_timeout}s, stopping recording")
                                print(f"\nNo speech detected for {self.speech_timeout} seconds, stopping recording...")
                                self.stop_recording()
                                break
                            
                            last_check_time = current_time
                    
                    # Visualize audio level and check for silence
                    if len(self.frames) % 2 == 0:  # Process every 2 chunks
                        rms = self._calculate_rms(data)
                        self._show_audio_level(rms)
                        
                        # Add to history and keep limited length
                        rms_history.append(rms)
                        if len(rms_history) > 10:
                            rms_history.pop(0)
                        
                        # Calculate a short-term average of RMS values
                        avg_rms = sum(rms_history) / len(rms_history) if rms_history else rms
                        
                        # Determine if this is speech or silence with a more forgiving threshold
                        # Use 80% of threshold for better speech detection in soft voices
                        is_silence = rms < (self.silence_threshold * 0.8)
                        
                        if is_silence:
                            # This frame is silence
                            self.silence_frames += 1
                            speaking_frames = max(0, speaking_frames - 1)  # Decay speaking counter gradually
                            
                            if self.debug and self.silence_frames % 10 == 0:
                                print(f"\nDEBUG: Silence detected - frames: {self.silence_frames}/{self.max_silence_frames}")
                                
                            # Only stop based on silence if not in no-timeout mode and:
                            # 1. We're not using smart silence detection, or
                            # 2. No speech has been detected yet
                            # Determine which silence duration to use based on whether we're in initial timeout
                            current_max_silence_frames = int(self.initial_timeout * self.frames_per_second) if self.initial_timeout_active else self.max_silence_frames
                            
                            if (not self.no_timeout) and (not self.smart_silence or not self.speech_detected) and self.silence_frames >= current_max_silence_frames:
                                if self.initial_timeout_active:
                                    print(f"\nDetected silence for {self.initial_timeout} seconds (initial timeout), stopping recording...")
                                else:
                                    print("\nDetected silence for {:.1f} seconds, stopping recording...".format(self.silence_duration))
                                self.stop_recording()
                                break
                        else:
                                # This frame has sound
                                speaking_frames += 2  # Increment by 2 to be more responsive to speech
                                
                                # Only reset silence counter if we've detected enough frames with speech
                                # This prevents brief noises from resetting the counter
                                if speaking_frames >= min_speaking_frames:
                                    if self.debug and self.silence_frames > 0:
                                        print(f"\nDEBUG: Speech detected! Resetting silence counter from {self.silence_frames} to 0")
                                    self.silence_frames = 0
                                    
                                    # If this is the first time we've detected speech, switch from initial timeout to regular timeout
                                    if self.initial_timeout_active and not self.started_speaking:
                                        self.started_speaking = True
                                        self.initial_timeout_active = False
                                        if self.debug:
                                            print(f"\nDEBUG: First speech detected, switching from initial timeout ({self.initial_timeout}s) to regular timeout ({self.silence_duration}s)")
                                    
                                    # For filler words mode: also update last_speech_time
                                    if self.filler_words_mode and self.smart_silence:
                                        self.last_speech_time = time.time()
                                        if self.debug:
                                            print(f"\nDEBUG: Updated last_speech_time due to audio level detection (filler words mode)")                        
                except Exception as e:
                    print(f"Error reading from stream: {e}")
                    break
                    
        except KeyboardInterrupt:
            pass
        finally:
            if self.stream:
                self.stream.stop_stream()
    
    def _calculate_rms(self, data):
        """Calculate RMS (root mean square) of audio data"""
        try:
            # Convert bytes to numpy array
            audio_data = np.frombuffer(data, dtype=np.int16)
            
            # Apply a small amount of noise floor to prevent ultra-quiet sounds from being interpreted as silence
            # Calculate RMS level with a small epsilon to avoid division by zero
            rms = np.sqrt(np.mean(np.square(audio_data.astype(np.float32))) + 1e-10)
            
            # Apply soft-voice amplification - significantly boost low-level signals
            # This makes the system much more sensitive to soft speech
            if rms < 200:
                # Apply an aggressive boost to very soft speech (exponential curve for values under 200)
                boost_factor = 3.0 - (rms / 200) * 1.0  # Boost factor from 2.0 to 3.0 for very soft speech
                rms = rms * boost_factor
            else:
                # Apply voice-biased processing: voice tends to be in the middle frequencies
                # This is a simple approximation without doing a full FFT
                # We'll slightly amplify the RMS value to make voice detection more sensitive
                rms = rms * 1.5
            
            # Apply smoothing to avoid erratic changes
            if hasattr(self, 'last_rms'):
                # Smooth the RMS value (60% previous, 40% current) to avoid quick fluctuations
                # Using less smoothing to be more responsive to soft speech
                rms = 0.6 * self.last_rms + 0.4 * rms
            
            # Store for next smoothing
            self.last_rms = rms
            
            return rms
        except Exception as e:
            if self.debug:
                print(f"\nDEBUG: Error in RMS calculation: {e}")
            return 0
                
    def _show_audio_level(self, rms):
        """Display a simple audio level meter in the console"""
        try:
            # Normalize to 0-50 range for display
            level = int(min(50, max(0, rms / 100)))
            
            # Print the level meter with color indication
            bar = "█" * level + "░" * (50 - level)
            
            # Show whether we're in a silent period or active speech
            is_silence = rms < self.silence_threshold
            
            if is_silence:
                # Show remaining silence time if we're in a silent period
                remaining = max(0, (self.max_silence_frames - self.silence_frames) / self.frames_per_second)
                if self.filler_words_mode:
                    status = f"PAUSE: {remaining:.1f}s remaining (filler words mode - more tolerant of pauses)"
                else:
                    status = f"SILENCE: {remaining:.1f}s remaining before stop"
            else:
                # Indicate active speech detection
                if self.filler_words_mode:
                    status = f"SPEAKING: (filler words mode active - um, uh, pauses allowed)"
                else:
                    status = f"SPEAKING: (silence timer reset)"
                
            # Format the output with RMS value
            print(f"\rRecording: {bar} [{int(rms)}] | {status}", end="")
            
        except Exception as e:
            # Ignore visualization errors
            if self.debug:
                print(f"\nDEBUG: Error in audio visualization: {e}")
            pass
    
    def stop_recording(self):
        """Stop the recording"""
        if not self.is_recording:
            return
            
        self.is_recording = False
        self.stop_event.set()
        
        if self.recording_thread and self.recording_thread != threading.current_thread():
            # Only join if we're not in the recording thread itself
            self.recording_thread.join(timeout=2.0)
            
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None
            
        print("\nRecording stopped.")
        
    def save_to_wav(self, filename):
        """Save the recorded audio to a WAV file"""
        if not self.frames:
            print("No audio data to save!")
            return False
            
        try:
            wf = wave.open(filename, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.audio.get_sample_size(self.format))
            wf.setframerate(self.rate)
            wf.writeframes(b''.join(self.frames))
            wf.close()
            print(f"Audio saved to {filename}")
            return True
        except Exception as e:
            print(f"Error saving audio: {e}")
            return False
            
    def close(self):
        """Clean up resources"""
        if self.is_recording:
            self.stop_recording()
            
        self.audio.terminate()

def transcribe_audio_to_text(audio_file_path, output_file_path, model_size="base", language=None):
    """
    Transcribe audio file to text using OpenAI's Whisper
    and save it to the specified output file
    """
    global WHISPER_MODEL
    
    try:
        # Import whisper here to allow for installation if needed
        import whisper
        import gc
        import torch
        
        start_time = time.time()
        
        # Use preloaded model if available, otherwise load it
        if WHISPER_MODEL is None:
            print(f"Loading Whisper model ({model_size})...")
            WHISPER_MODEL = whisper.load_model(model_size)
        else:
            print(f"Using preloaded Whisper model...")
        
        # Transcribe audio file
        print(f"Transcribing audio from {audio_file_path}...")
        result = WHISPER_MODEL.transcribe(
            audio_file_path,
            language=language,
            fp16=False,  # Set to True if you have GPU support
        )
        
        # Get the transcribed text
        transcribed_text = result["text"].strip()
        
        # Save to output file
        with open(output_file_path, "w", encoding="utf-8") as file:
            file.write(transcribed_text)
        
        end_time = time.time()
        print(f"Transcription successful in {end_time - start_time:.2f} seconds! Text saved to {output_file_path}")
        print("-" * 30)
        print("You said:")
        print(transcribed_text)
        print("-" * 30)
        
        # Don't delete the model since we're keeping it cached
        # Only clean up the result to prevent memory build-up
        del result
        gc.collect()
        
        return transcribed_text
    
    except ImportError:
        print("Required modules not installed. Installing...")
        if install_requirements():
            print("Required packages installed successfully. Please run the script again.")
        else:
            print("Failed to install required packages.")
        return None
    except Exception as e:
        print(f"Error transcribing audio: {e}")
        return None

def generate_gpt_text(prompt, system_prompt=None, use_streaming=True, model="mistral:latest", stream_tts=False, realtime_tts=False, use_semantic_cache=False, cache_threshold=0.85):
    """Generate text from GPT model and save it to GPT_response.txt
    
    Args:
        prompt: The user's prompt/question
        system_prompt: Optional system instructions
        use_streaming: Whether to use streaming mode for faster initial response
        model: The model name to use (defaults to mistral:latest)
        stream_tts: Whether to stream TTS as GPT text is generated
        realtime_tts: Whether to use real-time token-level TTS chaining
        use_semantic_cache: Whether to use semantic caching
        cache_threshold: Similarity threshold for semantic cache
    """
    try:
        import ollama
        import gc
        import re
        import socket
        
        # Check if semantic caching is enabled
        if use_semantic_cache:
            try:
                import semantic_cache
                
                # Initialize the semantic cache with the current model
                cache = semantic_cache.get_cache(model_name=model, similarity_threshold=cache_threshold)
                
                # Check if there's a cached response for this prompt
                cache_entry = semantic_cache.get_from_cache(prompt)
                
                if cache_entry:
                    print("\nUsing cached response for similar prompt")
                    
                    # Get the cached response
                    generated_text = cache_entry["response"]
                    
                    # Write to file for consistency
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    text_file_path = os.path.join(current_dir, "GPT_response.txt")
                    with open(text_file_path, "w", encoding="utf-8") as file:
                        file.write(generated_text)
                    
                    # If there's a cached audio file, we can use it directly
                    if cache_entry.get("audio_file") and os.path.exists(cache_entry["audio_file"]):
                        print(f"Using cached audio file: {cache_entry['audio_file']}")
                        return generated_text, cache_entry["audio_file"]
                    
                    # Otherwise, we'll need to generate the audio again
                    return generated_text, None
            except ImportError:
                print("Semantic cache module not found, proceeding without caching")
        
        # Check if Ollama is running before attempting to connect
        try:
            # Attempt to connect to Ollama's default port
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)  # 2 second timeout
            result = sock.connect_ex(('localhost', 11434))
            sock.close()
            
            if result != 0:
                print("\nERROR: Cannot connect to Ollama service.")
                print("Please make sure Ollama is installed and running.")
                print("You can start Ollama by opening a separate terminal and running 'ollama serve'")
                print("For more information, visit: https://github.com/ollama/ollama")
                return "I'm sorry, but I can't generate a response right now because the language model service isn't running. Please start Ollama and try again."
        except Exception as e:
            print(f"Error checking Ollama connection: {e}")
        
        start_time = time.time()
        
        # Read system prompt from GPT_prompt.txt if not provided
        if system_prompt is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            system_prompt_path = os.path.join(current_dir, "GPT_prompt.txt")
            
            if os.path.exists(system_prompt_path):
                with open(system_prompt_path, "r", encoding="utf-8") as file:
                    system_prompt = file.read().strip()
            
            if not system_prompt:
                # Use concise instructions optimized for phi4-mini-reasoning
                system_prompt = "You are a helpful, concise AI assistant in a voice conversation. Provide accurate, thoughtful responses while keeping them brief. Use your reasoning abilities to understand context and give relevant answers. Aim for 1-2 clear sentences when possible."
        
        # Combine prompts
        combined_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        
        print("Generating response from AI model...")
        print("-" * 30)
        print("Prompt sent to AI:")
        print(combined_prompt)
        print("-" * 30)
        
        # Set parameters optimized for speed while maintaining quality
        options = {
            "num_predict": 150,     # Slightly reduced max tokens for faster completion
            "temperature": 0.3,     # Very low temperature for minimal rambling and faster token generation
            "top_k": 20,            # More aggressive top_k filtering for faster generation
            "top_p": 0.8,           # Slightly lower top_p for faster sampling
            "repeat_penalty": 1.1,  # Slight penalty for repetition
            # Speed optimization parameters
            "num_ctx": 512,         # Reduce context window for faster processing
            "seed": 42,             # Fixed seed for consistent, faster startup
            "num_thread": 4,        # Optimize thread usage for generation
            "num_gpu": 1,           # Use GPU efficiently
            "mirostat_mode": 0,     # Disable mirostat for faster generation
            "stop": ["\n\n", "###", "User:"]  # Add stop sequences to end generation earlier
        }
        
        generated_text = ""
        current_dir = os.path.dirname(os.path.abspath(__file__))
        text_file_path = os.path.join(current_dir, "GPT_response.txt")
        
        # For streaming TTS
        tts_buffer = ""
        tts_buffer_size = 5  # Reduced from 15 to 5 words for faster TTS streaming
        last_tts_position = 0
        sentence_pattern = re.compile(r'([.!?:;]+[\s"'']*)') 
        tts_streaming_active = stream_tts and not realtime_tts  # Only use normal streaming if realtime isn't enabled
        tts_complete_text = ""  # Store all generated text for final TTS if needed
        
        # For real-time TTS chaining
        realtime_tts_processor = None
        if realtime_tts:
            try:
                from realtime_tts_chaining import RealtimeTTSProcessor
                generation_id = str(int(time.time()))
                realtime_tts_processor = RealtimeTTSProcessor(
                    voice="af_heart",
                    speed=1.0,
                    generation_id=generation_id
                )
                print("\nReal-time TTS chaining active - speaking as tokens are generated...")
            except ImportError as e:
                print(f"Failed to import real-time TTS module: {e}")
                print("Falling back to normal streaming TTS")
                tts_streaming_active = stream_tts
                realtime_tts = False
        
        if use_streaming:
            print("Using streaming mode for faster response...")
            # Stream the response for faster initial output
            print("Response: ", end="", flush=True)
            
            # Open file for writing the streamed response
            with open(text_file_path, "w", encoding="utf-8") as file:
                stream_start = time.time()
                first_token_time = None
                
                for chunk in ollama.generate(
                    model=model,
                    prompt=combined_prompt,
                    options=options,
                    stream=True
                ):
                    chunk_text = chunk.get('response', '')
                    if chunk_text:
                        # Record time of first token
                        if first_token_time is None:
                            first_token_time = time.time()
                            print(f"\n[First token received in {first_token_time - stream_start:.2f}s]")
                        
                        # Append to overall response
                        generated_text += chunk_text
                        tts_complete_text += chunk_text
                        
                        # Write to file incrementally
                        file.write(chunk_text)
                        file.flush()
                        
                        # Print to console
                        print(chunk_text, end="", flush=True)
                        
                        # Handle real-time token-level TTS - process every token immediately
                        if realtime_tts and realtime_tts_processor:
                            # Process each token as it arrives for immediate TTS conversion
                            realtime_tts_processor.process_token(chunk_text)
                        # Handle standard streaming TTS - process in chunks
                        elif tts_streaming_active:
                            # Add the new chunk to our buffer
                            tts_buffer += chunk_text
                            
                            # Check if we have a complete sentence or enough words
                            should_process = False
                            process_text = ""
                            
                            # Priority 1: Look for sentence terminators for natural breaks
                            sentence_matches = list(sentence_pattern.finditer(tts_buffer))
                            if sentence_matches:
                                # Get the position of the last sentence terminator
                                last_match = sentence_matches[-1]
                                last_pos = last_match.end()
                                
                                # Extract the complete sentence(s)
                                process_text = tts_buffer[:last_pos]
                                tts_buffer = tts_buffer[last_pos:]
                                should_process = True
                            
                            # Priority 2: If no sentence but buffer getting too large, process it
                            elif len(tts_buffer.split()) >= tts_buffer_size:
                                # Just process what we have
                                process_text = tts_buffer
                                tts_buffer = ""
                                should_process = True
                            
                            # If we should process text, do it now
                            if should_process and process_text.strip():
                                # Pass both the text and audio to play_audio_chunk
                                text_to_speech(
                                    process_text.strip(),
                                    output_filename=f"stream_{last_tts_position}.wav",
                                    voice="af_heart",
                                    streaming=True,
                                    chunk_callback=play_audio_chunk
                                )
                                last_tts_position += 1
                
                # Process any remaining text in buffer
                if realtime_tts and realtime_tts_processor:
                    # Finalize real-time TTS processing
                    realtime_tts_processor.finalize()
                elif tts_streaming_active and tts_buffer.strip():
                    text_to_speech(
                        tts_buffer.strip(),
                        output_filename=f"stream_{last_tts_position}.wav",
                        voice="af_heart",
                        streaming=True,
                        chunk_callback=play_audio_chunk
                    )
                
                # Print newline after streaming completes
                print()
        else:
            # Standard non-streaming mode
            response = ollama.generate(
                model=model,
                prompt=combined_prompt,
                options=options
            )
            generated_text = response["response"]
            tts_complete_text = generated_text

            # Save the generated text to GPT_response.txt
            with open(text_file_path, "w", encoding="utf-8") as file:
                file.write(generated_text)
            
            print(f"Response: {generated_text}")
            
            # Handle real-time TTS in non-streaming mode (rare but possible)
            if realtime_tts:
                try:
                    from realtime_tts_chaining import RealtimeTTSProcessor, realtime_tts_process
                    # For non-streaming mode, just process the whole text at once
                    realtime_tts_process(
                        generated_text,
                        generation_id=str(int(time.time())),
                        voice="af_heart",
                        speed=1.0
                    )
                except ImportError:
                    print("Failed to import real-time TTS module")
        
        end_time = time.time()
        print(f"\nGPT response generated in {end_time - start_time:.2f} seconds")
        print("-" * 30)
        
        # Clean up
        gc.collect()
        
        # Add to semantic cache if enabled
        if use_semantic_cache and generated_text:
            try:
                import semantic_cache
                
                # Add to cache with audio file if available
                audio_file_path = os.path.join(current_dir, "output.wav")
                if os.path.exists(audio_file_path):
                    semantic_cache.add_to_cache(prompt, generated_text, audio_file_path)
                else:
                    semantic_cache.add_to_cache(prompt, generated_text)
                
                print("Response added to semantic cache")
            except ImportError:
                # Silently continue if semantic cache is not available
                pass
        
        return generated_text
    except ImportError:
        print("Ollama module not found. Installing...")
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "ollama"], check=True)
            print("Ollama installed successfully. Please run the script again.")
        except subprocess.SubprocessError as e:
            print(f"Error installing ollama: {e}")
        return None
    except Exception as e:
        print(f"Error generating text: {e}")
        return None

def text_to_speech(text, output_filename="output.wav", voice="af_heart", speed=1.0, streaming=False, chunk_callback=None):
    """Convert text to speech using Kokoro pipeline
    
    Args:
        text: The text to convert to speech
        output_filename: The filename to save the audio to
        voice: The voice to use
        speed: The speed of the speech
        streaming: Whether to stream the audio as it's generated
        chunk_callback: A callback function to call with each audio chunk when streaming
    """
    global KOKORO_PIPELINE, TTS_PREWARMED
    
    # Check if TTS prewarmer is available and can help
    tts_prewarmer_ready = False
    if TTS_PREWARMED:
        try:
            from tts_prewarmer import get_tts_ready_state, wait_for_tts_ready
            tts_prewarmer_ready = get_tts_ready_state() or wait_for_tts_ready(timeout=0.1)
            if tts_prewarmer_ready:
                print("Using prewarmed TTS system - ready for immediate response")
        except ImportError:
            pass
    
    try:
        # Import kokoro and other dependencies
        from kokoro import KPipeline
        import torch
        import soundfile as sf
        import gc
        import re  # Add re import for regex text processing
        
        start_time = time.time()
        
        if not streaming:
            print("Converting text to speech...")
            print(f"Text to convert: {text[:100]}..." if len(text) > 100 else f"Text to convert: {text}")
        else:
            print("Streaming text to speech...")
        
        # Use preloaded pipeline if available, otherwise initialize it
        if KOKORO_PIPELINE is None:
            print("Initializing Kokoro text-to-speech pipeline...")
            KOKORO_PIPELINE = KPipeline(lang_code='a')
        else:
            print("Using preloaded Kokoro pipeline...")
        
        # Optimize the text for faster TTS processing
        text = text.strip()
        
        # Performance optimization: break text into shorter segments
        # This allows for parallel processing and faster generation
        segments = []
        # Split on sentence boundaries for more natural breaks
        for sentence in re.split(r'(?<=[.!?])\s+', text):
            if sentence:
                segments.append(sentence)
        
        # For short text, don't bother with segmentation
        if len(segments) <= 1 or len(text) < 100:
            segments = [text]
        
        # Generate audio chunks with optimized settings
        generator = KOKORO_PIPELINE(
            text, voice=voice,
            speed=speed
            # Removed unsupported parameters that were causing errors
        )
        
        # For streaming mode, we'll process and play each chunk as it comes
        if streaming and chunk_callback:
            try:
                for gs, ps, audio in generator:
                    # Call the callback with both the text and audio
                    chunk_callback(gs, audio)
            except Exception as e:
                print(f"Error in streaming TTS: {e}")
                # Continue with non-streaming as fallback
                return text_to_speech(text, output_filename, voice, speed, False, None)
                
            # No need to save the complete audio in streaming mode
            # as each chunk is handled by the callback
            return True
        
        # For non-streaming mode, collect all audio chunks
        all_audio = []
        for gs, ps, audio in generator:
            if len(gs) > 50:
                print(f"Processing chunk: {gs[:50]}...")
            else:
                print(f"Processing chunk: {gs}")
            all_audio.append(audio)
        
        # Concatenate all audio chunks
        if all_audio:
            # Concatenate all audio chunks into one
            final_audio = torch.cat(all_audio, dim=0)
            
            # Convert to numpy array if needed
            if isinstance(final_audio, torch.Tensor):
                final_audio = final_audio.numpy()
            
            # Save the complete audio
            current_dir = os.path.dirname(os.path.abspath(__file__))
            output_path = os.path.join(current_dir, output_filename)
            sf.write(output_path, final_audio, 24000)
            
            end_time = time.time()
            print(f"Audio generated in {end_time - start_time:.2f} seconds. Saved to {output_path}")
            
            # Clean up temporary resources but keep the pipeline
            del generator, all_audio, final_audio
            gc.collect()
            
            # We'll use play_audio_file function to play the audio directly
            return output_path
        else:
            print("No audio was generated. Please check the input text.")
            
            # Clean up resources even if no audio was generated
            del generator
            gc.collect()
                
            return False
    except ImportError as e:
        print(f"Error importing required modules: {e}")
        print(f"Python path: {sys.path}")
        print("Please make sure all dependencies are installed in the kokoro-env environment.")
        return False
    except Exception as e:
        print(f"Error in text-to-speech conversion: {e}")
        return False

def play_audio_chunk(text_chunk, audio_data, sample_rate=24000):
    """Play a single audio chunk during streaming TTS"""
    try:
        # Import here to avoid global dependencies
        import sounddevice as sd
        import numpy as np
        import time
        
        print(f"\n[Streaming TTS: '{text_chunk}']")
        
        # Convert to numpy array if it's a torch tensor
        if hasattr(audio_data, 'numpy'):
            audio_data = audio_data.numpy()
        
        # Make sure it's the right shape
        if len(audio_data.shape) == 1:
            # Mono audio
            # Start the playback
            sd.play(audio_data, sample_rate)
            
            # Wait for playback to finish - this is crucial for proper playback
            duration = len(audio_data) / sample_rate
            # Wait a bit longer than the actual duration to ensure complete playback
            time.sleep(duration + 0.1)
            return True
        else:
            print("Unexpected audio format for streaming")
            return False
    except Exception as e:
        print(f"Error playing audio chunk: {e}")
        return False

def play_audio_file(file_path):
    """Play an audio file using system capabilities"""
    try:
        print(f"Playing audio file: {file_path}")
        if sys.platform == "win32":
            # On Windows, use winsound (built-in) for more reliable playback
            import winsound
            winsound.PlaySound(file_path, winsound.SND_FILENAME)
            return True
        elif sys.platform == "darwin":
            # On macOS
            subprocess.call(["afplay", file_path])
            return True
        else:
            # On Linux
            subprocess.call(["aplay", file_path])
            return True
    except Exception as e:
        print(f"Error playing audio file: {e}")
        print("Trying alternative playback method...")
        
        try:
            # Alternative playback using subprocess
            if sys.platform == "win32":
                subprocess.call(["powershell", "-c", f"(New-Object Media.SoundPlayer '{file_path}').PlaySync()"])
            else:
                # Try with mpg123 or similar if available
                subprocess.call(["mpg123", file_path])
            return True
        except Exception as e2:
            print(f"Alternative playback also failed: {e2}")
            return False

def cleanup_resources():
    """Clean up resources to prevent memory leaks and GPU usage after exit"""
    print("Cleaning up resources...")
    
    # Stop TTS prewarmer if active
    try:
        import tts_prewarmer
        tts_prewarmer.stop_tts_prewarmer()
        print("Stopped TTS prewarmer")
    except (ImportError, AttributeError):
        pass
    
    # Stop model warmer if active
    try:
        import model_warmer
        model_warmer.stop_model_warmer()
        print("Stopped model warmer")
    except (ImportError, AttributeError):
        pass
    
    # Stop streaming STT-LLM pipeline if active
    try:
        import streaming_stt_llm
        streaming_stt_llm.stop_streaming_stt_llm()
        print("Stopped streaming STT-LLM pipeline")
    except (ImportError, AttributeError):
        pass
    
    # Stop any active model warming
    try:
        import model_cache_warmer
        model_cache_warmer.stop_warming()
        print("Stopped model cache warmer")
    except (ImportError, AttributeError):
        pass
    
    # Close any open audio streams if recorder exists
    if 'recorder' in globals() and hasattr(recorder, 'close'):
        try:
            recorder.close()
            print("Audio recorder closed")
        except:
            pass
    
    # Clean up Python's garbage collector
    import gc
    gc.collect()
    
    # Clean up CUDA memory if available
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("CUDA memory cache cleared")
    except (ImportError, AttributeError):
        pass
    
    # Try to terminate Ollama process (Windows-specific)
    if sys.platform == "win32":
        try:
            subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"], shell=True, 
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("Ollama process terminated")
        except:
            pass
            
    # Free global model references
    global WHISPER_MODEL, KOKORO_PIPELINE, MODELS_LOADED, TTS_PREWARMED, MODEL_PREWARMED, STREAMING_STT_LLM_ACTIVE
    WHISPER_MODEL = None
    KOKORO_PIPELINE = None
    MODELS_LOADED = False
    TTS_PREWARMED = False
    MODEL_PREWARMED = False
    STREAMING_STT_LLM_ACTIVE = False
    
    # Force Python's garbage collector to run again
    gc.collect()
    
    print("Resource cleanup complete")

def preload_models(whisper_model_size="base", model_name="mistral:latest"):
    """Preload all models to make subsequent operations faster"""
    global WHISPER_MODEL, KOKORO_PIPELINE, MODELS_LOADED, TTS_PREWARMED, MODEL_PREWARMED
    
    if MODELS_LOADED:
        return True
        
    print("Preloading AI models for faster responses...")
    
    try:
        # Preload Whisper
        import whisper
        import torch
        
        print(f"Loading Whisper model ({whisper_model_size})...")
        WHISPER_MODEL = whisper.load_model(whisper_model_size)
        print("✓ Whisper model loaded")
        
        # Preload Kokoro TTS pipeline
        try:
            from kokoro import KPipeline
            print("Loading Kokoro TTS pipeline...")
            KOKORO_PIPELINE = KPipeline(lang_code='a')
            # Warmup the TTS with a short sentence to initialize all components
            _ = list(KOKORO_PIPELINE("Hello there", voice="af_heart"))
            print("✓ Kokoro TTS pipeline loaded and warmed up")
            
            # Initialize TTS prewarmer if available
            try:
                from tts_prewarmer import initialize_tts_prewarmer
                print("Starting TTS prewarmer for instant speech response...")
                if initialize_tts_prewarmer(KOKORO_PIPELINE):
                    TTS_PREWARMED = True
                    print("✓ TTS prewarmer active")
                else:
                    print("! TTS prewarmer initialization failed, continuing without it")
            except ImportError as e:
                print(f"Note: TTS prewarmer not available: {e}")
        except ImportError as e:
            print(f"Warning: Could not preload Kokoro: {e}")
            
        # Warm up Ollama connection and preload the model
        try:
            import ollama
            print("Warming up Ollama connection and preloading model...")
            
            # List available models to establish connection
            models = ollama.list()
            print("Available Ollama models:")
            for model in models.get('models', []):
                print(f"  - {model.get('name', 'unknown')} ({model.get('size', 'unknown')} bytes)")
                
            # Preload the default model with a simple query to warm up the weights
            print(f"Preloading model ({model_name})...")
            _ = ollama.generate(
                model=model_name,
                prompt="Hello",
                options={"num_predict": 1}  # Just enough to load the model
            )
            print("✓ Ollama model preloaded")
            
            # Start the model warmer to keep Ollama models hot
            try:
                from model_warmer import initialize_model_warmer
                print(f"Starting model warmer to keep {model_name} hot...")
                if initialize_model_warmer(model_name):
                    MODEL_PREWARMED = True
                    print(f"✓ Model warmer active for {model_name}")
                else:
                    print("! Model warmer initialization failed, continuing without it")
            except ImportError as e:
                print(f"Note: Model warmer not available: {e}")
                
        except (ImportError, Exception) as e:
            print(f"Warning: Could not warm up Ollama: {e}")
        
        MODELS_LOADED = True
        print("All models preloaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error preloading models: {e}")
        return False

def signal_handler(sig, frame):
    """Handle Ctrl+C to stop recording gracefully"""
    print("\nStopping recording and cleaning up...")
    
    # Stop recording if active
    if 'recorder' in globals() and hasattr(recorder, 'is_recording') and recorder.is_recording:
        recorder.stop_recording()
    
    # Clean up resources before exiting
    cleanup_resources()
    
    print("Clean exit complete.")
    sys.exit(0)

def main():
    """Main function for the complete voice conversation flow"""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Voice conversation bot - Speak, get GPT response, hear it spoken")
    parser.add_argument("--duration", "-d", type=int, default=0, 
                      help="Recording duration in seconds (default: 0 for auto-stop on silence)")
    parser.add_argument("--whisper-model", "-wm", help="Whisper model size for transcription (default: base)",
                      choices=["tiny", "base", "small", "medium", "large"], default="base")
    parser.add_argument("--voice", "-v", help="Kokoro voice to use (default: af_heart)",
                      default="af_heart")
    parser.add_argument("--save-audio", "-s", action="store_true", 
                      help="Save the recorded audio to a file (default: use temp file)")
    parser.add_argument("--language", "-l", help="Language code for transcription (e.g., 'en', default: auto-detect)",
                      default=None)
    parser.add_argument("--silence-threshold", "-st", type=int, default=150,  # Significantly lowered from 300 to 150 for soft speech
                      help="RMS threshold for silence detection (default: 150)")
    parser.add_argument("--silence-duration", "-sd", type=float, default=0.5,
                      help="Seconds of silence to trigger recording stop (default: 0.5)")
    parser.add_argument("--initial-timeout", "-it", type=float, default=3.0,
                      help="Initial seconds of silence to wait after welcome message before stopping (default: 3.0)")
    parser.add_argument("--debug", action="store_true",
                      help="Enable debug mode with more verbose output")
    parser.add_argument("--auto-threshold", "-at", action="store_true",
                      help="Automatically calibrate the silence threshold based on ambient noise")
    parser.add_argument("--high-sensitivity", "-hs", action="store_true",
                      help="Use high sensitivity mode for better speech detection")
    parser.add_argument("--continuous", "-c", action="store_true",
                      help="Enable continuous conversation mode (keep conversation context)")
    parser.add_argument("--preload", "-p", action="store_true",
                      help="Preload models at startup for faster first response")
    parser.add_argument("--stream", action="store_true", default=True,
                      help="Use streaming mode for GPT responses (default: True)")
    parser.add_argument("--model", "-m", default="mistral:latest",
                      help="Model to use for GPT responses (default: mistral:latest)")
    parser.add_argument("--smart-silence", "-ss", action="store_true",
                      help="Use smart silence detection based on speech recognition")
    parser.add_argument("--no-timeout", "-nt", action="store_true",
                      help="Disable automatic stopping on silence (record until Ctrl+C is pressed)")
    parser.add_argument("--filler-words-mode", "-fwm", action="store_true",
                      help="Enable filler words mode - more tolerant of pauses and filler words during speech")
    parser.add_argument("--stream-tts", "-stts", action="store_true",
                      help="Stream text-to-speech as GPT response is generated for more natural conversation flow")
    parser.add_argument("--realtime-tts", "-rtts", action="store_true",
                      help="Enable real-time token-level TTS chaining for immediate speech response as tokens arrive")
    parser.add_argument("--incremental", "-inc", action="store_true",
                      help="Enable incremental processing - start processing speech before user finishes speaking")
    parser.add_argument("--streaming-stt-llm", "-ssl", action="store_true",
                      help="Enable streaming STT-LLM pipeline - start LLM processing with partial transcriptions")
    parser.add_argument("--welcome-message", "-wmsg", action="store_true", default=True,
                      help="Play welcome message before starting speech recognition (default: True)")
    parser.add_argument("--no-welcome-message", action="store_false", dest="welcome_message",
                      help="Disable welcome message")
    parser.add_argument("--transition-sound", "-ts", action="store_true", default=True,
                      help="Play transition sound (second.wav) after user input and before AI response (default: True)")
    parser.add_argument("--no-transition-sound", action="store_false", dest="transition_sound",
                      help="Disable transition sound")
    parser.add_argument("--semantic-cache", "-sc", action="store_true",
                      help="Enable semantic caching to reuse responses for similar prompts")
    parser.add_argument("--cache-threshold", "-ct", type=float, default=0.85,
                      help="Similarity threshold for semantic cache (0.0-1.0, default: 0.85)")
    parser.add_argument("--no-cache", action="store_true",
                      help="Disable semantic caching and clear existing cache")
    parser.add_argument("--profile", "-pr", 
                      help="Use a predefined settings profile (default, basic, fast, ultra, filler_words, phi)")
    parser.add_argument("--list-profiles", action="store_true",
                      help="List available settings profiles and exit")
    
    # First parse just the profile argument to check if we need to load settings
    initial_args, _ = parser.parse_known_args()
    
    # Handle listing profiles
    if initial_args.list_profiles:
        try:
            import json
            settings_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
            if os.path.exists(settings_path):
                with open(settings_path, 'r') as f:
                    settings = json.load(f)
                print("Available settings profiles:")
                for profile in settings:
                    print(f"  - {profile}")
                print("\nUse with: python Voice_Conversation_Bot.py --profile <profile_name>")
            else:
                print("No settings profiles found. Create a settings.json file.")
            sys.exit(0)
        except Exception as e:
            print(f"Error listing profiles: {e}")
            sys.exit(1)
    
    # If a profile is specified, load settings from file
    if initial_args.profile:
        try:
            import json
            settings_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")
            if os.path.exists(settings_path):
                with open(settings_path, 'r') as f:
                    settings = json.load(f)
                
                if initial_args.profile in settings:
                    profile_settings = settings[initial_args.profile]
                    print(f"Using settings profile: {initial_args.profile}")
                    
                    # Create a list of arguments from the profile settings
                    profile_args = []
                    for key, value in profile_settings.items():
                        if isinstance(value, bool):
                            if value:
                                profile_args.append(f"--{key}")
                        else:
                            profile_args.append(f"--{key}")
                            profile_args.append(str(value))
                    
                    # Parse again with the profile settings as defaults
                    args = parser.parse_args(profile_args)
                else:
                    print(f"Profile '{initial_args.profile}' not found. Using command line arguments.")
                    args = parser.parse_args()
            else:
                print("Settings file not found. Using command line arguments.")
                args = parser.parse_args()
        except Exception as e:
            print(f"Error loading settings profile: {e}")
            args = parser.parse_args()
    else:
        # Normal parsing if no profile specified
        args = parser.parse_args()
    
    # Make sure we're running in the correct environment for Kokoro
    ensure_kokoro_environment()
    
    print("=" * 50)
    print("Voice Conversation Bot")
    print("=" * 50)
    
    # Preload models if requested
    if args.preload:
        preload_models(args.whisper_model, args.model)
        
        # If incremental mode is enabled, also initialize the incremental models
        if args.incremental:
            from incremental_streaming_module import initialize_incremental_models
            initialize_incremental_models(args.whisper_model)
        
        # If streaming STT-LLM is enabled, initialize that
        if args.streaming_stt_llm:
            print("Initializing streaming STT-LLM pipeline...")
            try:
                global STREAMING_STT_LLM_ACTIVE
                from streaming_stt_llm import initialize_streaming_stt_llm
                partial_queue, response_queue, stop_event = initialize_streaming_stt_llm(args.model)
                STREAMING_STT_LLM_ACTIVE = True
                print("✓ Streaming STT-LLM pipeline initialized")
            except ImportError as e:
                print(f"! Streaming STT-LLM module not available: {e}")
                args.streaming_stt_llm = False
        
        # Initialize TTS prewarmer directly if not already done
        if not TTS_PREWARMED:
            try:
                from tts_prewarmer import initialize_tts_prewarmer
                print("Starting TTS prewarmer for instant speech response...")
                if initialize_tts_prewarmer(KOKORO_PIPELINE):
                    TTS_PREWARMED = True
                    print("✓ TTS prewarmer active")
                else:
                    print("! TTS prewarmer initialization failed, continuing without it")
            except ImportError:
                print("TTS prewarmer not available. Continuing without it.")
        
        # Start model cache warmer in background thread if available
        try:
            import model_cache_warmer
            print("Starting model cache warmer to maintain model readiness...")
            warming_threads = model_cache_warmer.start_warming(
                ollama_model=args.model,
                ollama_interval=90,  # 90 seconds between warmups
                tts_interval=180     # 3 minutes between TTS warmups
            )
            print("Model warming active in background")
        except ImportError:
            print("Model cache warmer not available, skipping")
    
    # Handle semantic cache options
    if args.no_cache:
        try:
            import semantic_cache
            semantic_cache.clear_cache()
            print("Semantic cache cleared")
        except ImportError:
            print("Semantic cache module not available")
    elif args.semantic_cache:
        try:
            import semantic_cache
            cache = semantic_cache.get_cache(model_name=args.model, similarity_threshold=args.cache_threshold)
            print(f"Semantic caching enabled (similarity threshold: {args.cache_threshold})")
            print("Similar prompts will use cached responses to reduce latency")
        except ImportError:
            print("Failed to initialize semantic cache. Proceeding without caching.")
            args.semantic_cache = False
    
    print("Speak into your microphone, and I'll respond!")
    print(f"Recording will automatically stop after {args.silence_duration} seconds of silence.")
    print("You can also press Ctrl+C to stop recording manually.")
    
    # Show information about the selected LLM model
    print(f"Using LLM model: {args.model}" + 
          (" with streaming enabled" if args.stream else " with streaming disabled"))
    
    # Register signal handler for Ctrl+C
    signal.signal(signal.SIGINT, signal_handler)
    
    # Ensure required packages are installed
    if not install_requirements():
        print("Please install the required packages and try again.")
        return
    
    # Set up file paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    user_input_path = os.path.join(current_dir, "User_input.txt")
    
    # Initialize variables for continuous conversation
    conversation_history = ""
    conversation_turns = 0
    
    # Start conversation loop
    try:
        while True:
            # Set up audio file path
            if args.save_audio:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                audio_file_path = os.path.join(current_dir, f"recorded_audio_{timestamp}.wav")
            else:
                # Use a temporary file
                temp_file = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
                audio_file_path = temp_file.name
                temp_file.close()
            
            # 1. Record audio from microphone
            try:
                # Import pyaudio here after installation
                import pyaudio
                
                # Initialize the recorder with silence detection parameters
                global recorder
                
                # If high sensitivity mode is enabled, adjust the threshold
                silence_threshold = args.silence_threshold
                if args.high_sensitivity:
                    silence_threshold = int(silence_threshold * 0.5)  # 50% of normal threshold for high sensitivity
                    print(f"High sensitivity mode enabled. Using much lower silence threshold: {silence_threshold}")
                    # Also reduce min_speaking_frames in the MicrophoneRecorder
                
                recorder = MicrophoneRecorder(
                    silence_threshold=silence_threshold,
                    silence_duration=args.silence_duration,
                    debug=args.debug,
                    auto_threshold=args.auto_threshold,
                    smart_silence=args.smart_silence,
                    no_timeout=args.no_timeout,
                    filler_words_mode=args.filler_words_mode,
                    incremental_mode=args.incremental,
                    initial_timeout=args.initial_timeout
                )
                
                # If incremental mode is enabled, set up queues and start processing
                incremental_response = None
                if args.incremental:
                    from incremental_streaming_module import start_incremental_processing, stop_incremental_processing
                    
                    # Start incremental processing with the selected model
                    transcription_queue, response_queue = start_incremental_processing(model=args.model)
                    
                    # Set up the recorder for incremental processing
                    recorder.set_incremental_processing(transcription_queue, response_queue)
                    
                    print("\nIncremental processing enabled!")
                    print("LLM will begin processing your speech before you finish speaking.")
                    print("This allows for faster responses and early intent detection.")
                
                # Show different prompt based on mode
                if args.smart_silence:
                    print("\nUsing smart silence detection (speech recognition based)")
                    print("Recording will stop when you stop speaking or after an extended silence")
                
                if args.no_timeout:
                    print("\nNo timeout mode enabled. Recording will continue until you press Ctrl+C")
                
                if args.filler_words_mode:
                    print("\nFiller words mode enabled. More tolerant of pauses and filler words like 'um', 'uh', etc.")
                
                # Show different prompt for continuous mode
                if args.continuous and conversation_turns > 0:
                    print("\nListening for your response... (Conversation turn #{})"
                          .format(conversation_turns + 1))
                else:
                    print("\nListening for your question...")
                    
                # Play welcome message before recording starts (only on the first turn or in non-continuous mode)
                welcome_message_path = os.path.join(current_dir, "welcome_message.wav")
                if args.welcome_message and os.path.exists(welcome_message_path) and (not args.continuous or conversation_turns == 0):
                    print("Playing welcome message...")
                    play_audio_file(welcome_message_path)
                    # Ensure we're using initial_timeout after welcome message for the first 3 seconds
                    print(f"Waiting for you to speak (initial timeout: {args.initial_timeout}s)...")
                
                # If incremental mode is enabled, start a background thread to monitor responses
                response_monitor_thread = None
                if args.incremental:
                    def monitor_responses():
                        """Monitor the response queue for incremental responses"""
                        nonlocal incremental_response
                        
                        print("\nMonitoring for incremental responses...")
                        while recorder.is_recording:
                            # Check for responses
                            if not response_queue.empty():
                                response_data = response_queue.get()
                                
                                # Print the incremental response
                                print(f"\n[Incremental response to: '{response_data['partial_prompt']}']: ")
                                print(f"{response_data['response']}")
                                
                                # Store the response data if it's the final one
                                if response_data['is_final']:
                                    incremental_response = response_data['response']
                                
                            time.sleep(0.2)  # Short sleep to avoid CPU spinning
                    
                    # Start the monitor thread
                    response_monitor_thread = threading.Thread(target=monitor_responses)
                    response_monitor_thread.daemon = True
                    response_monitor_thread.start()
                
                # Start recording
                recorder.start_recording()
                
                # Record for specified duration or until silence detected or Ctrl+C
                if args.duration > 0:
                    print(f"Recording for {args.duration} seconds...")
                    time.sleep(args.duration)
                    recorder.stop_recording()
                elif args.no_timeout:
                    # When no timeout is specified, we'll record until Ctrl+C is pressed
                    # Set up a visual indicator that recording is ongoing
                    print("Recording in progress (press Ctrl+C to stop)...")
                    try:
                        # Keep the main thread alive
                        while recorder.is_recording:
                            time.sleep(0.1)
                            # Print a dot every second to show recording is still active
                            if int(time.time()) % 5 == 0:
                                print(".", end="", flush=True)
                    except KeyboardInterrupt:
                        print("\nRecording stopped by user.")
                        recorder.stop_recording()
                else:
                    # Keep the main thread alive until recording stops or Ctrl+C
                    while recorder.is_recording:
                        time.sleep(0.1)
            
            except KeyboardInterrupt:
                print("\nRecording interrupted.")
                break
            except Exception as e:
                print(f"Error recording audio: {e}")
                break
            finally:
                # Make sure recording is stopped
                if 'recorder' in globals() and recorder.is_recording:
                    recorder.stop_recording()
            
            # For incremental mode, stop the processing and use the final response if available
            if args.incremental:
                # Process any remaining audio buffer
                if hasattr(recorder, '_process_incremental_buffer'):
                    recorder._process_incremental_buffer()
                
                # Stop the incremental processing
                from incremental_streaming_module import stop_incremental_processing
                stop_incremental_processing()
                
                # Wait a moment for final processing to complete
                time.sleep(1.0)
                
                # If we got a final response from incremental processing, use it
                if incremental_response:
                    print("\nUsing final response from incremental processing")
                    gpt_response = incremental_response
                    
                    # Convert directly to speech
                    print("\nConverting response to speech...")
                    output_path = text_to_speech(gpt_response, voice=args.voice)
                    
                    # Play the audio response
                    if output_path and os.path.exists(output_path):
                        print("Playing audio response...")
                        play_audio_file(output_path)
                    
                    # Update conversation history if in continuous mode
                    if args.continuous:
                        # We need to get the transcribed text from the recorder's incremental processing
                        if hasattr(recorder, 'transcription_queue') and not recorder.transcription_queue.empty():
                            transcribed_text = recorder.transcription_queue.get()
                            conversation_history += f"\nUser: {transcribed_text}\nAssistant: {gpt_response}"
                    
                    # Increment conversation turn counter
                    conversation_turns += 1
                    
                    # Continue to next turn
                    continue
            
            # 2. Save and transcribe the recorded audio (regular flow for non-incremental mode)
            transcribed_text = None
            if 'recorder' in globals() and recorder.save_to_wav(audio_file_path):
                # Transcribe the audio
                transcribed_text = transcribe_audio_to_text(
                    audio_file_path, 
                    user_input_path,
                    model_size=args.whisper_model,
                    language=args.language
                )
            
            # Skip to next iteration if no transcription or "quit"/"exit" commands
            if not transcribed_text:
                print("No speech detected or transcription failed. Please try again.")
                if not args.continuous:
                    break
                continue
                
            if transcribed_text.lower().strip() in ["quit", "exit", "stop", "goodbye", "bye"]:
                print("Exiting conversation as requested.")
                break
            
            # Play second.wav after receiving user input but before generating response
            if args.transition_sound:
                print("Playing transition sound before AI response...")
                # Look in multiple locations for the sound file
                possible_paths = [
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "second.wav"),  # Same dir as script
                    os.path.join(os.getcwd(), "second.wav"),  # Current working directory
                    os.path.join(os.path.dirname(os.path.abspath(__file__)), "warmup_cache", "second.wav"),  # warmup_cache dir
                ]
                
                # Check if any of these paths exist and play the first one found
                sound_file_found = False
                for path in possible_paths:
                    if os.path.exists(path):
                        print(f"Found transition sound file at: {path}")
                        try:
                            # Try to create a simple transition sound if none exists
                            if not os.path.getsize(path) > 0:
                                print("Sound file exists but is empty, trying to create a transition sound...")
                                with open("temp_transition_prompt.txt", "w") as f:
                                    f.write("I'm thinking...")
                                subprocess.run(["kokoro", "-i", "temp_transition_prompt.txt", "-o", path], 
                                             capture_output=True, check=False)
                            
                            # Use direct OS command to play sound as a fallback if play_audio_file fails
                            try:
                                play_audio_file(path)
                            except Exception as audio_err:
                                print(f"Error with play_audio_file: {audio_err}, trying OS command...")
                                if os.name == 'nt':  # Windows
                                    os.system(f'start /min "" "{path}"')
                                else:  # Unix/Linux
                                    os.system(f'aplay "{path}" 2>/dev/null || afplay "{path}" 2>/dev/null')
                            
                            sound_file_found = True
                            print("Transition sound played successfully")
                            break
                        except Exception as e:
                            print(f"Error playing transition sound: {e}")
                
                if not sound_file_found:
                    print("WARNING: Could not find or play 'second.wav' in any of these locations:")
                    for path in possible_paths:
                        print(f"  - {path}")
                    
                    # Create a new second.wav file in the script directory
                    try:
                        print("Creating a new transition sound file...")
                        transition_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "second.wav")
                        with open("temp_transition_prompt.txt", "w") as f:
                            f.write("I'm thinking...")
                        subprocess.run(["kokoro", "-i", "temp_transition_prompt.txt", "-o", transition_path], 
                                      capture_output=True, check=False)
                        print(f"Created new transition sound file at: {transition_path}")
                    except Exception as create_err:
                        print(f"Error creating transition sound: {create_err}")
            else:
                print("Transition sound flag is disabled, skipping second.wav playback")
            
            # 3. Generate GPT response to the transcription
            if args.continuous and conversation_turns > 0:
                # Add the transcribed text to conversation history
                conversation_history += f"\nUser: {transcribed_text}"
                gpt_response = generate_gpt_text(
                    conversation_history, 
                    use_streaming=args.stream,
                    model=args.model,
                    stream_tts=args.stream_tts,
                    realtime_tts=args.realtime_tts,
                    use_semantic_cache=args.semantic_cache,
                    cache_threshold=args.cache_threshold
                )
                # Update conversation history with the response
                conversation_history += f"\nAssistant: {gpt_response}"
            else:
                # First turn or non-continuous mode
                gpt_response = generate_gpt_text(
                    transcribed_text,
                    use_streaming=args.stream,
                    model=args.model,
                    stream_tts=args.stream_tts,
                    realtime_tts=args.realtime_tts,
                    use_semantic_cache=args.semantic_cache,
                    cache_threshold=args.cache_threshold
                )
                # Initialize conversation history if in continuous mode
                if args.continuous:
                    conversation_history = f"User: {transcribed_text}\nAssistant: {gpt_response}"
            
            # Increment conversation turn counter
            conversation_turns += 1
            
            # 4. Convert GPT response to speech (if not already done with streaming TTS)
            if gpt_response and not args.stream_tts:
                # Start text-to-speech as soon as we have a response
                print("\nConverting response to speech...")
                output_path = text_to_speech(gpt_response, voice=args.voice)
                
                # 5. Play the audio response
                if output_path and os.path.exists(output_path):
                    print("Playing audio response...")
                    play_audio_file(output_path)
            
            # Remove temporary file if we used one
            if not args.save_audio and os.path.exists(audio_file_path):
                try:
                    os.unlink(audio_file_path)
                except:
                    pass
            
            # Exit if not in continuous mode
            if not args.continuous:
                break
            
            # Short pause between conversation turns
            time.sleep(0.5)
    
    except Exception as e:
        print(f"Error in conversation loop: {e}")
    finally:
        # Clean up
        if 'recorder' in globals():
            recorder.close()
    
    print("\n" + "=" * 50)
    print("Conversation complete!")
    print("=" * 50)
    
    # Final cleanup to ensure all resources are released
    cleanup_resources()
    
    print("All resources released. Exiting...")
    # Don't wait for input, just exit cleanly
    sys.exit(0)

if __name__ == "__main__":
    main()
