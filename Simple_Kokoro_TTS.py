"""
Simple Kokoro TTS Interface

This script provides a simple interface to enter text and convert it to speech using Kokoro TTS.
The output is saved to output.wav in the current directory.
"""

import os
import tkinter as tk
from tkinter import scrolledtext
import subprocess
import threading
import sys
import shutil

def find_kokoro_executable():
    """Find the Kokoro executable in various possible locations."""
    # Try to find the kokoro executable
    kokoro_paths = [
        "kokoro",  # If it's in PATH
        os.path.join(os.environ.get("VIRTUAL_ENV", ""), "Scripts", "kokoro.exe"),  # Virtual env Scripts folder
        os.path.join(os.environ.get("VIRTUAL_ENV", ""), "Scripts", "kokoro"),  # Unix virtual env
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kokoro-env", "Scripts", "kokoro.exe"),  # Relative to script
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kokoro-env", "Scripts", "kokoro")  # Unix relative
    ]
    
    # Check if the command exists in PATH
    if shutil.which("kokoro") is not None:
        return "kokoro"
    
    # Check all the specified paths
    for path in kokoro_paths:
        if os.path.exists(path):
            return path
    
    # Check using where command on Windows
    if os.name == 'nt':
        try:
            result = subprocess.run(["where", "kokoro"], capture_output=True, text=True)
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip().split('\n')[0]
        except:
            pass
    
    # Not found
    return None

def convert_to_speech():
    """Convert the entered text to speech using Kokoro TTS."""
    global kokoro_path
    
    text = text_area.get("1.0", tk.END).strip()
    
    if not text:
        status_label.config(text="Status: Please enter some text first")
        return
    
    status_label.config(text="Status: Converting to speech...")
    root.update()
    
    # Save the text to a temporary file
    with open("temp_prompt.txt", "w", encoding="utf-8") as f:
        f.write(text)
    
    # Function to run Kokoro in a separate thread
    def run_kokoro():
        try:
            # Run Kokoro TTS command
            result = subprocess.run(
                [kokoro_path, "-i", "temp_prompt.txt", "-o", "output.wav"], 
                capture_output=True, 
                text=True
            )
            
            # Check if the command was successful
            if result.returncode == 0:
                # Update status and enable play button
                root.after(0, lambda: status_label.config(text="Status: Conversion complete"))
                root.after(0, lambda: play_button.config(state=tk.NORMAL))
            else:
                # Display error message
                error_msg = result.stderr
                root.after(0, lambda msg=error_msg: status_label.config(text=f"Error: {msg}"))
        except Exception as e:
            # Handle any exceptions
            error_msg = str(e)
            root.after(0, lambda msg=error_msg: status_label.config(text=f"Error: {msg}"))
    
    # Start the conversion in a separate thread
    threading.Thread(target=run_kokoro, daemon=True).start()

def play_audio():
    """Play the generated audio file using the system's default player."""
    try:
        status_label.config(text="Status: Playing audio...")
        
        # Use the system's default audio player
        if os.name == "nt":  # Windows
            os.system("start output.wav")
        elif os.name == "posix":  # macOS or Linux
            if os.system("which afplay > /dev/null 2>&1") == 0:  # macOS
                os.system("afplay output.wav")
            elif os.system("which aplay > /dev/null 2>&1") == 0:  # Linux
                os.system("aplay output.wav")
            else:
                status_label.config(text="Status: Could not find audio player")
                return
        
        status_label.config(text="Status: Audio playback started")
    except Exception as e:
        status_label.config(text=f"Error playing audio: {str(e)}")

def clear_text():
    """Clear the text area."""
    text_area.delete("1.0", tk.END)
    status_label.config(text="Status: Ready")
    play_button.config(state=tk.DISABLED)

# Create the main window
root = tk.Tk()
root.title("Simple Kokoro TTS Interface")
root.geometry("600x400")

# Create a frame for the text area
frame = tk.Frame(root, padx=10, pady=10)
frame.pack(fill=tk.BOTH, expand=True)

# Add a label
tk.Label(frame, text="Enter text to convert to speech:").pack(anchor=tk.W)

# Add a scrolled text area
text_area = scrolledtext.ScrolledText(frame, wrap=tk.WORD, height=10)
text_area.pack(fill=tk.BOTH, expand=True, pady=5)

# Add buttons frame
button_frame = tk.Frame(frame)
button_frame.pack(fill=tk.X, pady=5)

# Add Convert button
convert_button = tk.Button(button_frame, text="Convert to Speech", command=convert_to_speech)
convert_button.pack(side=tk.LEFT, padx=5)

# Add Play button (initially disabled)
play_button = tk.Button(button_frame, text="Play Audio", command=play_audio, state=tk.DISABLED)
play_button.pack(side=tk.LEFT, padx=5)

# Add Clear button
clear_button = tk.Button(button_frame, text="Clear", command=clear_text)
clear_button.pack(side=tk.LEFT, padx=5)

# Add status label
status_label = tk.Label(frame, text="Status: Ready", anchor=tk.W)
status_label.pack(fill=tk.X, pady=5)

# Add information text
info_text = """
Instructions:
1. Enter the text you want to convert to speech in the text area above
2. Click 'Convert to Speech' to generate audio using Kokoro TTS
3. Once conversion is complete, click 'Play Audio' to hear the result
4. The output is saved as 'output.wav' in the current directory
"""
info_label = tk.Label(frame, text=info_text, justify=tk.LEFT, anchor=tk.W)
info_label.pack(fill=tk.X)

# Find Kokoro executable
kokoro_path = find_kokoro_executable()
if kokoro_path:
    status_text = f"Status: Ready (Kokoro found at {kokoro_path})"
else:
    status_text = "Status: ERROR - Kokoro executable not found!"
    convert_button.config(state=tk.DISABLED)
    
status_label.config(text=status_text)

# Start the main loop
if __name__ == "__main__":
    root.mainloop()
