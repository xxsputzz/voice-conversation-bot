# Voice Conversation Bot

A sophisticated real-time voice assistant that provides seamless voice-to-voice conversation using cutting-edge AI models. The bot listens to your speech, transcribes it using Whisper, processes it with large language models, and responds with natural-sounding speech using Kokoro TTS.

## 🚀 Features

- **Real-time Speech Recognition**: Uses OpenAI Whisper for accurate speech-to-text conversion
- **Advanced Language Processing**: Supports multiple LLM models (Mistral, Phi, etc.) via Ollama
- **Natural Text-to-Speech**: High-quality voice synthesis using Kokoro TTS
- **Streaming Responses**: Real-time streaming for faster response times
- **Smart Silence Detection**: Automatic pause detection with customizable sensitivity
- **Semantic Caching**: Reduces response time for similar queries
- **Incremental Processing**: Starts processing speech before you finish speaking
- **Multiple Voice Profiles**: Various preset configurations for different use cases
- **Continuous Conversations**: Maintains context across multiple turns

## 📋 Prerequisites

### System Requirements
- **Windows 10/11** (Primary support)
- **Python 3.8+** (Tested with Python 3.11)
- **Microphone** and **Speakers/Headphones**
- **4GB+ RAM** (8GB+ recommended for optimal performance)
- **GPU** (Optional, but recommended for faster processing)

### Required Software

1. **FFmpeg** (Required for audio processing)
   - Download from: https://ffmpeg.org/download.html
   - Add to your system PATH
   - Or install via package manager: `winget install ffmpeg`

2. **Ollama** (Required for LLM inference)
   - Download from: https://ollama.com/download
   - Install and run: `ollama serve`
   - Download models (see LLM Models section below)

## 🛠️ Installation

### 1. Clone or Download
```bash
git clone <your-repo-url>
cd ai-voice-bot/Python_Scripts
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv kokoro-env
kokoro-env\Scripts\activate  # Windows
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```

If `requirements.txt` doesn't exist, install manually:
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118  # For GPU support
pip install openai-whisper
pip install ollama
pip install pyaudio
pip install sounddevice
pip install soundfile
pip install numpy
pip install scikit-learn
pip install faiss-cpu  # or faiss-gpu for GPU support
pip install redis
pip install celery
pip install langchain
pip install transformers
pip install peft
pip install mlflow
pip install deepeval
pip install helicone
```

### 4. Install Kokoro TTS
Kokoro TTS requires special installation. Follow the setup guide from the Kokoro repository:
```bash
# Install Kokoro TTS dependencies
pip install kokoro-onnx  # or follow Kokoro-specific installation
```

## 🤖 LLM Models Setup

### Download Required Models via Ollama

1. **Start Ollama service**:
   ```bash
   ollama serve
   ```

2. **Download recommended models**:
   ```bash
   # Primary model (recommended)
   ollama pull mistral:latest

   # Alternative models
   ollama pull phi3:latest
   ollama pull llama2:7b-chat
   ollama pull codellama:7b

   # For faster responses (smaller models)
   ollama pull phi3:mini
   ollama pull mistral:7b-instruct-q4_0  # Quantized for speed
   ```

3. **Verify installation**:
   ```bash
   ollama list
   ```

## 🎯 Quick Start

### Basic Usage
```bash
python Voice_Conversation_Bot.py
```

### Using Preset Profiles
```bash
# List available profiles
python Voice_Conversation_Bot.py --list-profiles

# Use specific profile
python Voice_Conversation_Bot.py --profile fast
python Voice_Conversation_Bot.py --profile ultra
python Voice_Conversation_Bot.py --profile filler_words
```

### Custom Configuration
```bash
# High sensitivity mode for quiet speech
python Voice_Conversation_Bot.py --high-sensitivity --auto-threshold

# Continuous conversation mode
python Voice_Conversation_Bot.py --continuous --stream-tts

# Fast response mode
python Voice_Conversation_Bot.py --model mistral:latest --stream --realtime-tts

# Debug mode for troubleshooting
python Voice_Conversation_Bot.py --debug --preload
```

## ⚙️ Configuration Profiles

The bot includes several preset configurations in `settings.json`:

- **`default`**: Balanced performance with all features enabled
- **`basic`**: Simple setup without advanced features
- **`fast`**: Optimized for speed with semantic caching
- **`ultra`**: Maximum performance with all optimizations
- **`filler_words`**: Tolerant of speech pauses and filler words
- **`phi`**: Uses Phi models for different response styles

## 🎛️ Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--model` | LLM model to use | `mistral:latest` |
| `--whisper-model` | Whisper model size | `base` |
| `--voice` | TTS voice selection | `af_heart` |
| `--stream` | Enable streaming responses | `True` |
| `--stream-tts` | Stream TTS during generation | `False` |
| `--realtime-tts` | Real-time token-level TTS | `False` |
| `--semantic-cache` | Enable response caching | `False` |
| `--continuous` | Continuous conversation mode | `False` |
| `--high-sensitivity` | High sensitivity microphone | `False` |
| `--debug` | Enable debug output | `False` |
| `--preload` | Preload models at startup | `False` |

## 📁 Project Structure

```
ai-voice-bot/Python_Scripts/
├── Voice_Conversation_Bot.py    # Main application
├── settings.json                # Configuration profiles
├── streaming_stt_llm.py        # Streaming speech processing
├── incremental_streaming_module.py  # Incremental processing
├── semantic_cache.py           # Response caching
├── model_warmer.py            # Model preloading
├── tts_prewarmer.py           # TTS optimization
├── /bat/                      # Batch files for quick launching
├── /backups/                  # Backup versions
├── /docs/                     # Documentation files
├── /modules/                  # Modular components
├── /simple_tools/             # Standalone tools
├── /utilities/                # Utility scripts
├── /warmup_cache/             # Model cache files
├── core/                      # Core orchestration modules
├── agents/                    # Multi-agent system
├── memory/                    # Semantic memory & RAG
├── config/                    # Configuration management
├── ux/                        # User experience enhancements
└── kokoro-env/               # Python virtual environment
```

## 🔧 Troubleshooting

### Common Issues

1. **"No module named 'pyaudio'"**
   ```bash
   # Windows specific
   pip install pipwin
   pipwin install pyaudio
   ```

2. **"FFmpeg not found"**
   - Download FFmpeg and add to PATH
   - Or use: `winget install ffmpeg`

3. **"Cannot connect to Ollama"**
   ```bash
   # Start Ollama service
   ollama serve
   
   # Check if running
   curl http://localhost:11434
   ```

4. **Poor speech recognition**
   - Use `--auto-threshold` to calibrate
   - Try `--high-sensitivity` for quiet speech
   - Check microphone permissions

5. **Slow responses**
   - Use `--preload` to preload models
   - Enable `--semantic-cache` for repeated queries
   - Try smaller models like `phi3:mini`

### Performance Optimization

1. **GPU Acceleration**:
   ```bash
   # Install CUDA-enabled PyTorch
   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. **Memory Management**:
   - Close other applications
   - Use quantized models (q4_0, q5_0)
   - Adjust `num_ctx` in model options

## 💡 Tips for Best Experience

1. **Use a good microphone** - Clear audio input significantly improves recognition
2. **Speak naturally** - The system handles pauses and filler words well
3. **Start with `--profile fast`** - Good balance of features and performance
4. **Enable `--preload`** - Faster responses after initial startup
5. **Use `--continuous`** - More natural conversation flow
6. **Experiment with voices** - Try different TTS voices for preference

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **OpenAI Whisper** for speech recognition
- **Ollama** for local LLM inference
- **Kokoro TTS** for natural voice synthesis
- **LangChain** for agent orchestration
- **FAISS** for vector similarity search

- **/** - Main directory containing the core Voice_Conversation_Bot.py file
- **/bat/** - Batch files for running different configurations
- **/backups/** - Backup versions of the Voice Conversation Bot
- **/docs/** - Documentation files
- **/modules/** - Modular components used by the main application
- **/simple_tools/** - Standalone tools for specific functions
- **/utilities/** - Utility scripts for support functions
- **/warmup_cache/** - Cache files for model warming
- **/kokoro-env/** - Python virtual environment for the project

## Key Files

- **Voice_Conversation_Bot.py** - The main application file
- **second.wav** - Transition sound played between user input and AI response
- **welcome_message.wav** - Welcome message played at startup

## Usage

To run the Voice Conversation Bot, use one of the batch files in the `/bat/` directory, such as:

```
bat\run_ultra_optimized_mode.bat
```

Or run the main script directly with Python:

```
python Voice_Conversation_Bot.py --help
```

## Configuration

The Voice Conversation Bot can be configured with various command-line arguments. Run with `--help` to see all available options.

## Simple Tools

For simple text-to-speech conversion without the full conversation capabilities, check out the tools in the `/simple_tools/` directory.

## Documentation

For more detailed documentation, see the files in the `/docs/` directory:

- **DYNAMIC_OPTIMIZATION.md** - Information about the dynamic optimization system
- **PERFORMANCE_OPTIMIZATION.md** - Details on performance optimization techniques
