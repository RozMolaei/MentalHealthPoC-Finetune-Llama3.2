# 🧠 Dr. Amelia - Mental Health Counselor Assistant

A fine-tuned LLaMA 3.2 3B model specialized for mental health counseling, built with Streamlit for an interactive web interface.

![Dr. Amelia Interface](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LLaMA](https://img.shields.io/badge/LLaMA_3.2_3B-000000?style=for-the-badge&logo=meta&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)

## 🎯 Overview

Dr. Amelia is an AI-powered mental health counselor assistant that provides compassionate, evidence-based guidance. The model has been fine-tuned on mental health conversations to offer thoughtful responses while maintaining a warm, professional tone.

### ✨ Features

- **🤖 Fine-tuned LLaMA 3.2 3B**: Specialized for mental health conversations
- **💬 Interactive Web Interface**: Built with Streamlit for easy access
- **📱 Responsive Design**: Works on desktop and mobile devices
- **🔄 Conversation History**: Maintains context across sessions
- **⚡ Real-time Responses**: Fast inference with optimized model
- **🎯 Specialized Training**: Trained on 3,500+ mental health conversations

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
CUDA-compatible GPU (recommended)
8GB+ RAM
```

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/RozMolaei/MentalHealthPoC-Finetune-Llama3.2.git
cd MentalHealthPoC-Finetune-Llama3.2
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the fine-tuning** (Optional - creates the trained model)
```bash
python notebooks/03_finetune_llama.py
```

4. **Launch the web application**
```bash
streamlit run dr_amelia_app.py
```

5. **Open your browser** to `http://localhost:8501`

## 📊 Training Results

The model was successfully fine-tuned with the following results:

- **Training Loss**: 3.02 → 2.36 (22% improvement)
- **Training Time**: ~63 minutes on RTX 3060
- **Dataset**: 3,512 mental health conversations
- **Parameters**: 24M trainable (0.75% of total)
- **Method**: LoRA (Low-Rank Adaptation)

### Training Progress
```
Initial Loss: 3.022
Final Loss: 2.359
Epochs: 1
Batch Size: 1 (with gradient accumulation)
Learning Rate: 1e-5
```

## 🛠️ Technical Architecture

### Model Details
- **Base Model**: `unsloth/Llama-3.2-3B-Instruct`
- **Quantization**: 4-bit (BitsAndBytesConfig)
- **Fine-tuning Method**: LoRA with rank=8
- **Target Modules**: q_proj, v_proj
- **Max Sequence Length**: 1024 tokens

### Data Pipeline
```
Raw CSV → Cleaning → Formatting → Tokenization → Training
```

### Prompt Template
```
### System: You are Dr. Amelia, a compassionate mental health counselor. 
Provide thoughtful, evidence-based guidance while maintaining a warm, professional tone.

### Human: {user_input}

### Assistant: {response}
```

## 📁 Project Structure

```
MentalHealthPoC-Finetune-Llama3.2/
├── dr_amelia_app.py              # Streamlit web application
├── notebooks/
│   ├── 03_finetune_llama.py      # Fine-tuning script
│   └── 03_finetune_llama.ipynb   # Jupyter notebook version
├── data/
│   └── raw/
│       └── mental_health_conversations.csv  # Training data
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## 💬 Example Conversations

### Anxiety Support
**Human**: "I'm feeling overwhelmed at work and can't sleep at night"

**Dr. Amelia**: "It sounds like you're experiencing work-related stress that's affecting your sleep. This is quite common. I'd suggest trying some breathing exercises before bed and setting clearer boundaries at work. Consider talking to your supervisor about your workload, and establish a calming bedtime routine..."

### Relationship Guidance
**Human**: "I'm having problems with my partner"

**Dr. Amelia**: "Relationship challenges can be very difficult. Communication is often key - try expressing your feelings using 'I' statements rather than blame. Consider if there are underlying issues that need addressing, and don't hesitate to seek couples counseling if needed..."

## 🔧 Configuration

### Model Paths
The application automatically searches for trained models in:
- `./dr-amelia-simple/`
- `./dr-amelia-llama-3.2-3b/`
- `./dr-amelia-output/`

If no fine-tuned model is found, it falls back to the base model.

### Training Parameters
You can modify training parameters in `03_finetune_llama.py`:
```python
# LoRA Configuration
r=8                    # Rank
lora_alpha=16         # Alpha parameter
target_modules=["q_proj", "v_proj"]

# Training Arguments
per_device_train_batch_size=1
num_train_epochs=1
learning_rate=1e-5
```

## 🎮 Usage Examples

### Quick Examples Available in App
- "I'm feeling overwhelmed at work"
- "I can't sleep and feel anxious"
- "I'm having relationship problems"
- "I feel sad and unmotivated"

### API-like Usage (Python)
```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load the fine-tuned model
tokenizer = AutoTokenizer.from_pretrained("./dr-amelia-simple")
model = AutoModelForCausalLM.from_pretrained("./dr-amelia-simple")

# Generate response
prompt = "I'm feeling anxious about my future"
inputs = tokenizer.encode(prompt, return_tensors="pt")
outputs = model.generate(inputs, max_new_tokens=200)
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
```

## 🚦 Getting Started with Development

### Environment Setup
```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install torch transformers streamlit datasets pandas
pip install accelerate bitsandbytes peft
```

### Running Training
```bash
# Full training with your data
python notebooks/03_finetune_llama.py

# Monitor with GPU usage
nvidia-smi -l 1
```

### Local Development
```bash
# Run with auto-reload
streamlit run dr_amelia_app.py --server.runOnSave true
```

## ⚠️ Important Disclaimers

- **Educational Purpose**: This is a proof-of-concept for educational purposes
- **Not Medical Advice**: Dr. Amelia provides informational support only
- **Seek Professional Help**: For serious mental health concerns, consult qualified professionals
- **Model Limitations**: AI responses may not always be appropriate or accurate

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Meta AI** for the LLaMA 3.2 model
- **Unsloth** for optimized model loading
- **Hugging Face** for the Transformers library
- **Streamlit** for the web framework
- Mental health conversation datasets for training data

## 📞 Contact

- **GitHub**: [@RozMolaei](https://github.com/RozMolaei)
- **Project**: [MentalHealthPoC-Finetune-Llama3.2](https://github.com/RozMolaei/MentalHealthPoC-Finetune-Llama3.2)

---

**Built with ❤️ for mental health awareness and AI education**