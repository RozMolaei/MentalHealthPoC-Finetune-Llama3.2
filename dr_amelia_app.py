# Dr. Amelia - Mental Health Counselor Assistant
# Streamlit app using the trained model

import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os

# Page configuration
st.set_page_config(
    page_title="Dr. Amelia - Mental Health Assistant",
    page_icon="🧠",
    layout="wide"
)

# Title and description
st.title("🧠 Dr. Amelia - Mental Health Counselor Assistant")
st.markdown("*Your compassionate AI mental health counselor, fine-tuned on mental health conversations*")

# Sidebar
st.sidebar.header("🎯 Model Info")

# Initialize session state
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

@st.cache_resource
def load_dr_amelia():
    """Load the trained Dr. Amelia model"""
    st.sidebar.info("🔄 Loading Dr. Amelia...")
    
    model_paths = [
        "./dr-amelia-simple",
        "./dr-amelia-llama-3.2-3b",
        "./dr-amelia-output"
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.bfloat16,
                    device_map="auto"
                )
                
                st.sidebar.success(f"✅ Dr. Amelia loaded from {model_path}")
                st.sidebar.info(f"📊 Parameters: {model.num_parameters():,}")
                
                return model, tokenizer, model_path
                
            except Exception as e:
                st.sidebar.warning(f"⚠️ Failed to load from {model_path}: {e}")
                continue
    
    # Fallback to base model
    st.sidebar.warning("⚠️ Using base model (no fine-tuning found)")
    try:
        tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")
        model = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-3B-Instruct",
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        return model, tokenizer, "base"
    except Exception as e:
        st.sidebar.error(f"❌ Failed to load any model: {e}")
        return None, None, None

def generate_response(prompt, model, tokenizer):
    """Generate Dr. Amelia's response"""
    if model is None or tokenizer is None:
        return "❌ Dr. Amelia is not available. Please check the model loading."
    
    try:
        # Format the prompt
        system_prompt = "You are Dr. Amelia, a compassionate mental health counselor. Provide thoughtful, evidence-based guidance while maintaining a warm, professional tone."
        
        formatted_prompt = f"### System: {system_prompt}\n\n### Human: {prompt}\n\n### Assistant:"
        
        # Tokenize
        inputs = tokenizer.encode(formatted_prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.cuda()
        
        # Generate response
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                top_p=0.9
            )
        
        # Decode response
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract just Dr. Amelia's response
        if "### Assistant:" in response:
            dr_response = response.split("### Assistant:")[-1].strip()
        else:
            dr_response = response.replace(formatted_prompt, "").strip()
        
        return dr_response
        
    except Exception as e:
        return f"❌ Error generating response: {e}"

# Load model
model, tokenizer, model_path = load_dr_amelia()

# Main interface
col1, col2 = st.columns([3, 1])

with col1:
    st.header("💬 Chat with Dr. Amelia")
    
    # User input
    user_input = st.text_area(
        "How are you feeling today? What would you like to talk about?",
        placeholder="I'm feeling anxious about work and can't sleep at night...",
        height=120,
        key="user_input"
    )
    
    # Generate response button
    if st.button("🗣️ Talk to Dr. Amelia", type="primary", use_container_width=True):
        if user_input.strip():
            with st.spinner("Dr. Amelia is thinking..."):
                response = generate_response(user_input, model, tokenizer)
                
                # Add to conversation history
                st.session_state.conversation_history.append({
                    'user': user_input,
                    'assistant': response
                })
                
                # Clear input
                st.rerun()
        else:
            st.warning("Please share what's on your mind first.")
    
    # Display conversation history
    if st.session_state.conversation_history:
        st.header("📝 Your Conversation with Dr. Amelia")
        
        for i, conversation in enumerate(reversed(st.session_state.conversation_history[-5:]), 1):
            with st.expander(f"Session {len(st.session_state.conversation_history) - i + 1}", expanded=(i==1)):
                st.markdown(f"**You:** {conversation['user']}")
                st.markdown(f"**Dr. Amelia:** {conversation['assistant']}")

with col2:
    st.header("ℹ️ About Dr. Amelia")
    
    if model is not None:
        st.success("✅ Dr. Amelia is Online")
        st.info(f"📍 Model: {model_path}")
        if torch.cuda.is_available():
            st.info(f"🖥️ GPU: {torch.cuda.get_device_name(0)}")
    else:
        st.error("❌ Dr. Amelia is Offline")
    
    st.markdown("""
    ### 🎯 How Dr. Amelia Can Help
    
    - **Active Listening**: Non-judgmental support
    - **Coping Strategies**: Evidence-based techniques
    - **Mental Health Education**: Understanding your feelings
    - **Resource Guidance**: When to seek professional help
    
    ### 💡 Example Topics
    - Work stress and anxiety
    - Sleep difficulties
    - Relationship challenges
    - Mood changes
    - General mental wellness
    """)
    
    # Quick example buttons
    st.header("🚀 Quick Examples")
    
    examples = [
        "I'm feeling overwhelmed at work",
        "I can't sleep and feel anxious",
        "I'm having relationship problems",
        "I feel sad and unmotivated"
    ]
    
    for example in examples:
        if st.button(example, key=f"example_{example}", use_container_width=True):
            st.session_state.user_input = example
            st.rerun()

# Footer
st.markdown("---")

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("""
    <div style='text-align: center'>
    ⚠️ <strong>Important Disclaimer</strong><br>
    Dr. Amelia is an AI assistant for informational and emotional support purposes only.<br>
    For serious mental health concerns, please consult a qualified professional.
    </div>
    """, unsafe_allow_html=True)

# Clear conversation button in sidebar
if st.sidebar.button("🗑️ Clear Conversation", use_container_width=True):
    st.session_state.conversation_history = []
    st.rerun()

# Training info in sidebar
if model_path and model_path != "base":
    st.sidebar.markdown("---")
    st.sidebar.header("🎓 Training Details")
    st.sidebar.markdown("""
    **Model:** Llama 3.2 3B  
    **Training:** Mental health conversations  
    **Loss:** 3.02 → 2.36  
    **Parameters:** 24M trainable (0.75%)  
    **Training Time:** 63 minutes  
    """)

st.sidebar.markdown("---")
st.sidebar.markdown("*Built with ❤️ using Streamlit & Transformers*")