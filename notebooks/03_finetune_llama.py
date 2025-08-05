# Simplified, robust training script for Dr. Amelia
# Focuses on reliability over speed optimizations

import os
import sys
import torch
import pandas as pd
from datasets import Dataset
import warnings
warnings.filterwarnings("ignore")

# Disable potential problematic optimizations
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TORCH_COMPILE'] = '0'  # Disable torch.compile

print("🚀 Simple & Reliable Dr. Amelia Training")
print("=" * 60)

def check_system():
    print("🔍 System Status:")
    print(f"   PyTorch: {torch.__version__}")
    print(f"   CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

def load_simple_model():
    """Load model with most compatible settings"""
    print("\n📥 Loading model (conservative settings)...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        
        # Simple 4-bit config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        
        tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-3B-Instruct")
        tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModelForCausalLM.from_pretrained(
            "unsloth/Llama-3.2-3B-Instruct",
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        
        print("✅ Model loaded successfully!")
        return model, tokenizer
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return None, None

def prepare_data(tokenizer):
    """Prepare training data"""
    print("\n📊 Loading dataset...")
    
    # Try to load dataset
    possible_paths = [
        "data/raw/mental_health_conversations.csv",
        "../data/raw/mental_health_conversations.csv"
    ]
    
    df = None
    for path in possible_paths:
        if os.path.exists(path):
            df = pd.read_csv(path, encoding='utf-8')
            print(f"✅ Loaded {len(df)} conversations from {path}")
            break
    
    if df is None:
        print("📝 Using sample data...")
        df = pd.DataFrame({
            'Context': [
                "I feel anxious about work",
                "I can't sleep at night", 
                "I feel sad all the time",
                "I'm having relationship problems",
                "I feel overwhelmed with everything"
            ],
            'Response': [
                "Work anxiety is common. Try breathing exercises and setting boundaries.",
                "Sleep hygiene is important. Consider a consistent bedtime routine.",
                "Persistent sadness may indicate depression. Consider professional help.",
                "Relationships require communication. Consider couples counseling.",
                "Feeling overwhelmed is a sign to slow down and prioritize self-care."
            ]
        })
        print(f"✅ Created sample dataset with {len(df)} conversations")
    
    # Clean and format
    df = df.dropna(subset=['Context', 'Response']).reset_index(drop=True)
    
    print("\n🔤 Formatting conversations...")
    
    system_prompt = "You are Dr. Amelia, a compassionate mental health counselor. Provide thoughtful, evidence-based guidance while maintaining a warm, professional tone."
    
    formatted_texts = []
    for _, row in df.iterrows():
        # Simple format without complex chat templates
        text = f"### System: {system_prompt}\n\n### Human: {row['Context']}\n\n### Assistant: {row['Response']}<|endoftext|>"
        formatted_texts.append(text)
    
    print(f"✅ Formatted {len(formatted_texts)} conversations")
    
    # Create dataset
    dataset = Dataset.from_dict({"text": formatted_texts})
    split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
    
    print(f"✅ Training: {len(split_dataset['train'])}, Test: {len(split_dataset['test'])}")
    return split_dataset

def setup_simple_lora(model):
    """Setup basic LoRA"""
    print("\n⚙️ Setting up LoRA...")
    
    try:
        from peft import LoraConfig, get_peft_model
        
        lora_config = LoraConfig(
            r=8,  # Smaller rank for stability
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],  # Only q and v for simplicity
            lora_dropout=0.0,  # No dropout for Unsloth compatibility
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        model = get_peft_model(model, lora_config)
        print("✅ LoRA applied successfully!")
        return model
        
    except Exception as e:
        print(f"❌ LoRA setup failed: {e}")
        return model

def tokenize_dataset(dataset, tokenizer):
    """Tokenize the dataset"""
    print("\n🔤 Tokenizing dataset...")
    
    def tokenize_function(examples):
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=1024,  # Shorter for stability
            return_tensors=None
        )
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized
    
    tokenized_train = dataset["train"].map(tokenize_function, batched=True, remove_columns=["text"])
    tokenized_test = dataset["test"].map(tokenize_function, batched=True, remove_columns=["text"])
    
    print("✅ Tokenization completed!")
    return {"train": tokenized_train, "test": tokenized_test}

def create_simple_trainer(model, tokenizer, dataset):
    """Create a simple, reliable trainer"""
    print("\n👨‍🏫 Creating trainer...")
    
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
    
    # Very conservative training arguments
    training_args = TrainingArguments(
        output_dir="./dr-amelia-simple",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,  # Smaller accumulation
        num_train_epochs=1,
        learning_rate=1e-5,  # Lower learning rate
        bf16=True,  # Use bfloat16
        fp16=False,  # No fp16
        logging_steps=10,
        save_steps=100,
        save_total_limit=1,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        max_grad_norm=1.0,  # Gradient clipping
    )
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=data_collator,
    )
    
    print("✅ Trainer created successfully!")
    return trainer

def train_simple(trainer):
    """Train with simple approach"""
    print("\n🔥 Starting training...")
    print("This will take 5-10 minutes...")
    
    try:
        # Clear cache before training
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        trainer_stats = trainer.train()
        print("✅ Training completed successfully!")
        return True, trainer_stats
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False, None

def test_simple(model, tokenizer):
    """Test the model"""
    print("\n🧪 Testing Dr. Amelia...")
    
    test_prompts = [
        "I'm feeling overwhelmed at work",
        "I can't sleep and feel anxious",
        "I'm having relationship problems"
    ]
    
    for prompt in test_prompts:
        input_text = f"### System: You are Dr. Amelia, a compassionate mental health counselor.\n\n### Human: {prompt}\n\n### Assistant:"
        
        inputs = tokenizer.encode(input_text, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = inputs.cuda()
        
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_new_tokens=100,
                temperature=0.7,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        assistant_response = response.split("### Assistant:")[-1].strip()
        
        print(f"\n💬 Human: {prompt}")
        print(f"🩺 Dr. Amelia: {assistant_response[:150]}...")

def save_simple(model, tokenizer):
    """Save the model"""
    print("\n💾 Saving Dr. Amelia...")
    
    output_dir = "./dr-amelia-simple"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"✅ Model saved to: {output_dir}")

def main():
    """Main function"""
    try:
        check_system()
        
        # Load model
        model, tokenizer = load_simple_model()
        if model is None:
            return
        
        # Prepare data
        dataset = prepare_data(tokenizer)
        
        # Setup LoRA
        model = setup_simple_lora(model)
        
        # Tokenize
        tokenized_dataset = tokenize_dataset(dataset, tokenizer)
        
        # Create trainer
        trainer = create_simple_trainer(model, tokenizer, tokenized_dataset)
        
        # Train
        success, stats = train_simple(trainer)
        
        if success:
            # Test
            test_simple(model, tokenizer)
            
            # Save
            save_simple(model, tokenizer)
            
            print("\n🎉 SUCCESS! Dr. Amelia is ready!")
        else:
            print("\n❌ Training failed")
            
    except Exception as e:
        print(f"\n❌ Critical error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("\n🧹 Cleanup completed")

if __name__ == "__main__":
    main()