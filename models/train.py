import json
import torch
import os
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

# Configuration
DATA_PATH = "data/training_data.json"
OUTPUT_DIR = "models/finetuned-model"
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
EPOCHS = 3
BATCH_SIZE = 4
LEARNING_RATE = 2e-4
MAX_SEQ_LENGTH = 512

print("=" * 50)
print("STEP 1: Loading training data...")
print("=" * 50)

if not os.path.exists(DATA_PATH):
    print(f"ERROR: {DATA_PATH} not found!")
    exit(1)

with open(DATA_PATH, 'r', encoding='utf-8') as f:
    data = json.load(f)

print(f"✓ Loaded {len(data)} training examples")

dataset = Dataset.from_list(data)

def format_instruction(example):
    text = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{example['instruction']}

### Response:
{example['response']}"""
    return {"text": text}

formatted_dataset = dataset.map(format_instruction)
split_dataset = formatted_dataset.train_test_split(test_size=0.2, seed=42)
train_data = split_dataset['train']
eval_data = split_dataset['test']

print(f"✓ Training samples: {len(train_data)}")
print(f"✓ Validation samples: {len(eval_data)}")
print()

print("=" * 50)
print("STEP 2: Loading base model...")
print("=" * 50)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if device == "cpu":
    print("⚠️  WARNING: No GPU detected. Training will be VERY slow!")
print()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    trust_remote_code=True
)

print(f"✓ Model loaded: {MODEL_NAME}")
print(f"✓ Model parameters: {model.num_parameters() / 1e9:.2f}B")
print()

print("=" * 50)
print("STEP 3: Configuring LoRA...")
print("=" * 50)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"✓ Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
print(f"✓ Total parameters: {total_params:,}")
print()

print("=" * 50)
print("STEP 4: Setting up training...")
print("=" * 50)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=4,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=10,
    logging_steps=10,
    evaluation_strategy="steps",
    eval_steps=20,
    save_strategy="steps",
    save_steps=50,
    save_total_limit=2,
    fp16=device == "cuda",
    optim="paged_adamw_8bit" if device == "cuda" else "adamw_torch",
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss"
)

print(f"✓ Training for {EPOCHS} epochs")
print(f"✓ Batch size: {BATCH_SIZE}")
print(f"✓ Learning rate: {LEARNING_RATE}")
print()

print("=" * 50)
print("STEP 5: Starting training...")
print("=" * 50)

trainer = SFTTrainer(
    model=model,
    train_dataset=train_data,
    eval_dataset=eval_data,
    peft_config=lora_config,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LENGTH,
    tokenizer=tokenizer,
    args=training_args
)

print("🚀 Training started...")
print()

trainer.train()

print()
print("=" * 50)
print("✓ TRAINING COMPLETE!")
print("=" * 50)
print()
print("Saving model...")

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"✓ Model saved to: {OUTPUT_DIR}")
print()
print("=" * 50)
print("ALL DONE! 🎉")
print("=" * 50)
print(f"Your fine-tuned model is ready at: {OUTPUT_DIR}")
print("Run 'python test.py' to try it out!")