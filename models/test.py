import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
FINETUNED_MODEL = "models/finetuned-model"

print("Loading model...")

if not os.path.exists(FINETUNED_MODEL):
    print(f"ERROR: Fine-tuned model not found at {FINETUNED_MODEL}")
    print("Please run train.py first!")
    exit(1)

tokenizer = AutoTokenizer.from_pretrained(FINETUNED_MODEL)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    trust_remote_code=True
)

model = PeftModel.from_pretrained(base_model, FINETUNED_MODEL)
model.eval()

print("✓ Model loaded!")
print()

def generate_response(instruction, max_length=200, temperature=0.7):
    prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.split("### Response:")[-1].strip()
    
    return response

print("=" * 60)
print("TESTING YOUR FINE-TUNED MODEL")
print("=" * 60)
print()

test_questions = [
    "What is Python?",
    "How do I create a list in Python?",
    "What is a function?",
    "Explain variables in Python"
]

for i, question in enumerate(test_questions, 1):
    print(f"Question {i}: {question}")
    answer = generate_response(question)
    print(f"Answer: {answer}")
    print("-" * 60)
    print()

print("=" * 60)
print("INTERACTIVE MODE")
print("=" * 60)
print("Type your questions (or 'quit' to exit)")
print()

while True:
    user_input = input("You: ").strip()
    
    if user_input.lower() in ['quit', 'exit', 'q']:
        print("Goodbye!")
        break
    
    if not user_input:
        continue
    
    response = generate_response(user_input)
    print(f"Bot: {response}")
    print()