from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_NAME = "ibm-granite/granite-3.3-2b-instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)

def generate_quiz(context, n_questions=3):
    """Generate multiple-choice quiz questions."""
    prompt = f"Generate {n_questions} multiple-choice quiz questions (with 4 options each and correct answers) from the following text:\n\n{context}"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=400)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def generate_fill_in_blanks(context, n_questions=3):
    """Generate fill-in-the-blank questions."""
    prompt = f"Create {n_questions} fill-in-the-blank questions from the text below. Include correct answers at the end.\n\nText:\n{context}"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=400)
    return tokenizer.decode(outputs[0], skip_special_tokens=True)
