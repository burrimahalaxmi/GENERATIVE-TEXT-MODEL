!pip install transformers torch

import torch
from transformers
import GPT2LMHeadModel, GPT2Tokenizer

def load_text_generator():
    """Initializes and returns the pre-trained GPT-2 model and tokenizer."""
    print("Loading pre-trained GPT-2 model... (This may take a moment)")

    # Load tokenizer and model
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")

    # Configure padding token to prevent warnings
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id

    # Move model to GPU if available for faster generation
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    print(f"Model successfully loaded on device: {device}\n")
    return model, tokenizer, device

def generate_paragraph(prompt, model, tokenizer, device, max_length=150):
    """Generates a coherent paragraph based on a user prompt."""
    # Encode the input text prompt to tensor tokens
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # Create attention mask
    attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=device)

    # Generate text sequences using advanced sampling techniques
    output_sequences = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_length=max_length,
        num_return_sequences=1,
        no_repeat_ngram_size=2,     # Prevents repetitive loops
        do_sample=True,             # Enables creative sampling instead of greedy search
        top_k=50,                   # Keeps only top 50 high-probability tokens
        top_p=0.92,                 # Nucleus sampling
        temperature=0.75            # Controls randomness (lower = more focused)
    )

    # Decode token IDs back to a human-readable string
    generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
    return generated_text

def main():
    # 1. Setup the model setup
    model, tokenizer, device = load_text_generator()

    print("==================================================")
    print("      CODTECH GENERATIVE TEXT MODEL INTERFACE     ")
    print("==================================================\n")

    # 2. Interactive user prompt loop
    while True:
        user_prompt = input("Enter a topic or prompt (or type 'exit' to quit): ").strip()

        if user_prompt.lower() == 'exit':
            print("Exiting application. Goodbye!")
            break

        if not user_prompt:
            print("Prompt cannot be empty. Please try again.")
            continue

        print("\nGenerating paragraph...")
        try:
            result = generate_paragraph(user_prompt, model, tokenizer, device)
            print("\n--- Generated Output ---")
            print(result)
            print("-" * 24 + "\n")
        except Exception as e:
            print(f"An error occurred during text generation: {e}\n")

if __name__ == "__main__":
    main()
