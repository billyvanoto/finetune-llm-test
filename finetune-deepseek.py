from unsloth import FastLanguageModel
from datasets import Dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import torch
import json

model_name = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
max_seq_length = 2048 # Can increase for longer reasoning traces
dtype = None # Auto Detection
lora_rank = 32 # Larger rank = smarter, but slower
file = json.load(open("dataset.json", "r"))

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype=dtype,
    load_in_4bit = True, # False for LoRA 16bit
    # fast_inference = True, # Enable vLLM fast inference
    # max_lora_rank = lora_rank,
    # gpu_memory_utilization = 0.7, # Reduce if out of memory
)

def format_for_unsloth(examples):
    prompt = "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n{output}"
    return prompt.format(instruction=examples["instruction"], output=examples["output"])

formatted_dataset = [format_for_unsloth(item) for item in file]
dataset = Dataset.from_dict({"text": formatted_dataset})

# Add LoRA adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = lora_rank, # Choose any number > 0 ! Suggested 8, 16, 32, 64, 128
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha = lora_rank*2, # *2 speeds up training
    lora_dropout=0, # Support any, but = 0 is optimized
    bias="none", # Support any, but = "none" is optimized
    use_gradient_checkpointing = "unsloth", # Reduces memory usage
    random_state = 3407,
    use_rslora=False, # Rank stabilized LoRA
    loftq_config=None, # LoftQ
)

# Training arguments optimized for Unsloth
trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=2,
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4, # Effective batch size = 8
        warmup_steps=10,
        num_train_epochs=1,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=25,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir="./outputs_deepseek", # change from outputs to outputs_coder
        save_strategy="epoch",
        save_total_limit=2,
        dataloader_pin_memory=False,
        report_to="none", # Disable Weights & Biases logging
    ),
)

# Train the model
trainer_stats = trainer.train()

# Save Model
model.save_pretrained_gguf("./gguf_model_deepseek", tokenizer, quantization_method="q4_k_m", maximum_memory_usage=0.5)