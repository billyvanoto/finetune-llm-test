from unsloth import FastLanguageModel
from unsloth.chat_templates import standardize_sharegpt, get_chat_template
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

# model_name = "unsloth/Qwen2.5-1.5B"
model_name = "unsloth/Qwen2.5-Coder-7B-Instruct"
max_seq_length = 2048 # Can increase for longer reasoning traces
dtype = None # Auto Detection
lora_rank = 32 # Larger rank = smarter, but slower

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype=dtype,
    load_in_4bit = True, # False for LoRA 16bit
    # fast_inference = True, # Enable vLLM fast inference
    # max_lora_rank = lora_rank,
    # gpu_memory_utilization = 0.7, # Reduce if out of memory
)

# Load Dataset and Formatting Dataset
def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(convo, tokenize = False, add_generation_prompt = False) for convo in convos]
    return { "text": texts, }
pass

tokenizer = get_chat_template(tokenizer, chat_template = "qwen-2.5")
dataset = load_dataset("kusonooyasumi/golang-coder-for-qwen")
dataset = standardize_sharegpt(dataset["train"])
dataset = dataset.map(formatting_prompts_func, batched = True)
dataset = dataset.shuffle(seed=42).select(range(10000))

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
        output_dir="./outputs_coder", # change from outputs to outputs_coder
        save_strategy="epoch",
        save_total_limit=2,
        dataloader_pin_memory=False,
        report_to="none", # Disable Weights & Biases logging
    ),
)

# Train the model
# trainer_stats = trainer.train()
trainer_stats = trainer.train()

# Save Model
model.save_pretrained_gguf("./gguf_model_coder", tokenizer, quantization_method="q4_k_m", maximum_memory_usage=0.5)

# Test prompt
# messages = [
#     {
#         "role": "user",
#         "content": "implement a Go function for doing executes a command and returns the results.",
#     }
# ]

# input = tokenizer.apply_chat_template(
#     messages,
#     tokenize=True,
#     add_generation_prompt=True,
#     return_tensors="pt",
# ).to("cuda")
# outputs = model.generate(input_ids=input, max_length=100, pad_token_id=tokenizer.eos_token_id)
# response = tokenizer.batch_decode(outputs)[0]
# print(response)

# model.save_pretrained_gguf("gguf_model", tokenizer, quantization_method="q4_k_m")