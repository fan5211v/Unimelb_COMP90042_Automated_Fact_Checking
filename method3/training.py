# Method 3 - Fine-tune DeepSeek-R1-Distill-Qwen-7B with QLoRA
# Usage: python training.py task1   (or task2)
# Each task trains its own LoRA adapter, saved to models/method3/<task>

import os
import sys
import random
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, set_seed
from peft import LoraConfig, get_peft_model

TASK = sys.argv[1]
assert TASK in ["task1", "task2"], "The task must be task1 or task2"

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
SEED       = 42
set_seed(SEED)

PATH_PREFIX = ".."
PATH_ADAPTER = PATH_PREFIX + "/models/method3/" + TASK
os.makedirs(PATH_ADAPTER, exist_ok=True)


# 1. Prepare data

data_tran_filtered = pd.read_json(PATH_PREFIX + "/data/data_evidence_filtering/df_tran_matched.json", orient='index')
data_vald_filtered = pd.read_json(PATH_PREFIX + "/data/data_evidence_filtering/df_vald_matched.json", orient='index')
data_evdn_filtered = pd.read_json(PATH_PREFIX + "/data/data_evidence_filtering/df_evdn.json", orient='index')

# The prompts must be the same as in tasks_pipeline.ipynb
MAX_WORDS = 100
LABELS    = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]

# Function: Keep the first words of a long evidence
def cut_text(text):
    return " ".join(text.split()[:MAX_WORDS])

def format_prompt_task1(claim, evidence):
    return f"Is the evidence relevant for verifying the claim?\nClaim: {claim}\nEvidence: {cut_text(evidence)}\nAnswer:"

def format_prompt_task2(claim, evidences):
    lines = "\n".join(f"- {cut_text(text)}" for text in evidences)
    return f"Decide the label of the claim from the evidence: SUPPORTS, REFUTES, NOT_ENOUGH_INFO or DISPUTED.\nClaim: {claim}\nEvidence:\n{lines}\nAnswer:"

# The answers of the model
ANSWERS_TASK1 = [" No", " Yes"]
ANSWERS_TASK2 = [" " + label for label in LABELS]


# Task 1 samples: each annotated evidence is a positive sample, and 5-10 evidences from the candidates are negative
def sampling_pos_neg(data_origin, data_evdn):
    samples = []
    for idx, row in data_origin.iterrows():
        for ev_id in row['evidences']:
            samples.append({'prompt': format_prompt_task1(row['claim'], data_evdn.loc[ev_id, 'evidence']), 'label': 1})
        num_to_sample = min(len(row['evidences_mismatched']), random.randint(5, 10))
        for ev_id in random.sample(row['evidences_mismatched'], num_to_sample):
            samples.append({'prompt': format_prompt_task1(row['claim'], data_evdn.loc[ev_id, 'evidence']), 'label': 0})
    return pd.DataFrame(samples)

# Task 2 samples: a claim with its annotated evidences and its label
def sampling_claims(data_origin, data_evdn):
    samples = []
    for idx, row in data_origin.iterrows():
        evidences = [data_evdn.loc[ev_id, 'evidence'] for ev_id in row['evidences']]
        samples.append({'prompt': format_prompt_task2(row['claim'], evidences), 'label': LABELS.index(row['label'])})
    return pd.DataFrame(samples)

if TASK == "task1":
    df_tran = sampling_pos_neg(data_tran_filtered, data_evdn_filtered)
    df_vald = sampling_pos_neg(data_vald_filtered, data_evdn_filtered)
    ANSWERS = ANSWERS_TASK1
else:
    df_tran = sampling_claims(data_tran_filtered, data_evdn_filtered)
    df_vald = sampling_claims(data_vald_filtered, data_evdn_filtered)
    ANSWERS = ANSWERS_TASK2

print("Training samples count:", len(df_tran))
print("Validation samples count:", len(df_vald))
print("Training label counts:", df_tran['label'].value_counts().sort_index().to_dict())
print("Example prompt:")
print(df_tran['prompt'].iloc[0] + ANSWERS[df_tran['label'].iloc[0]])


# 2. Dataset and DataLoader

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# The first token of each answer, used to read the prediction of the model
ANSWER_IDS = [tokenizer(answer, add_special_tokens=False)['input_ids'][0] for answer in ANSWERS]
assert len(set(ANSWER_IDS)) == len(ANSWERS), "The answers must start with different tokens"

class AnswerDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.samples   = df.to_dict('records')
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample     = self.samples[idx]
        prompt_ids = self.tokenizer(sample['prompt'])['input_ids']
        # The answer ends with the end token, and only the answer is used for the loss
        answer_ids = self.tokenizer(ANSWERS[sample['label']], add_special_tokens=False)['input_ids'] + [self.tokenizer.eos_token_id]
        return {'input_ids': prompt_ids + answer_ids,
                'labels': [-100] * len(prompt_ids) + answer_ids,
                'label': sample['label']}

# Function: Pad each batch to its longest sequence
def collate_answer(batch):
    length = max(len(x['input_ids']) for x in batch)
    input_ids = torch.full((len(batch), length), tokenizer.pad_token_id)
    attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
    labels = torch.full((len(batch), length), -100)
    for i, x in enumerate(batch):
        size = len(x['input_ids'])
        input_ids[i, :size]      = torch.tensor(x['input_ids'])
        attention_mask[i, :size] = 1
        labels[i, :size]         = torch.tensor(x['labels'])
    return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels,
            'label': torch.tensor([x['label'] for x in batch])}

dataset_tran = AnswerDataset(df_tran, tokenizer)
dataset_vald = AnswerDataset(df_vald, tokenizer)

# Task 2 prompts are longer, so a smaller batch is accumulated to the same effective batch size of 8
BATCH_SIZE  = 8 if TASK == "task1" else 2
ACCUM_STEPS = 8 // BATCH_SIZE
dataloader_tran = DataLoader(dataset_tran, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_answer, num_workers=4)
dataloader_vald = DataLoader(dataset_vald, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_answer, num_workers=4)

sample_temp = dataset_tran[0]
print("Input IDs length:", len(sample_temp['input_ids']))
print("Decoded input:", tokenizer.decode(sample_temp['input_ids']))


# 3. Model design

device = torch.device('cuda')

# The base model is loaded in 4 bits, and only the LoRA weights are trained
config_quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=config_quant, dtype=torch.bfloat16, device_map={"": 0})
model.gradient_checkpointing_enable()
model.enable_input_require_grads()

config_lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, config_lora)
model.print_trainable_parameters()


# 4. Model training and evaluation

# Function: Loss and accuracy on a data loader, the prediction is the answer with the highest score at the first answer token
def evaluate_model(model, data_loader):
    model.eval()
    total_loss = 0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for batch in data_loader:
            labels = batch['labels'].to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=labels)
            total_loss += outputs.loss.item()

            # The logits at the position before the first answer token predict that token
            start     = (labels != -100).int().argmax(dim=1)
            logits    = outputs.logits[torch.arange(len(start)), start - 1][:, ANSWER_IDS]
            predicted = logits.argmax(dim=1).cpu()
            correct  += (predicted == batch['label']).sum().item()
            total    += len(start)

    return total_loss / len(data_loader), correct / total

def train_model(model, train_loader, val_loader, num_epochs=3, learning_rate=1e-4, patience=1):

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=learning_rate)

    best_val_loss    = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):

        model.train()
        total_loss = 0

        optimizer.zero_grad()
        for step, batch in enumerate(train_loader, 1):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device),
                                labels=batch['labels'].to(device))
            (outputs.loss / ACCUM_STEPS).backward()
            if step % ACCUM_STEPS == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            total_loss += outputs.loss.item()
            if step % 100 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Step {step}/{len(train_loader)}, Training Loss: {total_loss / step:.4f}", flush=True)

        print(f"Epoch {epoch+1}/{num_epochs}, Training Loss: {total_loss / len(train_loader):.4f}")

        # Evaluate on validation set
        val_loss, val_accuracy = evaluate_model(model, val_loader)
        print(f"Epoch {epoch+1}/{num_epochs}, Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}", flush=True)

        # Early Stopping, only the weights with the lowest validation loss are saved
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(PATH_ADAPTER)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("Early stopping triggered")
                break

    print(f"Best validation loss: {best_val_loss:.4f}, saved to {PATH_ADAPTER}")

train_model(model, dataloader_tran, dataloader_vald)
