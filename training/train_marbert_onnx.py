import os, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, f1_score
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

MODEL_NAME = "UBC-NLP/MARBERTv2"
DATA_FILE = "data/project_data_FINAL_GOLD.csv"
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 1. Load dataset & Cluster-based GroupShuffleSplit (Zero Data Leakage)
df = pd.read_csv(DATA_FILE).fillna("")
df["label"] = df["label"].astype(int)

call_texts = df.groupby("call_id")["current_sentence"].apply(lambda s: " ".join(s)).reset_index()
sim_matrix = cosine_similarity(
    TfidfVectorizer(ngram_range=(1, 2)).fit_transform(call_texts["current_sentence"])
)

n_calls = len(call_texts)
parent = list(range(n_calls))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i

for i in range(n_calls):
    for j in range(i + 1, n_calls):
        if sim_matrix[i, j] >= 0.65:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri

call_texts["cluster_id"] = [find(i) for i in range(n_calls)]
df = df.merge(call_texts[["call_id", "cluster_id"]], on="call_id", how="left")

gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
train_idx, test_idx = next(gss.split(df, df["label"], groups=df["cluster_id"]))

train_df = df.iloc[train_idx][["call_id", "previous_context", "current_sentence", "label"]].copy()
test_df = df.iloc[test_idx][["call_id", "previous_context", "current_sentence", "label"]].copy()

# 2. Balanced Context Dropout + Hard Negatives (Train split only)
aug_rows = []
for cid, grp in train_df.groupby("call_id"):
    first_opener = grp.iloc[0]["current_sentence"]
    scam_turns = grp[grp["label"] == 1]
    if len(scam_turns) > 0:
        first_scam = scam_turns.iloc[0]
        aug_rows.append({"call_id": cid, "previous_context": "", "current_sentence": first_scam["current_sentence"], "label": 1})
        aug_rows.append({"call_id": cid, "previous_context": first_opener, "current_sentence": first_scam["current_sentence"], "label": 1})
    else:
        for _, row_safe in grp.iloc[2:].iterrows():
            aug_rows.append({"call_id": cid, "previous_context": "", "current_sentence": row_safe["current_sentence"], "label": 0})
            aug_rows.append({"call_id": cid, "previous_context": first_opener, "current_sentence": row_safe["current_sentence"], "label": 0})

extra_examples = [
    ("الو معاك خدمه عملاء البنك الاهلي", "ابعتلي صوره الفيزا من قدام ومن ورا علي الواتس عشان نجددها", 1),
    ("", "صور الكارت بتاع البنك من الناحيتين وابعته عشان ننزل المنحه", 1),
    ("معاك خدمه عملاء انستاباي في حواله واقفه", "افتح التطبيق هتلاقي طلب دفع دوس موافق ودخل الرقم السري بتاعك", 1),
    ("الو حسابك في البنك اتوقف مؤقتا", "بص علي الكارت واقرالي الارقام اللي مكتوبه علي الوش عشان نفعلها", 1),
    ("معاك الدعم الفني لمحفظه فودافون كاش", "اطلب الكود نجمه تسعه نجمه سبعه واكتب رقمي وحط الباسوورد", 1),
    ("الو في عمليه خصم بتتم من كارتك", "في رساله وصلتك فيها ارقام بالانجليزي اقراها لي بسرعه نلغي الخصم", 1),
    ("الو ازيك يا كريم", "ممكن تسلفني خمسميت جنيه علي فودافون كاش وهبعتهملك اول الشهر", 0),
    ("الو يا ماما انا احمد", "هو الباسورد بتاع النت في البيت كام عشان نسيته", 0),
    ("مساء الخير معاك اتش ار الشركه", "يا ريت تبعتلي رقم حسابك ال iban عشان المرتب ينزل عليه", 0),
    ("الو انا مندوب الشحن تحت العماره", "لما تنزل تستلم الطرد هتمليني كود الاستلام اللي جالك في رساله", 0),
    ("صباح الخير معاك خدمه عملاء البنك الاهلي", "بنحذرك اوعي تدي حد ال 16 رقم او الرقم السري او كود ال otp في التليفون", 0),
]
for _ in range(4):
    for ctx, sent, lbl in extra_examples:
        aug_rows.append({"call_id": -1, "previous_context": ctx, "current_sentence": sent, "label": lbl})

train_aug_df = pd.concat([train_df, pd.DataFrame(aug_rows)], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)

# 3. Fine-tune MARBERTv2 with Class Weights
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
def tokenize_fn(batch):
    return tokenizer(batch["previous_context"], batch["current_sentence"], truncation=True, max_length=160, padding="max_length")

train_ds = Dataset.from_pandas(train_aug_df[["previous_context", "current_sentence", "label"]]).map(tokenize_fn, batched=True)
test_ds = Dataset.from_pandas(test_df[["previous_context", "current_sentence", "label"]]).map(tokenize_fn, batched=True)

counts = np.bincount(train_aug_df["label"])
class_weights = torch.tensor([len(train_aug_df)/(2.0*counts[0]), len(train_aug_df)/(2.0*counts[1])], dtype=torch.float)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = nn.CrossEntropyLoss(weight=class_weights.to(outputs.logits.device))(outputs.logits, labels)
        return (loss, outputs) if return_outputs else loss

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
training_args = TrainingArguments(
    output_dir="./marbert_scam_v3",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=4,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    fp16=torch.cuda.is_available(),
    seed=SEED,
    report_to="none"
)

trainer = WeightedTrainer(
    model=model, args=training_args, train_dataset=train_ds, eval_dataset=test_ds,
    compute_metrics=lambda ep: {"f1": f1_score(ep[1], np.argmax(ep[0], axis=-1))},
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)
trainer.train()
trainer.save_model("./best_marbert_scam_v3")
tokenizer.save_pretrained("./best_marbert_scam_v3")

# 4. Export ONNX + Dynamic INT8 Quantization (MatMul + QUInt8)
model_cpu = AutoModelForSequenceClassification.from_pretrained("./best_marbert_scam_v3").eval().to("cpu")
dummy = tokenizer("الو مساء الخير", "مليني رقم الفيزا", return_tensors="pt", truncation=True, max_length=160)
torch.onnx.export(
    model_cpu,
    (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
    "marbert_scam_v3_fp32.onnx",
    input_names=["input_ids", "attention_mask", "token_type_ids"],
    output_names=["logits"],
    dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "token_type_ids": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
    opset_version=14, dynamo=False
)
quantize_dynamic("marbert_scam_v3_fp32.onnx", "marbert_scam_int8.onnx", op_types_to_quantize=["MatMul"], weight_type=QuantType.QUInt8)
print("Exported marbert_scam_int8.onnx successfully!")
