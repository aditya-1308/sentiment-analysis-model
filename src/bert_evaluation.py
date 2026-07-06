from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import time

print("Modules imported")
dataset = load_dataset("amazon_polarity", split={'train': 'train[:500]', 'test': 'test[:500]'})

print("Dataset loaded")
time.sleep(5)
# print(dataset)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

print("Tokenized")

def conversion_func(data):
    return tokenizer(data['content'], truncation=True, padding='max_length', max_length=128)

training_dataset = dataset['train'].select(range(500))
training_dataset = training_dataset.map(conversion_func, batched=True)

test_dataset = dataset['test'].select(range(500))
test_dataset = dataset['test'].map(conversion_func, batched=True)

print("Dataset converted to usable form.")

model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

print("Pretrained model loaded.")


training_args = TrainingArguments(
    output_dir='./results',
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=64,
    num_train_epochs=3,
    weight_decay=0.01,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=training_dataset,
    eval_dataset=test_dataset,
)


trainer.train()

results = trainer.evaluate()

print("\n\n\n")
# print(f"Evaluation Results: {results}")

# exit()
# predictions = trainer.predict(test_dataset)
predictions, labels, metrics = trainer.predict(test_dataset)

# preds = predictions.predictions.argmax(axis=-1)
# labels = predictions.label_ids

preds = torch.tensor(predictions).argmax(axis=-1)
labels = torch.tensor(labels)

accuracy = (preds == labels).float().mean().item()

tp = ((preds == 1) & (labels == 1))
fp = ((preds == 1) & (labels == 0))
tn = ((preds == 0) & (labels == 0))
fn = ((preds == 0) & (labels == 1))

cm = torch.tensor([[tn.sum(), fp.sum()], [fn.sum(), tp.sum()]])

precision = tp.sum().item() / (tp.sum().item() + fp.sum().item())
recall = tp.sum().item() / (tp.sum().item() + fn.sum().item())
f1 = 2 * (precision * recall) / (precision + recall)


print("\n\n\n")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


sns.heatmap(cm.numpy(), annot=True, fmt="d", cmap="Blues", xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()