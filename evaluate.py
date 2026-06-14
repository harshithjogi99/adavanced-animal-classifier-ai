import torch
import torch.nn as nn
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# 1. Setup system hardware and load our custom model weights
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.vgg16(weights=None)
model.classifier[6] = nn.Linear(4096, 4) # 4 Animals
model.load_state_dict(torch.load("animal_vgg16.pth", map_location=device))
model = model.to(device)
model.eval()

# 2. Match standard VGG16 evaluation pipelines
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

dataset = datasets.ImageFolder(root="archive/animals", transform=transform)
loader = DataLoader(dataset, batch_size=4, shuffle=False)
class_names = dataset.classes

all_preds = []
all_labels = []

# 3. Process all data to map predictions vs reality
print("📊 Calculating model accuracy metrics across all folders...")
with torch.no_grad():
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# 4. Generate the Engineering Confusion Matrix Plot
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)

ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=class_names, yticklabels=class_names,
       title="AI Classification Confusion Matrix",
       ylabel="True Label (Reality)",
       xlabel="Predicted Label (AI Guess)")

# Loop to write the numbers inside the grid boxes
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2. else "black")

fig.tight_layout()
plt.savefig("model_performance_report.png")
print("\n✅ Evaluation Matrix successfully generated and saved as 'model_performance_report.png'!")
print("\n📈 Detailed Performance Statistics:")
print(classification_report(all_labels, all_preds, target_names=class_names))