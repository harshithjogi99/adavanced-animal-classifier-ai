import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import os

# 1. Hardware Detection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Running Pipeline on: {device}")

# 2. Advanced Data Augmentation & Train/Test Split
# This takes your 14 images and randomly twists, flips, and shifts them live!
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),      # 50% chance to flip image sideways
    transforms.RandomRotation(degrees=15),        # Rotate randomly up to 15 degrees
    transforms.ColorJitter(brightness=0.2),       # Shift brightness slightly
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Validation data should NEVER be augmented (keep the exam clean!)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load master dataset
full_dataset = datasets.ImageFolder(root="archive/animals")
print(f"✅ Successfully found classes: {full_dataset.classes}")

# Calculate 80% Train / 20% Validation Split
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size

# Split the dataset randomly, then apply their respective transforms
train_data, val_data = random_split(full_dataset, [train_size, val_size])
train_data.dataset.transform = train_transform
val_data.dataset.transform = val_transform

# Create professional Data Loaders
train_loader = DataLoader(train_data, batch_size=4, shuffle=True)
val_loader = DataLoader(val_data, batch_size=4, shuffle=False)

print(f"📊 Dataset Split Complete: {train_size} training images | {val_size} hidden testing images.")

# 3. Model Architecture Construction
model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
for param in model.features.parameters():
    param.requires_grad = False  # Freeze early layers to save CPU power

model.classifier[6] = nn.Linear(4096, 5) 
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# 4. Upgraded Training Loop with Live Exam Tracking
print("🏋️ Training starting now...")
epochs = 5

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
    epoch_loss = running_loss / len(train_loader.dataset)
    
    # Run the Secret Exam (Validation)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    val_accuracy = (correct / total) * 100 if total > 0 else 0
    
    print(f"Epoch [{epoch+1}/{epochs}] ➔ Train Loss: {epoch_loss:.4f} | Secret Exam Accuracy: {val_accuracy:.2f}%")

# 5. Save the Upgraded Brain File
torch.save(model.state_dict(), "animal_vgg16.pth")
print("💾 Done! Upgraded model saved as 'animal_vgg16.pth'")