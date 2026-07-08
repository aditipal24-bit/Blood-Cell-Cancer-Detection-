import os
import cv2
import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from torchvision import models, transforms
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import torch
import torch.nn as nn
from PIL import Image

# =====================
# STEP 1: CHECK DATASET
# =====================
dataset_path = '.'  # current folder, kyunki sab kuch yahin hai
labels = [folder for folder in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, folder))]

print("Cell types found:", labels)

for label in labels:
    folder_path = os.path.join(dataset_path, label)
    num_images = len(os.listdir(folder_path))
    print(f"{label}: {num_images} images")


# =====================
# STEP 2: TEXTURE FEATURE EXTRACTION (LBP + GLCM)
# =====================

def extract_lbp_glcm_features(img_gray):
    # LBP - texture pattern capture karta hai
    lbp = local_binary_pattern(img_gray, P=8, R=1, method='uniform')
    (hist, _) = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10))
    hist = hist.astype("float")
    hist /= (hist.sum() + 1e-6)  # normalize karna taaki sab images comparable ho

    # GLCM - gray-level patterns ka relationship
    glcm = graycomatrix(img_gray, [1], [0], levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]

    glcm_features = [contrast, correlation, energy, homogeneity]
    return np.concatenate([hist, glcm_features])

print("\nFeature extraction function ready!")    

# =====================
# STEP 3: DEEP LEARNING FEATURE EXTRACTION (ResNet18)
# =====================

# Pre-trained ResNet18 model load karna
cnn_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
cnn_model.fc = nn.Identity()  # last classification layer hata di, hume sirf features chahiye
cnn_model.eval()  # evaluation mode - training nahi karni

# Image ko ResNet18 ke format mein convert karne ke liye
cnn_transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ResNet ko fixed size chahiye
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])  # standard normalization values
])

def extract_cnn_features(img_rgb):
    img_tensor = cnn_transform(Image.fromarray(img_rgb)).unsqueeze(0)
    with torch.no_grad():  # gradient calculate nahi karni, sirf prediction chahiye
        features = cnn_model(img_tensor)
    return features.squeeze().numpy()

print("ResNet18 model loaded and ready!")

# =====================
# STEP 4: PROCESS ALL IMAGES - EXTRACT FEATURES
# =====================

print("\nStarting feature extraction for all images... (this will take a few minutes)")

X = []  # features store karne ke liye
y = []  # labels store karne ke liye

for label in labels:
    img_dir = os.path.join(dataset_path, label)
    files = os.listdir(img_dir)
    print(f"Processing {label}: {len(files)} images...")
    
    for file in files:
        path = os.path.join(img_dir, file)
        img = cv2.imread(path)
        
        if img is None:  # corrupt/unreadable image skip karo
            continue
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        lbp_glcm_feat = extract_lbp_glcm_features(img_gray)
        cnn_feat = extract_cnn_features(img_rgb)
        combined_feat = np.hstack((lbp_glcm_feat, cnn_feat))

        X.append(combined_feat)
        y.append(label)

print(f"\nFeature extraction complete! Total samples: {len(X)}")
print(f"Feature vector size per image: {len(X[0])}")

# Features ko save kar lete hain, taaki dobara extract na karna pade
import pickle
with open('features_labels.pkl', 'wb') as f:
    pickle.dump({'features': X, 'labels': y}, f)

print("Features saved to 'features_labels.pkl'")

# =====================
# STEP 5: TRAIN MLP CLASSIFIER
# =====================

from sklearn.preprocessing import LabelEncoder
from torch.utils.data import TensorDataset, DataLoader

# Saved features load karo
with open('features_labels.pkl', 'rb') as f:
    data = pickle.load(f)
    X = data['features']
    y = data['labels']

# Labels ko numbers mein convert karna (jaise basophil=0, monocyte=1, etc.)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Train-Test split - 80% training ke liye, 20% testing ke liye
X = np.array(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

# PyTorch tensors mein convert karna
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)
y_test_tensor = torch.tensor(y_test, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=64)

# MLP Model Define Karna - ek simple neural network
class MLPClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super(MLPClassifier, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = MLPClassifier(input_size=X.shape[1], num_classes=len(np.unique(y_encoded))).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print("\nModel architecture ready! Starting training...\n")

# =====================
# STEP 6: TRAINING LOOP
# =====================

train_loss_list = []
val_loss_list = []
train_accuracy_list = []
val_accuracy_list = []

num_epochs = 15

for epoch in range(num_epochs):
    # --- Training Phase ---
    model.train()
    running_loss = 0
    correct = 0
    total = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        predicted = torch.argmax(preds, 1)
        correct += (predicted == yb).sum().item()
        total += yb.size(0)

    train_loss = running_loss / len(train_loader)
    train_accuracy = correct / total

    # --- Validation Phase ---
    model.eval()
    val_loss = 0
    correct_val = 0
    total_val = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            val_loss += loss.item()
            predicted = torch.argmax(preds, 1)
            correct_val += (predicted == yb).sum().item()
            total_val += yb.size(0)

    val_loss /= len(test_loader)
    val_accuracy = correct_val / total_val

    train_loss_list.append(train_loss)
    val_loss_list.append(val_loss)
    train_accuracy_list.append(train_accuracy)
    val_accuracy_list.append(val_accuracy)

    print(f"Epoch {epoch+1}/{num_epochs}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}, "
          f"Train Acc = {train_accuracy:.4f}, Val Acc = {val_accuracy:.4f}")
    
    # =====================
# STEP 7: FINAL EVALUATION
# =====================

model.eval()
all_preds = []
all_labels = []

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        outputs = model(xb)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(yb.numpy())

print("\n========== FINAL CLASSIFICATION REPORT ==========")
print(classification_report(all_labels, all_preds, target_names=le.classes_))

# =====================
# STEP 8: VISUALIZATIONS
# =====================

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc

# 1. Training & Validation Accuracy/Loss
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(train_accuracy_list, label='Train Acc')
plt.plot(val_accuracy_list, label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training & Validation Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_loss_list, label='Train Loss')
plt.plot(val_loss_list, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training & Validation Loss')
plt.legend()
plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
plt.show()
print("Saved: training_curves.png")

# 2. Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.show()
print("Saved: confusion_matrix.png")

# 3. Normalized Confusion Matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(8, 6))
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel('Predicted label')
plt.ylabel('True label')
plt.title('Normalized Confusion Matrix')
plt.tight_layout()
plt.savefig('confusion_matrix_normalized.png', dpi=150)
plt.show()
print("Saved: confusion_matrix_normalized.png")

# 4. ROC Curve (multi-class)
n_classes = len(le.classes_)
y_test_binarized = label_binarize(all_labels, classes=np.arange(n_classes))

all_probs = []
model.eval()
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(device)
        outputs = model(xb)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        all_probs.extend(probs)
all_probs = np.array(all_probs)

plt.figure(figsize=(8, 6))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_binarized[:, i], all_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{le.classes_[i]} (AUC = {roc_auc:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class ROC Curve')
plt.legend()
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150)
plt.show()
print("Saved: roc_curve.png")