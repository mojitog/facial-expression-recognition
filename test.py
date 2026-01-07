import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from model import create_model
from data import test_loader, num_classes, class_names
from engine import eval_step, test

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

model = create_model(num_classes=num_classes, freeze_backbone=False)
model = model.to(DEVICE)

model.load_state_dict(torch.load('best_finetuned_model.pth'))

criterion = nn.CrossEntropyLoss()

test_loss, test_acc, y_true, y_pred = test(model, test_loader, criterion, DEVICE) 
with open('test_results.txt', 'w') as f:
    f.write(f'Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}\n')
    f.write('Classification Report:\n')
    f.write(classification_report(y_true, y_pred, target_names=class_names))
    f.write('Confusion Matrix:\n')
    f.write(np.array2string(confusion_matrix(y_true, y_pred))) 
