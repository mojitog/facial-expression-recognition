import torch
import torch.nn as nn

from data import train_loader, val_loader, test_loader, num_classes, class_names
from model import create_model
from engine import train_step, eval_step

EPOCHS = 10

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

model = create_model(num_classes=num_classes, freeze_backbone=True)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.fc.parameters(), lr=0.001, weight_decay=1e-4)

best_val_acc = 0.0
best_Epoch = 0

with open('training_log.txt', 'w') as log_file:
    for epoch in range(EPOCHS):
        print(f"@@@@@@@@@@@@@@@@@@ Epoch {epoch+1} / {EPOCHS} @@@@@@@@@@@@@@@@@@")
        train_loss, train_acc = train_step(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = eval_step(model, val_loader, criterion, device)

        log_file.write(f'Epoch [{epoch+1}/{EPOCHS}] \n'
                f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | '
                f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}\n')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_Epoch = epoch + 1
            torch.save(model.state_dict(), 'best_model.pth')

    log_file.write(f'Best model saved with Val Acc: {best_val_acc:.4f} in epoch {best_Epoch}\n')
