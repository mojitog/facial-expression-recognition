import torch
import torch.nn as nn

from data import train_loader, val_loader, test_loader, num_classes, class_names
from model import create_model
from engine import train_step, eval_step

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {DEVICE}')

EPOCHS = 10

model = create_model(num_classes=num_classes, freeze_backbone=True)
model = model.to(DEVICE)
model.load_state_dict(torch.load('best_model.pth'))

for p in model.parameters():
    p.requires_grad = False

for p in model.layer4.parameters():
    p.requires_grad = True

for p in model.fc.parameters():
    p.requires_grad = True         

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW([
    {"params": model.layer4.parameters(), "lr": 1e-4},
    {"params": model.fc.parameters(),     "lr": 5e-4},
], weight_decay=1e-4)

best_val_acc = 0.0
best_Epoch = 0

with open('finetuning_log.txt', 'w') as tuning_log_file:
    for epoch in range(EPOCHS):
        print(f"@@@@@@@@@@@@@@@@@@ Fine-tuning Epoch {epoch+1} / {EPOCHS} @@@@@@@@@@@@@@@@@@")
        train_loss, train_acc = train_step(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = eval_step(model, val_loader, criterion, DEVICE)

        tuning_log_file.write(f'Epoch [{epoch+1}/{EPOCHS}] \n'
                f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | '
                f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} \n')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_Epoch = epoch + 1
            torch.save(model.state_dict(), 'best_finetuned_model.pth')
            
    tuning_log_file.write(f'Best fine-tuned model saved with Val Acc: {best_val_acc:.4f} in epoch {best_Epoch}')

