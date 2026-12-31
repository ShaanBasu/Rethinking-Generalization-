import torch
import torch.nn.functional as F


#Runs the model over a whole dataset with weights frozen and returns the mean loss, accuracy and the predictions
def evaluate(model, x, y, batch_size=1000):
    was_training = model.training
    model.eval()
    total_loss= 0.0
    all_preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = x[i:i+batch_size]
            yb = y[i: i + batch_size]
            logits = model(xb)
            total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
            all_preds.append(logits.argmax(dim = 1))
            
    model.train(was_training)
    preds = torch.cat(all_preds)
    mean_loss = total_loss/len(x)
    acc = (preds == y).float().mean().item()
    return mean_loss, acc, preds