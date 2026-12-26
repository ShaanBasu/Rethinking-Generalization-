import torch
import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    
    def __init__(self, c1=64, c2=128, c3=256, hidden=512, num_classes=10):
        super().__init__()
        
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        
        self.fc1 = nn.Linear(c3 * 4 * 4, hidden) # 4*4 is the 32 pixels halved by 3 pools
        self.fc2 = nn.Linear(hidden, num_classes)
        
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x= F.max_pool2d(x, kernel_size=2)
        
        x = F.relu(self.conv2(x))
        x= F.max_pool2d(x, kernel_size=2)
        
        x = F.relu(self.conv3(x))
        x= F.max_pool2d(x, kernel_size=2)
        
        x= x.flatten(1)
        x = F.relu(self.fc1(x))
        
        x = self.fc2(x)
        
        return x
        